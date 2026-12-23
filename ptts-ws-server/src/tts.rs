//! `/speech/tts`: streaming text-to-speech over a WebSocket, in Gradium's text-to-speech
//! protocol. The client sends `setup`, then `text` to buffer and `flush` to speak it, and
//! `end_of_stream`; the server answers `ready`, then `audio` for each flush and `flushed`.

use crate::encoder::{Encoder, Format};
use crate::protocol::{TtsReply, TtsRequest, error_codes};
use crate::session::{self, Channels, IDLE_TIMEOUT, cancelled};
use crate::tts_model::TtsApp;
use anyhow::Result;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocketUpgrade};
use ptts::preprocess::{Normalize, Rules};
use ptts::synth::{Session, SpeechOptions};
use tokio::sync::{mpsc, watch};

#[cfg(test)]
#[path = "tts_tests.rs"]
mod buffering_tests;

const REPLY_QUEUE: usize = 16;
const AUDIO_QUEUE: usize = 4;
const MAX_INPUT_CHARS: usize = 4096;
const MAX_MESSAGE_BYTES: usize = 64 * 1024;

pub async fn ws_handler(
    State(app): State<Option<TtsApp>>,
    ws: WebSocketUpgrade,
) -> axum::response::Response {
    let Some(app) = app else {
        let message = "text-to-speech is not served here; start the server with --tts-model";
        let reply = TtsReply::Error { code: error_codes::NOT_IMPLEMENTED, message: message.into() };
        return session::not_served(ws, reply);
    };
    let ws = ws.max_message_size(MAX_MESSAGE_BYTES);
    let slots = app.requests.clone();
    session::accept(ws, &slots, "/speech/tts", REPLY_QUEUE, move |c: Channels<TtsReply>| {
        let Channels { mut requests, replies, mut cancel } = c;
        async move { run_session(app, &mut requests, &replies, &mut cancel).await }
    })
}

enum SessionState {
    Awaiting,
    Ready { session: Session, text_buffer: String, stream_id: u32, encoder: Box<Encoder> },
}

async fn run_session(
    app: TtsApp,
    stream: &mut mpsc::Receiver<Message>,
    reply_tx: &mpsc::Sender<TtsReply>,
    cancel: &mut watch::Receiver<bool>,
) -> Result<()> {
    let mut sess: SessionState = SessionState::Awaiting;

    loop {
        let msg = tokio::select! {
            biased;
            _ = cancelled(cancel) => return Ok(()),
            _ = reply_tx.closed() => return Ok(()),
            msg = stream.recv() => match msg {
                Some(msg) => msg,
                None => break,
            },
            // Only waits between requests: generation and its audio run inside the arms below.
            _ = tokio::time::sleep(IDLE_TIMEOUT) => {
                let message = format!("no message for {} seconds; closing the session", IDLE_TIMEOUT.as_secs());
                tracing::info!("{message}");
                send_error(reply_tx, error_codes::TIMEOUT, message).await?;
                return Ok(());
            }
        };
        let text = match msg {
            Message::Text(t) => t,
            Message::Close(_) => return Ok(()),
            Message::Binary(_) | Message::Ping(_) | Message::Pong(_) => continue,
        };
        let req: TtsRequest = match serde_json::from_str(text.as_str()) {
            Ok(r) => r,
            Err(e) => {
                send_error(reply_tx, error_codes::BAD_REQUEST, format!("invalid request: {e}"))
                    .await?;
                continue;
            }
        };
        match (&mut sess, req) {
            (
                SessionState::Awaiting,
                TtsRequest::Setup {
                    output_format, voice, voice_id, voice_emb, json_config, ..
                },
            ) => match handle_setup(
                &app,
                output_format,
                voice,
                voice_id,
                voice_emb,
                &json_config,
                reply_tx,
            )
            .await?
            {
                Some(new_state) => sess = new_state,
                None => continue,
            },
            (SessionState::Awaiting, _) => {
                send_error(
                    reply_tx,
                    error_codes::BAD_REQUEST,
                    "expected setup as first message".into(),
                )
                .await?;
            }
            (SessionState::Ready { .. }, TtsRequest::Setup { .. }) => {
                send_error(
                    reply_tx,
                    error_codes::BAD_REQUEST,
                    "session already initialized".into(),
                )
                .await?;
            }
            (SessionState::Ready { text_buffer, .. }, TtsRequest::Text { text }) => {
                if !append_text(text_buffer, &text) {
                    send_error(
                        reply_tx,
                        error_codes::BAD_REQUEST,
                        format!("pending text exceeds the {MAX_INPUT_CHARS} character limit; flush first"),
                    ).await?;
                }
            }
            (
                SessionState::Ready { session, text_buffer, stream_id, encoder },
                TtsRequest::Flush { flush_id },
            ) => {
                flush_buffer(&app, session, text_buffer, stream_id, encoder, reply_tx, cancel)
                    .await?;
                let _ = reply_tx.send(TtsReply::Flushed { flush_id }).await;
            }
            (
                SessionState::Ready { session, text_buffer, stream_id, encoder },
                TtsRequest::EndOfStream,
            ) => {
                flush_buffer(&app, session, text_buffer, stream_id, encoder, reply_tx, cancel)
                    .await?;
                let _ = reply_tx.send(TtsReply::EndOfStream).await;
                tracing::info!("websocket stream closed by client (end of stream)");
                return Ok(());
            }
        }
    }
    tracing::info!("websocket stream closed by client");
    Ok(())
}

async fn flush_buffer(
    app: &TtsApp,
    session: &Session,
    text_buffer: &mut String,
    stream_id: &mut u32,
    encoder: &mut Encoder,
    reply_tx: &mpsc::Sender<TtsReply>,
    cancel: &mut watch::Receiver<bool>,
) -> Result<()> {
    if text_buffer.is_empty() {
        return Ok(());
    }
    let stream_id_now = *stream_id;
    *stream_id = stream_id.saturating_add(1);
    let text = std::mem::take(text_buffer);
    if let Err(e) =
        generate_one(app, session, &text, stream_id_now, encoder, reply_tx, cancel).await
    {
        tracing::warn!(error = %e, stream_id = stream_id_now, "generation failed");
        // Text the session cannot speak, such as one enormous word its KV budget
        // cannot hold even once cut, is the request's fault, not the server's.
        let code = match e.downcast_ref::<ptts::Error>() {
            Some(ptts::Error::SeqBudgetExceeded { .. } | ptts::Error::InvalidArgument(_)) => {
                error_codes::BAD_REQUEST
            }
            _ => error_codes::INTERNAL,
        };
        send_error(reply_tx, code, format!("generation failed: {e}")).await?;
    }
    Ok(())
}

async fn handle_setup(
    app: &TtsApp,
    output_format: String,
    voice: Option<String>,
    voice_id: Option<String>,
    voice_emb: Option<String>,
    json_config: &str,
    reply_tx: &mpsc::Sender<TtsReply>,
) -> Result<Option<SessionState>> {
    if voice_emb.as_deref().is_some_and(|s| !s.is_empty()) {
        send_error(
            reply_tx,
            error_codes::NOT_IMPLEMENTED,
            "voice_emb prompts are not yet supported".into(),
        )
        .await?;
        return Ok(None);
    }
    let normalize = match setup_language(json_config, app.rewrites) {
        Ok(normalize) => normalize,
        Err(message) => {
            send_error(reply_tx, error_codes::BAD_REQUEST, message).await?;
            return Ok(None);
        }
    };
    let format = match output_format.parse::<Format>() {
        Ok(f) => f,
        Err(e) => {
            send_error(reply_tx, error_codes::BAD_REQUEST, format!("{e}")).await?;
            return Ok(None);
        }
    };
    let encoder = match Encoder::new(format, app.frame_size as usize, app.sample_rate as usize) {
        Ok(e) => e,
        Err(e) => {
            send_error(
                reply_tx,
                error_codes::INTERNAL,
                format!("failed to create audio encoder: {e}"),
            )
            .await?;
            return Ok(None);
        }
    };
    let voice_name = match resolve_voice(
        &app.voices,
        &app.voice_ids,
        &app.default_voice,
        voice.as_deref(),
        voice_id.as_deref(),
    ) {
        Ok(name) => name,
        Err(message) => {
            send_error(reply_tx, error_codes::NOT_FOUND, message).await?;
            return Ok(None);
        }
    };
    tracing::info!(?voice_name, "starting new TTS session");
    // Conditioning on the voice happens once here, not per request: every
    // generation below clones this primed state.
    // Sentences are grouped up to the most a session speaks in one chunk, not
    // the usual few dozen tokens: every chunk boundary adds a pause, and a
    // request that fits in one chunk should be spoken as one.
    let mut opts = SpeechOptions::default()
        .voice(voice_name.clone())
        .max_tokens_per_chunk(ptts::plan::MAX_FIT_TOKENS);
    if let Some(normalize) = normalize {
        if let Some(warning) = normalize.language_warning(app.synth.languages()) {
            tracing::warn!("{warning}");
        }
        opts = opts.normalize(normalize);
    }
    let session = match app.synth.session(&opts, app.max_seq_len) {
        Ok(session) => session,
        Err(e) => {
            send_error(reply_tx, error_codes::INTERNAL, format!("failed to prime voice: {e}"))
                .await?;
            return Ok(None);
        }
    };
    tracing::info!(?voice_name, "prompted voice embedding");
    let request_id = uuid::Uuid::new_v4().to_string();
    let (output_rate, output_frame) = output_rate(format, app.sample_rate, app.frame_size);
    let ready = TtsReply::Ready {
        model_name: app.model_name.clone(),
        sample_rate: output_rate,
        frame_size: output_frame,
        audio_stream_names: vec![],
        text_stream_names: vec![],
        request_id,
    };
    if reply_tx.send(ready).await.is_err() {
        anyhow::bail!("reply channel closed before ready");
    }
    if let Some(header) = encoder.header() {
        use base64::Engine;
        let audio = base64::engine::general_purpose::STANDARD.encode(header);
        let header_reply = TtsReply::Audio { audio, start_s: 0.0, stop_s: 0.0, stream_id: 0 };
        if reply_tx.send(header_reply).await.is_err() {
            anyhow::bail!("reply channel closed before header");
        }
    }
    Ok(Some(SessionState::Ready {
        session,
        text_buffer: String::new(),
        stream_id: 0,
        encoder: Box::new(encoder),
    }))
}

/// The language a setup's `json_config` names for its text, in place of `--lang`, normalized
/// with `rewrites`, the server's `--rewrites`. `None` when it names none. Its other keys are
/// ignored.
fn setup_language(json_config: &str, rewrites: Rules) -> Result<Option<Normalize>, String> {
    if json_config.trim().is_empty() {
        return Ok(None);
    }
    let config: serde_json::Value = serde_json::from_str(json_config)
        .map_err(|e| format!("json_config is not valid JSON: {e}"))?;
    let Some(config) = config.as_object() else {
        return Err("json_config must be a JSON object".into());
    };
    match config.get("language") {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(language)) => language
            .parse::<Normalize>()
            .map(|normalize| Some(normalize.with_rules(rewrites)))
            .map_err(|e| e.to_string()),
        Some(other) => Err(format!("json_config.language must be a string, got {other}")),
    }
}

/// The voice a setup asks for: `voice_id` if given, else `voice`, else the default. A
/// `voice_id` is the name of a served voice or a catalog voice's `voice_id`, as the hosted API
/// knows it.
fn resolve_voice(
    voices: &[String],
    voice_ids: &std::collections::HashMap<String, String>,
    default_voice: &str,
    voice: Option<&str>,
    voice_id: Option<&str>,
) -> std::result::Result<String, String> {
    let (voice, voice_id) = (voice.filter(|s| !s.is_empty()), voice_id.filter(|s| !s.is_empty()));
    let name = match voice_id {
        Some(id) if !voices.iter().any(|v| v == id) => match voice_ids.get(id) {
            Some(name) => name.as_str(),
            None => return Err(format!("unknown voice_id '{id}'")),
        },
        Some(id) => id,
        None => voice.unwrap_or(default_voice),
    };
    let name = if name == "default" { default_voice } else { name };
    if voices.iter().any(|v| v == name) {
        Ok(name.to_string())
    } else {
        Err(format!("unknown voice '{name}'"))
    }
}

async fn generate_one(
    app: &TtsApp,
    session: &Session,
    text: &str,
    stream_id: u32,
    encoder: &mut Encoder,
    reply_tx: &mpsc::Sender<TtsReply>,
    cancel: &mut watch::Receiver<bool>,
) -> Result<()> {
    // Normalization drops whole classes of characters, so a buffer that was
    // non-empty when it was flushed can be empty here: emoji or quotes on their
    // own. There is nothing to say, and empty text would come back to the
    // client as an INTERNAL error rather than as silence.
    if session.normalization().apply(text).trim().is_empty() {
        return Ok(());
    }
    let seed = app.seed_base ^ (stream_id as u64).wrapping_mul(0x9E3779B97F4A7C15);

    let (audio_tx, mut audio_rx) = mpsc::channel(AUDIO_QUEUE);
    // One stream id may contain several sentence chunks, each fitting this session's KV budget.
    let stream = session.stream_seeded(text, seed)?;
    let join = tokio::task::spawn_blocking(move || drain_audio(stream, audio_tx));
    let outcome =
        forward_audio(&mut audio_rx, app.frame_size as usize, stream_id, encoder, reply_tx, cancel)
            .await;
    // Close before joining: a slow socket can leave the producer blocked on its bounded queue.
    drop(audio_rx);
    let generated = join.await?;
    outcome.and(generated)
}

fn drain_audio(
    mut stream: impl Iterator<Item = ptts::Result<Vec<f32>>>,
    tx: mpsc::Sender<Vec<f32>>,
) -> Result<()> {
    while !tx.is_closed() {
        let Some(chunk) = stream.next() else { break };
        if tx.blocking_send(chunk?).is_err() {
            break;
        }
    }
    // Dropping SpeechStream joins both model workers before this task completes.
    Ok(())
}

async fn forward_audio(
    audio_rx: &mut mpsc::Receiver<Vec<f32>>,
    frame: usize,
    stream_id: u32,
    encoder: &mut Encoder,
    reply_tx: &mpsc::Sender<TtsReply>,
    cancel: &mut watch::Receiver<bool>,
) -> Result<()> {
    use base64::Engine;
    loop {
        let pcm = tokio::select! {
            biased;
            _ = cancelled(cancel) => return Ok(()),
            _ = reply_tx.closed() => return Ok(()),
            pcm = audio_rx.recv() => match pcm {
                Some(pcm) => pcm,
                None => return Ok(()),
            },
        };
        // A decoded chunk can contain several frames; resampled encoders need one at a time.
        for pcm in pcm.chunks(frame) {
            let encoded = encoder.encode(pcm)?;
            let audio = base64::engine::general_purpose::STANDARD.encode(&encoded.data);
            if reply_tx
                .send(TtsReply::Audio {
                    audio,
                    start_s: encoded.start_s,
                    stop_s: encoded.stop_s,
                    stream_id,
                })
                .await
                .is_err()
            {
                return Ok(());
            }
        }
    }
}

fn append_text(buffer: &mut String, text: &str) -> bool {
    if buffer.chars().count() + text.chars().count() > MAX_INPUT_CHARS {
        return false;
    }
    buffer.push_str(text);
    true
}

/// The sample rate of the audio a session in `format` receives, and the samples of it each
/// model frame makes: `ready` describes the audio as sent, not as the model makes it.
fn output_rate(format: Format, model_rate: u32, model_frame: u32) -> (u32, u32) {
    let rate = format.sample_rate().map_or(model_rate, |rate| rate as u32);
    let frame = (model_frame as u64 * rate as u64 / model_rate as u64) as u32;
    (rate, frame)
}

async fn send_error(tx: &mpsc::Sender<TtsReply>, code: u32, message: String) -> Result<()> {
    tx.send(TtsReply::Error { message, code })
        .await
        .map_err(|_| anyhow::anyhow!("reply channel closed"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite;

    #[test]
    fn a_setup_may_name_its_language() {
        let lang = |config: &str| setup_language(config, Rules::DEFAULT);
        let french = Normalize::for_lang(ptts::preprocess::Lang::Fr);
        assert_eq!(lang(""), Ok(None));
        assert_eq!(lang(r#"{"padding_bonus": -1}"#), Ok(None));
        assert_eq!(lang(r#"{"language": null}"#), Ok(None));
        assert_eq!(lang(r#"{"language": "fr"}"#), Ok(Some(french)));
        assert_eq!(lang(r#"{"language": "none"}"#), Ok(Some(Normalize::OFF)));
        assert!(lang(r#"{"language": "xx"}"#).is_err());
        assert!(lang(r#"{"language": 3}"#).is_err());
        assert!(lang("[1]").is_err());
        assert!(lang("{").is_err());
        let de = setup_language(r#"{"language": "de"}"#, Rules::NONE).unwrap().unwrap();
        assert_eq!(de.rules(), Rules::NONE);
    }

    #[test]
    fn a_voice_id_names_a_voice_or_a_catalog_id() {
        let voices = ["Everly".to_string(), "Zoey".to_string()];
        let ids = [("vjFyp2BcCyTlUmYb".to_string(), "Everly".to_string())].into();
        let resolve = |voice, voice_id| resolve_voice(&voices, &ids, "Zoey", voice, voice_id);
        assert_eq!(resolve(None, Some("vjFyp2BcCyTlUmYb")).unwrap(), "Everly");
        assert_eq!(resolve(Some("Zoey"), Some("vjFyp2BcCyTlUmYb")).unwrap(), "Everly");
        assert_eq!(resolve(None, Some("Everly")).unwrap(), "Everly");
        assert_eq!(resolve(Some("Everly"), None).unwrap(), "Everly");
        assert_eq!(resolve(Some("Everly"), Some("")).unwrap(), "Everly");
        assert_eq!(resolve(None, None).unwrap(), "Zoey");
        assert_eq!(resolve(Some("default"), None).unwrap(), "Zoey");
        assert_eq!(resolve(None, Some("nope")).unwrap_err(), "unknown voice_id 'nope'");
        assert_eq!(resolve(Some("Nope"), None).unwrap_err(), "unknown voice 'Nope'");
    }

    #[tokio::test]
    #[ignore = "requires PTTS_TEST_MODEL pointing to a q8 checkpoint"]
    async fn session_limit_covers_idle_connections_and_releases_after_close() {
        use ptts::synth::{DeviceKind, Quant};
        let path = std::env::var("PTTS_TEST_MODEL").expect("set PTTS_TEST_MODEL");
        let app = crate::tts_model::load(
            &path,
            None,
            None,
            DeviceKind::Cpu,
            Quant::Q80,
            0.3,
            7,
            1024,
            "en".parse().unwrap(),
            Rules::DEFAULT,
            &[],
            std::num::NonZeroUsize::new(1).unwrap(),
        )
        .await
        .unwrap();
        let router = axum::Router::new()
            .route("/speech/tts", axum::routing::any(ws_handler))
            .with_state(Some(app.clone()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}/speech/tts", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });

        let (mut first, response) = tokio_tungstenite::connect_async(&url).await.unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::SWITCHING_PROTOCOLS);
        assert_eq!(app.requests.available_permits(), 0);
        let error = tokio_tungstenite::connect_async(&url).await.unwrap_err();
        let tungstenite::Error::Http(response) = error else {
            panic!("expected a busy HTTP response, got {error}");
        };
        assert_eq!(response.status(), axum::http::StatusCode::TOO_MANY_REQUESTS);
        let body = String::from_utf8(response.into_body().unwrap()).unwrap();
        assert!(body.contains("busy"));

        first
            .send(tungstenite::Message::Text(r#"{"type":"setup","output_format":"pcm"}"#.into()))
            .await
            .unwrap();
        let ready = first.next().await.unwrap().unwrap().into_text().unwrap();
        let ready: serde_json::Value = serde_json::from_str(&ready).unwrap();
        assert_eq!(ready["type"], "ready");
        assert_eq!(app.requests.available_permits(), 0);
        first.send(tungstenite::Message::Text(r#"{"type":"end_of_stream"}"#.into())).await.unwrap();
        let ended = first.next().await.unwrap().unwrap().into_text().unwrap();
        let ended: serde_json::Value = serde_json::from_str(&ended).unwrap();
        assert_eq!(ended["type"], "end_of_stream");
        let permit = tokio::time::timeout(
            std::time::Duration::from_secs(15),
            app.requests.clone().acquire_owned(),
        )
        .await
        .expect("closed session leaked its slot")
        .unwrap();
        drop(permit);
        let (mut second, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
        second.close(None).await.unwrap();
        drop(second);
        let permit = tokio::time::timeout(
            std::time::Duration::from_secs(15),
            app.requests.clone().acquire_owned(),
        )
        .await
        .expect("disconnect before setup leaked its slot")
        .unwrap();
        drop(permit);
        server.abort();
    }
}
