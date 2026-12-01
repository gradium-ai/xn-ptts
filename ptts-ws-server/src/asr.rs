//! `/speech/asr`: streaming speech recognition over a WebSocket, in Gradium's speech-to-text
//! protocol.
//!
//! The client sends `setup`, then base64 audio in `audio` messages of any length (in the setup's
//! `input_format`, `crate::decoder`), `flush` when it wants the words the model still holds, and
//! `end_of_stream`. The server answers `ready`, then a
//! `step` with the voice activity for every 80 ms frame of audio, and `text` plus `end_text` as
//! words close.
//!
//! The text runs a fixed delay behind the audio, so when the speaker stops their last words are
//! still inside the model. A `flush` gets them out by running that delay, and a few steps more,
//! on silence through the live stream: the words come out as `text`, then `flushed` answers. The
//! silence is the server's, not the client's: its steps get no `step` message, and every time
//! reported to the client leaves it out. `end_of_stream` does the same and then ends the session.
//!
//! Inference runs on a blocking thread per session; the async side only parses, frames and
//! forwards. The frame queue is bounded, so a client sending faster than real time is slowed
//! down by the socket rather than buffered without limit.

use crate::asr_model::AsrApp;
use crate::decoder::Decoder;
use crate::encoder::Format;
use crate::protocol::{AsrReply, AsrRequest, VadPrediction, error_codes};
use crate::session::{self, Channels, IDLE_TIMEOUT, cancelled};
use anyhow::Result;
use axum::extract::State;
use axum::extract::ws::{Message, WebSocketUpgrade};
use graphon::transcriber::{Event, ModelInfo, SessionOptions, Transcriber};
use tokio::sync::{mpsc, watch};

#[cfg(test)]
#[path = "asr_tests.rs"]
mod tests;

const REPLY_QUEUE: usize = 64;
/// The rate `ready` describes the stream at, as the hosted API does, and that `pcm` audio is at:
/// the protocol's, whatever the model's.
const PROTOCOL_RATE: usize = 24000;
/// Inputs queued for the model: 1.28 s of audio in whole frames.
const INPUT_QUEUE: usize = 16;
/// About eight seconds of 24 kHz s16le audio, base64-encoded, per message.
const MAX_MESSAGE_BYTES: usize = 1024 * 1024;
/// Zero frames run at the start of a stream before the client's audio, unless the session asks
/// for another number.
const INITIAL_SILENCE_FRAMES: u64 = 2;
const MAX_INITIAL_SILENCE_FRAMES: i64 = 50;
const MAX_ADDITIONAL_FLUSH_FRAMES: u64 = 80;
const LOG_LEVELS: [&str; 4] = ["debug", "info", "warning", "error"];

pub async fn ws_handler(
    State(app): State<Option<AsrApp>>,
    ws: WebSocketUpgrade,
) -> axum::response::Response {
    let Some(app) = app else {
        let message = "speech-to-text is not served here; start the server with --asr-model";
        let reply = AsrReply::Error { code: error_codes::NOT_IMPLEMENTED, message: message.into() };
        return session::not_served(ws, reply);
    };
    let ws = ws.max_message_size(MAX_MESSAGE_BYTES);
    let slots = app.requests.clone();
    session::accept(ws, &slots, "/speech/asr", REPLY_QUEUE, move |c: Channels<AsrReply>| {
        let Channels { mut requests, replies, mut cancel } = c;
        async move { run_session(app, &mut requests, &replies, &mut cancel).await }
    })
}

/// What the async side hands the inference thread.
#[derive(Debug)]
enum Input {
    /// One frame of the client's audio, at the model's rate.
    Frame(Vec<f32>),
    /// Run `partial`, the client's audio short of a frame, then the flush's silence, and answer
    /// `flushed`.
    Flush { flush_id: u64, partial: Vec<f32> },
    /// The same for the end of the stream, answered with `end_of_stream`.
    Finish { partial: Vec<f32> },
}

/// The per-session parameters a setup's `json_config` sets.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SessionConfig {
    pub initial_silence_frames: u64,
    /// Steps of silence a flush runs: the delay and the additional ones.
    pub flush_frames: u64,
    /// What the session asked for that this server does not do, for `log` messages.
    pub warnings: Vec<String>,
}

pub(crate) async fn run_session(
    app: AsrApp,
    requests: &mut mpsc::Receiver<Message>,
    reply_tx: &mpsc::Sender<AsrReply>,
    cancel: &mut watch::Receiver<bool>,
) -> Result<()> {
    // Set up once `setup` arrives: the input queue into the inference thread, and its handle.
    let mut worker: Option<(mpsc::Sender<Input>, tokio::task::JoinHandle<Result<()>>)> = None;
    let mut decoder: Option<Decoder> = None;
    let mut pending: Vec<f32> = vec![];
    let frame_size = app.transcriber.info().frame_size;
    let outcome = 'session: loop {
        let msg = tokio::select! {
            biased;
            _ = cancelled(cancel) => break Ok(()),
            _ = reply_tx.closed() => break Ok(()),
            msg = requests.recv() => match msg {
                Some(msg) => msg,
                None => break Ok(()),
            },
            _ = tokio::time::sleep(IDLE_TIMEOUT) => {
                let message = format!("no message for {} seconds; closing the session", IDLE_TIMEOUT.as_secs());
                tracing::info!("{message}");
                send_error(reply_tx, error_codes::TIMEOUT, message).await?;
                break Ok(());
            }
        };
        let text = match msg {
            Message::Text(t) => t,
            Message::Close(_) => break Ok(()),
            Message::Binary(_) | Message::Ping(_) | Message::Pong(_) => continue,
        };
        let req: AsrRequest = match serde_json::from_str(text.as_str()) {
            Ok(r) => r,
            Err(e) => {
                send_error(reply_tx, error_codes::BAD_REQUEST, format!("invalid request: {e}"))
                    .await?;
                continue;
            }
        };
        match (&worker, req) {
            (None, AsrRequest::Setup { model_name, input_format, json_config, log_level }) => {
                let info = app.transcriber.info();
                let config = match setup(info, json_config.as_ref()) {
                    Ok(config) => config,
                    Err((code, message)) => {
                        send_error(reply_tx, code, message).await?;
                        continue;
                    }
                };
                let decoded = input_format.parse::<Format>();
                match decoded.and_then(|format| Decoder::new(format, info.sample_rate)) {
                    Ok(d) => decoder = Some(d),
                    Err(e) => {
                        send_error(
                            reply_tx,
                            error_codes::BAD_REQUEST,
                            format!("input_format: {e}"),
                        )
                        .await?;
                        continue;
                    }
                }
                let ready = AsrReply::Ready {
                    request_id: uuid::Uuid::new_v4().to_string(),
                    model_name: if model_name.is_empty() { "default".into() } else { model_name },
                    model_ext: app.model_name.clone(),
                    sample_rate: PROTOCOL_RATE as u32,
                    frame_size: (PROTOCOL_RATE * info.frame_size / info.sample_rate) as u32,
                    delay_in_frames: info.delay_steps,
                    text_stream_names: vec!["asr_0".into()],
                };
                if reply_tx.send(ready).await.is_err() {
                    break Ok(());
                }
                if wants_log(log_level.as_deref(), "warning") {
                    for message in &config.warnings {
                        let log =
                            AsrReply::Log { level: "warning".into(), message: message.clone() };
                        if reply_tx.send(log).await.is_err() {
                            break 'session Ok(());
                        }
                    }
                }
                tracing::info!(?config, "starting asr session");
                let (input_tx, input_rx) = mpsc::channel(INPUT_QUEUE);
                let transcriber = app.transcriber.clone();
                let replies = reply_tx.clone();
                let join = tokio::task::spawn_blocking(move || {
                    infer(&transcriber, &config, input_rx, &replies)
                });
                worker = Some((input_tx, join));
            }
            (None, _) => {
                send_error(
                    reply_tx,
                    error_codes::BAD_REQUEST,
                    "expected setup as first message".into(),
                )
                .await?;
            }
            (Some(_), AsrRequest::Setup { .. }) => {
                send_error(
                    reply_tx,
                    error_codes::BAD_REQUEST,
                    "session already initialized".into(),
                )
                .await?;
            }
            (Some((inputs, _)), AsrRequest::Audio { audio }) => {
                let bytes = match base64_decode(&audio) {
                    Ok(b) => b,
                    Err(e) => {
                        send_error(
                            reply_tx,
                            error_codes::BAD_REQUEST,
                            format!("invalid audio: {e}"),
                        )
                        .await?;
                        continue;
                    }
                };
                let decoded = decoder.as_mut().map(|d| d.decode(&bytes)).transpose();
                match decoded {
                    Ok(pcm) => pending.extend(pcm.unwrap_or_default()),
                    Err(e) => {
                        send_error(
                            reply_tx,
                            error_codes::BAD_REQUEST,
                            format!("invalid audio: {e}"),
                        )
                        .await?;
                        continue;
                    }
                }
                while pending.len() >= frame_size {
                    let frame: Vec<f32> = pending.drain(..frame_size).collect();
                    // A full queue waits for the model: that is the backpressure.
                    if inputs.send(Input::Frame(frame)).await.is_err() {
                        // The inference thread stopped; its error is reported below.
                        break 'session Ok(());
                    }
                }
            }
            (Some((inputs, _)), AsrRequest::Flush { flush_id }) => {
                let partial = take_partial(&mut pending, decoder.as_mut())?;
                if inputs.send(Input::Flush { flush_id, partial }).await.is_err() {
                    break 'session Ok(());
                }
            }
            (Some((inputs, _)), AsrRequest::EndOfStream) => {
                let partial = take_partial(&mut pending, decoder.as_mut())?;
                let _ = inputs.send(Input::Finish { partial }).await;
                tracing::info!("asr stream closed by client (end of stream)");
                break Ok(());
            }
        }
    };
    if let Some((inputs, join)) = worker {
        // Closing the queue stops the thread after the inputs it already has; a cancelled
        // session also has its reply channel closed, which stops it sooner.
        drop(inputs);
        tokio::select! {
            joined = join => match joined? {
                Ok(()) => {}
                Err(e) => {
                    tracing::warn!(error = %e, "asr inference failed");
                    let _ = send_error(reply_tx, error_codes::INTERNAL, format!("inference failed: {e}")).await;
                }
            },
            _ = cancelled(cancel) => {}
        }
    }
    outcome
}

/// Whether a client asking for `log` messages from `minimum` up gets one at `level`.
fn wants_log(minimum: Option<&str>, level: &str) -> bool {
    let index = |l: &str| LOG_LEVELS.iter().position(|x| x.eq_ignore_ascii_case(l));
    match (minimum.and_then(index), index(level)) {
        (Some(minimum), Some(level)) => level >= minimum,
        _ => false,
    }
}

/// Validate `setup` and read its `json_config`: the keys this server acts on, and a warning for
/// each it does not.
pub(crate) fn setup(
    info: &ModelInfo,
    json_config: Option<&serde_json::Value>,
) -> std::result::Result<SessionConfig, (u32, String)> {
    let bad = |message: String| (error_codes::BAD_REQUEST, message);
    let mut map = match json_config {
        None | Some(serde_json::Value::Null) => serde_json::Map::new(),
        Some(serde_json::Value::String(s)) if s.trim().is_empty() => serde_json::Map::new(),
        Some(serde_json::Value::String(s)) => match serde_json::from_str(s) {
            Ok(serde_json::Value::Object(map)) => map,
            _ => return Err(bad("json_config must be a JSON object".into())),
        },
        Some(serde_json::Value::Object(map)) => map.clone(),
        Some(_) => return Err(bad("json_config must be a JSON object".into())),
    };
    let mut warnings = vec![];
    let mut config = SessionConfig {
        initial_silence_frames: INITIAL_SILENCE_FRAMES,
        flush_frames: info.flush_steps,
        warnings: vec![],
    };
    if let Some(language) = map.remove("language").filter(|v| !v.is_null()) {
        let Some(language) = language.as_str() else {
            return Err(bad(format!("json_config.language must be a string, got {language}")));
        };
        // The export's conditions are fixed, its language among them.
        match info.conditions.get("lang") {
            Some(lang) if !language.split(',').any(|l| l.trim() == lang) => warnings
                .push(format!("this model transcribes {lang}; language {language} is ignored")),
            _ => {}
        }
    }
    if let Some(v) = map.remove("additional_flush_frames") {
        match v.as_u64() {
            Some(n) if n <= MAX_ADDITIONAL_FLUSH_FRAMES => {
                config.flush_frames = info.delay_steps + n
            }
            _ => {
                return Err(bad(format!(
                    "additional_flush_frames should be in between 0 and {MAX_ADDITIONAL_FLUSH_FRAMES}"
                )));
            }
        }
    }
    if let Some(v) = map.remove("initial_silence_frames") {
        let Some(n) = v.as_i64() else {
            return Err(bad("initial_silence_frames must be an integer".into()));
        };
        let clamped = n.clamp(0, MAX_INITIAL_SILENCE_FRAMES);
        if clamped != n {
            warnings.push(format!(
                "initial_silence_frames {n} is outside 0 to {MAX_INITIAL_SILENCE_FRAMES}, using {clamped}"
            ));
        }
        config.initial_silence_frames = clamped as u64;
    }
    for key in ["delay_in_frames", "delay_in_tokens"] {
        if let Some(v) = map.remove(key) {
            let delay = info.delay_steps;
            if v.as_u64() != Some(delay) && v.as_str() != Some("streaming") {
                warnings.push(format!(
                    "this model's delay is fixed at {delay} frames; {key} {v} is ignored"
                ));
            }
        }
    }
    if !map.is_empty() {
        let mut keys: Vec<_> = map.into_iter().map(|(k, _)| k).collect();
        keys.sort();
        warnings.push(format!("unused json_config keys: {}", keys.join(", ")));
    }
    config.warnings = warnings;
    Ok(config)
}

/// The inference thread: the session's steps run as frames arrive, replies sent as they are
/// produced.
fn infer(
    transcriber: &Transcriber,
    config: &SessionConfig,
    mut inputs: mpsc::Receiver<Input>,
    replies: &mpsc::Sender<AsrReply>,
) -> Result<()> {
    let options = SessionOptions {
        initial_silence_steps: config.initial_silence_frames,
        flush_steps: Some(config.flush_frames),
        // The decoder hands over audio at the model's rate.
        ..SessionOptions::default()
    };
    let mut session = transcriber.session(&options)?;
    let info = transcriber.info();
    let step_duration_s = info.frame_size as f64 / info.sample_rate as f64;
    // A reply the client is gone for is dropped: the loop below stops at the next input.
    let mut emit = |event: Event| match event {
        Event::Step { index, end_s, inactivity } => {
            let vad = inactivity
                .into_iter()
                .map(|(w, p)| VadPrediction { horizon_s: w as f64, inactivity_prob: p as f64 })
                .collect();
            let step =
                AsrReply::Step { step_idx: index, step_duration_s, total_duration_s: end_s, vad };
            let _ = replies.blocking_send(step);
        }
        Event::Word { text, start_s, stop_s } => {
            let _ = replies.blocking_send(AsrReply::Text { text, start_s, stream_id: 0 });
            let _ = replies.blocking_send(AsrReply::EndText { stop_s, stream_id: 0 });
        }
    };
    while let Some(input) = inputs.blocking_recv() {
        if replies.is_closed() {
            return Ok(());
        }
        match input {
            Input::Frame(frame) => session.push(&frame, &mut emit)?,
            Input::Flush { flush_id, partial } => {
                session.push(&partial, &mut emit)?;
                session.flush(&mut emit)?;
                let _ = replies.blocking_send(AsrReply::Flushed { flush_id });
            }
            Input::Finish { partial } => {
                session.push(&partial, &mut emit)?;
                session.flush(&mut emit)?;
                let _ = replies.blocking_send(AsrReply::EndOfStream);
                return Ok(());
            }
        }
    }
    Ok(())
}

fn base64_decode(audio: &str) -> Result<Vec<u8>> {
    use base64::Engine;
    Ok(base64::engine::general_purpose::STANDARD.decode(audio)?)
}

/// The session's audio short of a frame, with what the decoder still holds: a flush runs all of
/// it.
fn take_partial(pending: &mut Vec<f32>, decoder: Option<&mut Decoder>) -> Result<Vec<f32>> {
    if let Some(decoder) = decoder {
        pending.extend(decoder.flush()?);
    }
    Ok(std::mem::take(pending))
}

async fn send_error(tx: &mpsc::Sender<AsrReply>, code: u32, message: String) -> Result<()> {
    tx.send(AsrReply::Error { message, code })
        .await
        .map_err(|_| anyhow::anyhow!("reply channel closed"))?;
    Ok(())
}
