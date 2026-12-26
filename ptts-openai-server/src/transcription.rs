//! OpenAI's speech-to-text API: `POST /v1/audio/transcriptions`, a multipart upload of an audio
//! file. Anything with an "OpenAI Whisper with a custom base URL" setting can use this server.
//!
//! The file is decoded, resampled to the model's rate and run through a
//! `graphon::transcriber::Session`, then flushed so its last words come out. The answer is the
//! text in `json` (the default), `text`, `verbose_json` (with segments and, when asked, words and
//! their times), `srt` or `vtt`. With `stream=true` it is a stream of server-sent events instead,
//! `transcript.text.delta` as each word comes and `transcript.text.done` at the end, as OpenAI
//! streams its own models' transcripts.

use crate::api::{SEND_TIMEOUT, busy, error, json, not_served, send_within};
use crate::asr_model::AsrApp;
use axum::body::{Body, Bytes};
use axum::extract::{Multipart, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use graphon::transcriber::{Event, SessionOptions};

/// OpenAI's limit on an upload.
pub const MAX_UPLOAD_BYTES: usize = 25 * 1024 * 1024;

/// A word longer ago than this from the next one ends a segment.
const SEGMENT_GAP_S: f64 = 1.0;
/// The most words in a segment.
const SEGMENT_WORDS: usize = 40;

/// The audio is pushed to the session this much at a time, so a streamed answer starts with the
/// first words rather than after the whole file.
const PUSH_SECONDS: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Json,
    Text,
    VerboseJson,
    Srt,
    Vtt,
}

/// A request that passed every check.
#[derive(Debug)]
struct Upload {
    audio: Bytes,
    format: Format,
    /// Words in `verbose_json`.
    words: bool,
    /// Segments in `verbose_json`.
    segments: bool,
    stream: bool,
}

/// Why a request is a 400: the field at fault, and what to say.
type Rejection = (Option<&'static str>, String);

/// Read the multipart fields OpenAI specifies. `model`, `prompt`, `temperature`,
/// `chunking_strategy` and `include` are accepted and ignored: there is one model, which takes no
/// prompt and does not sample. `languages` are the ones the export was made for.
async fn read(mut multipart: Multipart, languages: &[String]) -> Result<Upload, Rejection> {
    let bad = |field: &'static str, message: String| (Some(field), message);
    let (mut audio, mut format, mut granularities, mut stream) = (None, None, vec![], false);
    while let Some(field) = multipart.next_field().await.map_err(|e| (None, e.body_text()))? {
        let name = field.name().unwrap_or_default().to_string();
        if name == "file" {
            audio = Some(field.bytes().await.map_err(|e| (Some("file"), e.body_text()))?);
            continue;
        }
        let value = field.text().await.map_err(|e| (None, e.body_text()))?;
        match name.as_str() {
            "response_format" => format = Some(value),
            "timestamp_granularities[]" | "timestamp_granularities" => granularities.push(value),
            "stream" => stream = value.trim().eq_ignore_ascii_case("true"),
            "language" if !value.is_empty() && !languages.is_empty() => {
                // `en-US` is English.
                let primary = value.split(['-', '_']).next().unwrap_or_default().to_lowercase();
                if !languages.contains(&primary) {
                    let message = format!(
                        "language '{value}' is not supported; this model transcribes {}",
                        languages.join(", ")
                    );
                    return Err(bad("language", message));
                }
            }
            _ => {}
        }
    }
    let Some(audio) = audio.filter(|a| !a.is_empty()) else {
        return Err(bad("file", "no audio file was uploaded as `file`".into()));
    };
    let format = match format.as_deref().unwrap_or("json") {
        "json" => Format::Json,
        "text" => Format::Text,
        "verbose_json" => Format::VerboseJson,
        "srt" => Format::Srt,
        "vtt" => Format::Vtt,
        other => {
            let message = format!(
                "response_format '{other}' is not supported; use json, text, verbose_json, srt or vtt"
            );
            return Err(bad("response_format", message));
        }
    };
    for g in &granularities {
        if g != "word" && g != "segment" {
            let message =
                format!("timestamp granularity '{g}' is not supported; use word or segment");
            return Err(bad("timestamp_granularities[]", message));
        }
    }
    let words = granularities.iter().any(|g| g == "word");
    let segments = granularities.is_empty() || granularities.iter().any(|g| g == "segment");
    Ok(Upload { audio, format, words, segments, stream })
}

pub async fn transcriptions(State(app): State<Option<AsrApp>>, multipart: Multipart) -> Response {
    let Some(app) = app else { return not_served("speech-to-text", "--asr-model") };
    transcribe(app, multipart, SEND_TIMEOUT).await
}

async fn transcribe(app: AsrApp, multipart: Multipart, timeout: std::time::Duration) -> Response {
    let upload = match read(multipart, &app.languages()).await {
        Ok(upload) => upload,
        Err((param, message)) => return error(StatusCode::BAD_REQUEST, param, message),
    };
    let Ok(permit) = app.requests.clone().try_acquire_owned() else { return busy() };

    // Decoding and transcription share one blocking thread, which sends each word as it comes.
    // The response starts once the audio has decoded, so a file that is not audio is a 400.
    let (decoded_tx, decoded_rx) = tokio::sync::oneshot::channel();
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Event>(64);
    let (stream, format, words, segments) =
        (upload.stream, upload.format, upload.words, upload.segments);
    let worker = app.clone();
    let done = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let (pcm, rate) = match ptts::audio::decode_bytes(upload.audio.to_vec()) {
            Ok((pcm, rate)) => (pcm, rate as usize),
            Err(e) => {
                let _ = decoded_tx.send(Err(e.to_string()));
                return Ok(0.0);
            }
        };
        if decoded_tx.send(Ok(())).is_err() {
            return Ok(0.0);
        }
        // At the file's rate, resampled as a live stream is, so the words are those the same
        // audio gives live.
        let options = SessionOptions { sample_rate: Some(rate), ..SessionOptions::default() };
        let mut session = worker.transcriber.session(&options)?;
        // Only words are answered. A closed channel means the client is gone: the rest of the
        // audio is not run.
        let mut emit = |event: Event| {
            if matches!(event, Event::Word { .. }) {
                let _ = tx.blocking_send(event);
            }
        };
        for piece in pcm.chunks(rate * PUSH_SECONDS) {
            session.push(piece, &mut emit)?;
            if tx.is_closed() {
                return Ok(session.duration_s());
            }
        }
        session.flush(&mut emit)?;
        Ok::<f64, xn::Error>(session.duration_s())
    });
    match decoded_rx.await {
        Ok(Ok(())) => {}
        Ok(Err(message)) => return error(StatusCode::BAD_REQUEST, Some("file"), message),
        Err(_) => {
            let message = match done.await {
                Ok(Err(e)) => e.to_string(),
                _ => "the transcription task ended before it started".into(),
            };
            return error(StatusCode::INTERNAL_SERVER_ERROR, None, message);
        }
    }

    if stream {
        // Server-sent events, a delta per word. An error after the start can only end it early.
        let body = async_stream(move |out| async move {
            let mut text = String::new();
            while let Some(Event::Word { text: word, .. }) = rx.recv().await {
                let delta = if text.is_empty() { word.clone() } else { format!(" {word}") };
                text.push_str(&delta);
                let event = serde_json::json!({ "type": "transcript.text.delta", "delta": delta });
                if !send_within(&out, Ok(sse(&event)), timeout).await {
                    // Dropping rx unblocks the worker even if its word queue is full.
                    return;
                }
            }
            match done.await {
                Ok(Ok(_)) => {
                    let event = serde_json::json!({ "type": "transcript.text.done", "text": text });
                    send_within(&out, Ok(sse(&event)), timeout).await;
                }
                Ok(Err(e)) => tracing::warn!(error = %e, "transcription failed after it started"),
                Err(e) => tracing::warn!(error = %e, "transcription task failed"),
            }
        });
        let headers =
            [(header::CONTENT_TYPE, "text/event-stream"), (header::CACHE_CONTROL, "no-cache")];
        return (headers, body).into_response();
    }

    let mut all = vec![];
    while let Some(Event::Word { text, start_s, stop_s }) = rx.recv().await {
        all.push(Word { text, start: start_s, end: stop_s });
    }
    let duration = match done.await {
        Ok(Ok(duration)) => duration,
        Ok(Err(e)) => return error(StatusCode::INTERNAL_SERVER_ERROR, None, e.to_string()),
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, None, e.to_string()),
    };
    let language = app.languages().into_iter().next().unwrap_or_default();
    answer(format, &all, duration, &language, words, segments)
}

/// A word and its times, as `verbose_json` lists them.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
struct Word {
    #[serde(rename = "word")]
    text: String,
    start: f64,
    end: f64,
}

/// The words, grouped into segments: a segment ends at a sentence end, before a pause of
/// [`SEGMENT_GAP_S`], or at [`SEGMENT_WORDS`] words.
fn segments(words: &[Word]) -> Vec<&[Word]> {
    let mut out = vec![];
    let mut start = 0;
    for i in 0..words.len() {
        let sentence = words[i].text.ends_with(['.', '?', '!', '…']);
        let pause = words.get(i + 1).is_some_and(|next| next.start - words[i].end > SEGMENT_GAP_S);
        if sentence || pause || i + 1 - start == SEGMENT_WORDS || i + 1 == words.len() {
            out.push(&words[start..=i]);
            start = i + 1;
        }
    }
    out
}

fn text_of(words: &[Word]) -> String {
    words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ")
}

/// `seconds` as `HH:MM:SS` and milliseconds after `separator`: `,` for SubRip, `.` for WebVTT.
fn timestamp(seconds: f64, separator: char) -> String {
    let ms = (seconds.max(0.0) * 1000.0).round() as u64;
    let (h, m, s) = (ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60);
    format!("{h:02}:{m:02}:{s:02}{separator}{:03}", ms % 1000)
}

fn answer(
    format: Format,
    words: &[Word],
    duration: f64,
    language: &str,
    with_words: bool,
    with_segments: bool,
) -> Response {
    let text = text_of(words);
    let plain = |body: String| {
        ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], body).into_response()
    };
    match format {
        Format::Json => json(StatusCode::OK, serde_json::json!({ "text": text })),
        Format::Text => plain(text),
        Format::VerboseJson => {
            let mut body = serde_json::json!({
                "task": "transcribe", "language": language, "duration": duration, "text": text,
            });
            if with_segments {
                let segments: Vec<_> = segments(words)
                    .iter()
                    .enumerate()
                    .map(|(id, s)| {
                        serde_json::json!({
                            "id": id, "seek": 0, "start": s[0].start, "end": s[s.len() - 1].end,
                            "text": text_of(s), "tokens": [], "temperature": 0.0,
                            "avg_logprob": 0.0, "compression_ratio": 0.0, "no_speech_prob": 0.0,
                        })
                    })
                    .collect();
                body["segments"] = segments.into();
            }
            if with_words {
                body["words"] = serde_json::to_value(words).unwrap_or_default();
            }
            json(StatusCode::OK, body)
        }
        Format::Srt | Format::Vtt => {
            let (mut body, separator) = if format == Format::Srt {
                (String::new(), ',')
            } else {
                ("WEBVTT\n\n".into(), '.')
            };
            for (i, s) in segments(words).iter().enumerate() {
                if format == Format::Srt {
                    body += &format!("{}\n", i + 1);
                }
                let (start, end) =
                    (timestamp(s[0].start, separator), timestamp(s[s.len() - 1].end, separator));
                body += &format!("{start} --> {end}\n{}\n\n", text_of(s));
            }
            plain(body)
        }
    }
}

fn sse(event: &serde_json::Value) -> Bytes {
    Bytes::from(format!("data: {event}\n\n"))
}

/// A response body that `produce` writes into.
fn async_stream<F, Fut>(produce: F) -> Body
where
    F: FnOnce(tokio::sync::mpsc::Sender<std::io::Result<Bytes>>) -> Fut,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let (tx, mut rx) = tokio::sync::mpsc::channel(16);
    tokio::spawn(produce(tx));
    Body::from_stream(futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx)))
}

#[cfg(test)]
#[path = "transcription_tests.rs"]
pub(crate) mod tests;
