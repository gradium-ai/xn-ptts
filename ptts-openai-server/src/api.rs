//! What both directions of the OpenAI-compatible API share: `GET /v1/models` and `GET /health`,
//! which clients probe, and errors in OpenAI's shape. `crate::speech` is text-to-speech,
//! `POST /v1/audio/speech`, and `crate::transcription` speech-to-text,
//! `POST /v1/audio/transcriptions`.

use crate::asr_model::AsrApp;
use crate::tts_model::TtsApp;
use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};

/// How long a client may stop reading before its response is ended and its slot freed.
pub const SEND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Bound the wait for room in a streaming response so a stalled reader cannot keep a slot.
pub async fn send_within<T>(
    tx: &tokio::sync::mpsc::Sender<T>,
    item: T,
    timeout: std::time::Duration,
) -> bool {
    match tokio::time::timeout(timeout, tx.send(item)).await {
        Ok(sent) => sent.is_ok(),
        Err(_) => {
            tracing::warn!(
                "client stopped reading for {}s; ending the response",
                timeout.as_secs()
            );
            false
        }
    }
}

/// The models this server serves: its text-to-speech checkpoint with the languages its config
/// declares, and its speech-to-text export with the language it was made for.
pub async fn models(State((tts, asr)): State<(Option<TtsApp>, Option<AsrApp>)>) -> Response {
    let mut data = vec![];
    if let Some(tts) = tts {
        data.push(serde_json::json!({
            "id": tts.model_name, "object": "model", "created": 0, "owned_by": "gradium",
            "languages": tts.synth.languages(),
        }));
    }
    if let Some(asr) = asr {
        data.push(serde_json::json!({
            "id": asr.model_name, "object": "model", "created": 0, "owned_by": "gradium",
            "languages": asr.languages(),
        }));
    }
    json(StatusCode::OK, serde_json::json!({ "object": "list", "data": data }))
}

pub async fn health() -> Response {
    json(StatusCode::OK, serde_json::json!({ "status": "ok" }))
}

/// An error in OpenAI's shape, which client SDKs parse into their own error types.
pub fn error(status: StatusCode, param: Option<&str>, message: impl Into<String>) -> Response {
    let kind = if status.is_client_error() { "invalid_request_error" } else { "server_error" };
    let error = serde_json::json!({
        "message": message.into(), "type": kind, "param": param, "code": null,
    });
    json(status, serde_json::json!({ "error": error }))
}

/// No slot is free for one more request.
pub fn busy() -> Response {
    json(
        StatusCode::TOO_MANY_REQUESTS,
        serde_json::json!({ "error": {
            "message": "the server is busy; retry after an active request finishes",
            "type": "server_error", "param": null, "code": "server_busy",
        }}),
    )
}

/// An endpoint of a direction this server was started without: `what` is it, `flag` the flag
/// that gives it a model.
pub fn not_served(what: &str, flag: &str) -> Response {
    let message = format!("this server serves no {what}; start it with {flag}");
    error(StatusCode::NOT_IMPLEMENTED, None, message)
}

pub fn json(status: StatusCode, value: serde_json::Value) -> Response {
    (status, [(header::CONTENT_TYPE, "application/json")], value.to_string()).into_response()
}
