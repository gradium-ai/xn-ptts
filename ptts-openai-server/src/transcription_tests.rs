//! `/v1/audio/transcriptions` on a fake model, so no weights are needed: [`Script`] writes a set
//! token stream, whatever the audio.

use super::*;
use axum::extract::FromRequest;
use graphon::transcriber::{Model, ModelInfo, ModelStream, StepOut, Transcriber};
use std::sync::Arc;

const PAD: u32 = 3;
const MARK: u32 = 0;
const RATE: usize = 24000;
const FRAME: usize = 1920;
const STEP_S: f64 = FRAME as f64 / RATE as f64;

/// Writes `tokens`, one per step, then padding. Words decode to `w<token>`, with `.` for 9.
struct Script(Vec<u32>, ModelInfo);

struct ScriptStream(std::vec::IntoIter<u32>);

impl Model for Script {
    fn info(&self) -> &ModelInfo {
        &self.1
    }

    fn stream(&self) -> xn::Result<Box<dyn ModelStream>> {
        Ok(Box::new(ScriptStream(self.0.clone().into_iter())))
    }

    fn decode(&self, tokens: &[u32]) -> xn::Result<String> {
        Ok(tokens.iter().map(|&t| if t == 9 { ".".into() } else { format!(" w{t}") }).collect())
    }
}

impl ModelStream for ScriptStream {
    fn push(&mut self, _frame: &[f32]) -> xn::Result<Vec<StepOut>> {
        Ok(vec![StepOut { token: self.0.next().unwrap_or(PAD), inactivity: vec![] }])
    }
}

/// A server whose model, past the two steps of leading silence, writes two words a sentence,
/// then after a pause a third, each `delay` steps after its audio.
pub(crate) fn app() -> AsrApp {
    scripted(vec![PAD, PAD, PAD, MARK, 5, MARK, 6, 9, PAD, PAD, PAD, PAD, PAD, PAD, MARK, 7])
}

fn scripted(tokens: Vec<u32>) -> AsrApp {
    let info = ModelInfo {
        sample_rate: RATE,
        frame_size: FRAME,
        delay_steps: 1,
        flush_steps: 3,
        vad_windows: vec![],
        padding_id: PAD,
        end_of_padding_id: MARK,
        conditions: [("lang".to_string(), "en".to_string())].into(),
    };
    let transcriber = Transcriber::from_model(Arc::new(Script(tokens, info)));
    AsrApp::new(transcriber, "script".into(), "https://example.com".into(), 1)
}

/// `steps` steps of silence, as a WAV file.
fn wav(steps: usize) -> Vec<u8> {
    let mut wav = vec![];
    ptts::wav::write_header(&mut wav, RATE as u32, 1, None).unwrap();
    ptts::wav::write_samples(&mut wav, &vec![0f32; steps * FRAME]).unwrap();
    wav
}

/// POST `fields`, and `file` as the upload when given.
async fn post(app: AsrApp, file: Option<Vec<u8>>, fields: &[(&str, &str)]) -> (StatusCode, String) {
    let response = transcriptions(State(Some(app)), upload(file, fields).await).await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, String::from_utf8(body.to_vec()).unwrap())
}

async fn upload(file: Option<Vec<u8>>, fields: &[(&str, &str)]) -> Multipart {
    let boundary = "XyZ";
    let mut body = vec![];
    for (name, value) in fields {
        body.extend(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .into_bytes(),
        );
    }
    if let Some(file) = file {
        body.extend(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
            )
            .into_bytes(),
        );
        body.extend(file);
        body.extend(b"\r\n");
    }
    body.extend(format!("--{boundary}--\r\n").into_bytes());
    let request = axum::http::Request::builder()
        .method("POST")
        .header(header::CONTENT_TYPE, format!("multipart/form-data; boundary={boundary}"))
        .body(Body::from(body))
        .unwrap();
    Multipart::from_request(request, &()).await.unwrap()
}

#[tokio::test]
async fn an_unread_transcript_releases_its_slot() {
    use std::time::Duration;

    // Enough words to fill both the response and the worker queues.
    let app = scripted([MARK, 5].repeat(160));
    let multipart = upload(Some(wav(320)), &[("stream", "true")]).await;
    let response = transcribe(app.clone(), multipart, Duration::from_millis(100)).await;
    assert_eq!(response.status(), StatusCode::OK);
    // Keep the response open without reading it until the worker gives up.
    let permit = tokio::time::timeout(Duration::from_secs(5), app.requests.acquire())
        .await
        .expect("stalled response held the transcription slot")
        .unwrap();
    drop(permit);
    let body = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
    let body = std::str::from_utf8(&body).unwrap();
    assert!(body.contains("transcript.text.delta"));
    assert!(!body.contains("transcript.text.done"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_is_transcribed_in_each_format() {
    let (status, body) = post(app(), Some(wav(16)), &[]).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body, r#"{"text":"w5 w6. w7"}"#);
    let (_, text) = post(app(), Some(wav(16)), &[("response_format", "text")]).await;
    assert_eq!(text, "w5 w6. w7");

    let fields = [
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word"),
        ("timestamp_granularities[]", "segment"),
        ("language", "en-US"),
        ("model", "whisper-1"),
    ];
    let (_, body) = post(app(), Some(wav(16)), &fields).await;
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["language"], "en");
    assert!((v["duration"].as_f64().unwrap() - 16.0 * STEP_S).abs() < 1e-9);
    // The leading silence is the session's: a word marked at step k started at k - 1 - 2.
    let words: Vec<_> = v["words"].as_array().unwrap().iter().map(|w| w["word"].clone()).collect();
    assert_eq!(words, ["w5", "w6.", "w7"]);
    assert!((v["words"][0]["start"].as_f64().unwrap() - 0.0).abs() < 1e-9);
    assert!((v["words"][2]["start"].as_f64().unwrap() - 11.0 * STEP_S).abs() < 1e-9);
    let segments: Vec<_> =
        v["segments"].as_array().unwrap().iter().map(|s| s["text"].clone()).collect();
    assert_eq!(segments, ["w5 w6.", "w7"]);

    let (_, srt) = post(app(), Some(wav(16)), &[("response_format", "srt")]).await;
    assert!(srt.starts_with("1\n00:00:00,000 --> "), "{srt}");
    assert!(srt.contains("\nw5 w6.\n\n2\n00:00:00,880 --> "), "{srt}");
    let (_, vtt) = post(app(), Some(wav(16)), &[("response_format", "vtt")]).await;
    assert!(vtt.starts_with("WEBVTT\n\n00:00:00.000 --> "), "{vtt}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_streamed_transcript_is_a_delta_per_word() {
    let (status, body) = post(app(), Some(wav(16)), &[("stream", "true")]).await;
    assert_eq!(status, StatusCode::OK);
    let events: Vec<serde_json::Value> = body
        .split("\n\n")
        .filter_map(|e| e.strip_prefix("data: "))
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    let deltas: Vec<_> = events.iter().filter_map(|e| e["delta"].as_str()).collect();
    assert_eq!(deltas, ["w5", " w6.", " w7"]);
    assert_eq!(events.last().unwrap()["type"], "transcript.text.done");
    assert_eq!(events.last().unwrap()["text"], "w5 w6. w7");
}

#[tokio::test(flavor = "multi_thread")]
async fn bad_requests_name_their_field() {
    let param = |body: &str| -> String {
        let v: serde_json::Value = serde_json::from_str(body).unwrap();
        v["error"]["param"].as_str().unwrap_or_default().to_string()
    };
    let (status, body) = post(app(), None, &[]).await;
    assert_eq!((status, param(&body)), (StatusCode::BAD_REQUEST, "file".into()));
    let (status, body) = post(app(), Some(b"not audio".to_vec()), &[]).await;
    assert_eq!((status, param(&body)), (StatusCode::BAD_REQUEST, "file".into()));
    let (_, body) = post(app(), Some(wav(4)), &[("response_format", "mp3")]).await;
    assert_eq!(param(&body), "response_format");
    let (_, body) = post(app(), Some(wav(4)), &[("language", "fr")]).await;
    assert_eq!(param(&body), "language");
    let (_, body) = post(app(), Some(wav(4)), &[("timestamp_granularities[]", "char")]).await;
    assert_eq!(param(&body), "timestamp_granularities[]");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_busy_server_answers_429_and_one_without_a_model_501() {
    let app = app();
    let permit = app.requests.clone().try_acquire_owned().unwrap();
    let (status, _) = post(app.clone(), Some(wav(4)), &[]).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    drop(permit);
    let response = crate::api::not_served("speech-to-text", "--asr-model");
    assert_eq!(response.status(), StatusCode::NOT_IMPLEMENTED);
}

#[test]
fn timestamps_and_segments() {
    assert_eq!(timestamp(3725.0456, ','), "01:02:05,046");
    assert_eq!(timestamp(0.0, '.'), "00:00:00.000");
    let word = |text: &str, start: f64, end: f64| Word { text: text.into(), start, end };
    let words =
        [word("a", 0.0, 0.2), word("b?", 0.3, 0.5), word("c", 0.6, 0.7), word("d", 2.0, 2.1)];
    let texts: Vec<_> = segments(&words).iter().map(|s| text_of(s)).collect();
    // A question ends one, and the pause after `c` another.
    assert_eq!(texts, ["a b?", "c", "d"]);
    assert!(segments(&[]).is_empty());
}
