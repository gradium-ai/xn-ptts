//! `/speech/asr` driven by a fake model, so no weights are needed: [`Echo`] writes back the
//! token each frame encodes, `DELAY` steps later, like a model whose text runs behind the audio.

use super::*;
use graphon::transcriber::{Model, ModelStream, StepOut};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

const SAMPLE_RATE: usize = 24000;
const FRAME_SIZE: usize = 1920;

const DELAY: u64 = 2;
const PAD: u32 = 3;
const MARK: u32 = 0;
const F: f64 = FRAME_SIZE as f64 / SAMPLE_RATE as f64;

fn info() -> ModelInfo {
    ModelInfo {
        sample_rate: SAMPLE_RATE,
        frame_size: FRAME_SIZE,
        delay_steps: DELAY,
        flush_steps: DELAY + 1,
        vad_windows: vec![0.5],
        padding_id: PAD,
        end_of_padding_id: MARK,
        conditions: HashMap::from([("lang".to_string(), "en".to_string())]),
    }
}

/// A frame whose samples are all `token / 1000` stands for that token, 999 for the marker, and
/// silence for padding.
fn frame_of(token: u32) -> Vec<f32> {
    vec![token as f32 / 1000.0; FRAME_SIZE]
}

fn token_of(frame: &[f32]) -> u32 {
    match (frame[frame.len() / 2] * 1000.0).round() as u32 {
        0 => PAD,
        999 => MARK,
        t => t,
    }
}

/// The fake model: each frame's token comes out `DELAY` steps later, and its voice activity says
/// silence for a silent frame. With `lag`, a frame's step runs only on the push after it, like a
/// model that reads audio past its own frame.
struct Echo {
    info: ModelInfo,
    lag: bool,
    /// Pushes wait for this to let them through, when set.
    gate: Option<Arc<Mutex<std::sync::mpsc::Receiver<()>>>>,
}

struct EchoStream {
    lag: bool,
    gate: Option<Arc<Mutex<std::sync::mpsc::Receiver<()>>>>,
    queue: VecDeque<u32>,
    held: Option<Vec<f32>>,
}

impl Model for Echo {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn stream(&self) -> xn::Result<Box<dyn ModelStream>> {
        let queue = std::iter::repeat_n(PAD, DELAY as usize).collect();
        Ok(Box::new(EchoStream { lag: self.lag, gate: self.gate.clone(), queue, held: None }))
    }

    fn decode(&self, tokens: &[u32]) -> xn::Result<String> {
        Ok(tokens.iter().map(|t| format!(" w{t}")).collect())
    }
}

impl EchoStream {
    fn step(&mut self, frame: &[f32]) -> StepOut {
        let token = token_of(frame);
        self.queue.push_back(token);
        let silent = if token == PAD { 1.0 } else { 0.0 };
        StepOut { token: self.queue.pop_front().unwrap(), inactivity: vec![silent] }
    }
}

impl ModelStream for EchoStream {
    fn push(&mut self, frame: &[f32]) -> xn::Result<Vec<StepOut>> {
        if let Some(gate) = &self.gate {
            gate.lock().unwrap().recv().map_err(xn::Error::wrap)?;
        }
        if !self.lag {
            return Ok(vec![self.step(frame)]);
        }
        let held = self.held.replace(frame.to_vec());
        Ok(held.map(|f| self.step(&f)).into_iter().collect())
    }
}

fn app_with(echo: Echo) -> AsrApp {
    let limit = std::num::NonZeroUsize::new(1).unwrap();
    AsrApp::new(Transcriber::from_model(Arc::new(echo)), "echo".into(), limit)
}

fn app(lag: bool) -> AsrApp {
    app_with(Echo { info: info(), lag, gate: None })
}

fn json(msg: serde_json::Value) -> Message {
    Message::Text(msg.to_string().into())
}

fn audio(pcm: &[f32]) -> Message {
    use base64::Engine;
    let bytes: Vec<u8> =
        pcm.iter().flat_map(|&s| ((s * 32768.0).round() as i16).to_le_bytes()).collect();
    let audio = base64::engine::general_purpose::STANDARD.encode(bytes);
    json(serde_json::json!({"type": "audio", "audio": audio}))
}

/// The setup the LiveKit plugin sends: `json_config` as an object.
fn setup_msg() -> Message {
    json(serde_json::json!({"type": "setup", "model_name": "default", "input_format": "pcm",
        "json_config": {"language": "en"}}))
}

fn flush(flush_id: u64) -> Message {
    json(serde_json::json!({"type": "flush", "flush_id": flush_id}))
}

fn end_of_stream() -> Message {
    json(serde_json::json!({"type": "end_of_stream"}))
}

/// Run a session over `messages`, returning every reply.
async fn session(app: AsrApp, messages: Vec<Message>) -> Vec<AsrReply> {
    let (request_tx, mut request_rx) = mpsc::channel(messages.len() + 1);
    for m in messages {
        request_tx.send(m).await.unwrap();
    }
    drop(request_tx);
    let (reply_tx, mut reply_rx) = mpsc::channel(4096);
    let (_cancel_tx, mut cancel_rx) = watch::channel(false);
    run_session(app, &mut request_rx, &reply_tx, &mut cancel_rx).await.unwrap();
    drop(reply_tx);
    let mut replies = vec![];
    while let Some(r) = reply_rx.recv().await {
        replies.push(r);
    }
    replies
}

/// The replies other than `step`, with `ready`'s request id blanked, and the steps'
/// `(step_idx, total_duration_s, inactivity)`.
fn split(replies: Vec<AsrReply>) -> (Vec<AsrReply>, Vec<(u64, f64, f64)>) {
    let (mut others, mut steps) = (vec![], vec![]);
    for r in replies {
        match r {
            AsrReply::Step { step_idx, total_duration_s, vad, step_duration_s } => {
                assert_eq!(step_duration_s, F);
                // -1 for a model without voice activity heads.
                let inactivity = vad.first().map_or(-1.0, |v| v.inactivity_prob);
                steps.push((step_idx, total_duration_s, inactivity));
            }
            AsrReply::Ready { request_id, .. } if request_id.is_empty() => {
                panic!("ready without a request id")
            }
            AsrReply::Ready {
                request_id: _,
                model_name,
                model_ext,
                sample_rate,
                frame_size,
                delay_in_frames,
                text_stream_names,
            } => others.push(AsrReply::Ready {
                request_id: String::new(),
                model_name,
                model_ext,
                sample_rate,
                frame_size,
                delay_in_frames,
                text_stream_names,
            }),
            r => others.push(r),
        }
    }
    (others, steps)
}

fn ready() -> AsrReply {
    AsrReply::Ready {
        request_id: String::new(),
        model_name: "default".into(),
        model_ext: "echo".into(),
        sample_rate: 24000,
        frame_size: 1920,
        delay_in_frames: DELAY,
        text_stream_names: vec!["asr_0".into()],
    }
}

fn word(text: &str, start_s: f64, stop_s: f64) -> [AsrReply; 2] {
    [
        AsrReply::Text { text: text.into(), start_s, stream_id: 0 },
        AsrReply::EndText { stop_s, stream_id: 0 },
    ]
}

fn assert_close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} != {b}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_flush_brings_out_the_held_words_and_its_silence_is_not_the_clients() {
    for lag in [false, true] {
        // Silence, a word of two pieces, silence; a flush; silence, a word of one piece.
        let mut messages = vec![setup_msg()];
        for t in [0, 999, 5, 6, 0] {
            messages.push(audio(&frame_of(t)));
        }
        messages.push(flush(4));
        for t in [0, 999, 7] {
            messages.push(audio(&frame_of(t)));
        }
        messages.push(end_of_stream());
        let (others, steps) = split(session(app(lag), messages).await);
        // Each word is held by the delay until a flush or the end brings it out, and its times
        // count the client's frames only: the first spans frames 1 to 3, the second frame 7.
        let mut expected = vec![ready()];
        expected.extend(word("w5 w6", F, 4.0 * F));
        expected.push(AsrReply::Flushed { flush_id: 4 });
        expected.extend(word("w7", 6.0 * F, 8.0 * F));
        expected.push(AsrReply::EndOfStream);
        assert_eq!(others, expected, "lag {lag}");
        // One step per client frame, numbered and timed without the server's silence.
        assert_eq!(steps.len(), 8, "lag {lag}");
        for (i, &(idx, total, _)) in steps.iter().enumerate() {
            assert_eq!(idx, i as u64);
            assert_close(total, F * (i + 1) as f64);
        }
        let inactivity: Vec<f64> = steps.iter().map(|s| s.2).collect();
        assert_eq!(inactivity, [1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], "lag {lag}");
    }
}

/// `audio` messages of `pcm` resampled from 24 kHz to `rate`, in `format`'s samples.
fn audio_at(pcm: &[f32], rate: usize) -> Message {
    let mut resample = ptts::audio::Resampler::new(SAMPLE_RATE, rate, FRAME_SIZE).unwrap();
    let mut out = resample.push(pcm).unwrap();
    out.extend(resample.flush().unwrap());
    audio(&out)
}

#[tokio::test(flavor = "multi_thread")]
async fn audio_at_another_rate_is_read_at_the_sessions() {
    let pcm: Vec<f32> = [0, 999, 5, 6, 0, 0, 0].iter().flat_map(|&t| frame_of(t)).collect();
    let setup = json(serde_json::json!({"type": "setup", "input_format": "pcm_16000"}));
    let messages = vec![setup, audio_at(&pcm, 16000), end_of_stream()];
    let (others, steps) = split(session(app(false), messages).await);
    let mut expected = vec![ready()];
    expected.extend(word("w5 w6", F, 4.0 * F));
    expected.push(AsrReply::EndOfStream);
    assert_eq!(others, expected);
    assert_eq!(steps.len(), 7);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_partial_frame_is_run_before_the_flush() {
    let messages = vec![
        setup_msg(),
        audio(&frame_of(999)),
        audio(&frame_of(5)[..1000]),
        flush(1),
        audio(&frame_of(0)),
    ];
    let (others, steps) = split(session(app(false), messages).await);
    let partial = 1000.0 / SAMPLE_RATE as f64;
    let mut expected = vec![ready()];
    expected.extend(word("w5", 0.0, F + partial));
    expected.push(AsrReply::Flushed { flush_id: 1 });
    assert_eq!(others, expected);
    // The partial frame's step covers its 1000 samples, padded with the flush's silence.
    let totals: Vec<f64> = steps.iter().map(|s| s.1).collect();
    assert_eq!(totals.len(), 3);
    assert_close(totals[1], F + partial);
    assert_close(totals[2], 2.0 * F + partial);
}

#[tokio::test(flavor = "multi_thread")]
async fn errors_answer_in_the_protocol_and_keep_the_session() {
    let messages = vec![
        audio(&frame_of(0)),
        json(serde_json::json!({"type": "setup", "input_format": "mp3"})),
        Message::Text("{".into()),
        setup_msg(),
        setup_msg(),
        end_of_stream(),
    ];
    let replies = session(app(false), messages).await;
    let codes: Vec<u32> = replies
        .iter()
        .filter_map(|r| match r {
            AsrReply::Error { code, .. } => Some(*code),
            _ => None,
        })
        .collect();
    assert_eq!(codes, [400, 400, 400, 400]);
    assert_eq!(replies.last(), Some(&AsrReply::EndOfStream));
}

#[tokio::test(flavor = "multi_thread")]
async fn warnings_are_logged_when_asked_for() {
    let setup = json(serde_json::json!({"type": "setup", "input_format": "pcm",
        "json_config": "{\"temp\": 0.5}", "log_level": "info"}));
    let (others, _) = split(session(app(false), vec![setup, end_of_stream()]).await);
    let log =
        AsrReply::Log { level: "warning".into(), message: "unused json_config keys: temp".into() };
    assert_eq!(others, [ready(), log, AsrReply::EndOfStream]);
}

fn setup_config(
    json: Option<&serde_json::Value>,
) -> std::result::Result<SessionConfig, (u32, String)> {
    setup(&info(), json)
}

#[test]
fn json_config_sets_the_flush_and_warns_about_the_rest() {
    let defaults = setup_config(None).unwrap();
    let expected = SessionConfig { initial_silence_frames: 2, flush_frames: 3, warnings: vec![] };
    assert_eq!(defaults, expected);
    // The plugin sends an object, other clients a string.
    let text = r#"{"language": "en", "additional_flush_frames": 5, "temp": 0.1, "keywords": {}}"#;
    let object: serde_json::Value = serde_json::from_str(text).unwrap();
    for value in [object, serde_json::Value::String(text.into())] {
        let config = setup_config(Some(&value)).unwrap();
        assert_eq!(config.flush_frames, DELAY + 5);
        assert_eq!(config.warnings, ["unused json_config keys: keywords, temp"]);
    }
    let value = serde_json::json!({"language": "fr", "initial_silence_frames": 99,
        "delay_in_frames": 2});
    let config = setup_config(Some(&value)).unwrap();
    assert_eq!(config.initial_silence_frames, 50);
    assert_eq!(config.warnings.len(), 2);
    assert!(config.warnings[0].contains("transcribes en"));
    for bad in [
        serde_json::json!({"additional_flush_frames": 81}),
        serde_json::json!({"language": 3}),
        serde_json::json!([1]),
        serde_json::json!("not json"),
    ] {
        assert_eq!(setup_config(Some(&bad)).unwrap_err().0, 400, "{bad}");
    }
}

#[test]
fn log_levels_are_opt_in() {
    assert!(!wants_log(None, "warning"));
    assert!(wants_log(Some("debug"), "warning"));
    assert!(wants_log(Some("WARNING"), "warning"));
    assert!(!wants_log(Some("error"), "warning"));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_busy_model_stops_the_session_reading() {
    let (open, gate) = std::sync::mpsc::channel();
    let app = app_with(Echo { info: info(), lag: false, gate: Some(Arc::new(Mutex::new(gate))) });
    let frames = INPUT_QUEUE + 20;
    let (request_tx, mut request_rx) = mpsc::channel(frames + 1);
    request_tx.send(setup_msg()).await.unwrap();
    for _ in 0..frames {
        request_tx.send(audio(&frame_of(0))).await.unwrap();
    }
    let (reply_tx, mut reply_rx) = mpsc::channel(4096);
    let (_cancel_tx, mut cancel_rx) = watch::channel(false);
    let run = tokio::spawn(async move {
        run_session(app, &mut request_rx, &reply_tx, &mut cancel_rx).await.unwrap();
    });
    // The model holds its first push, so the input queue fills and the rest stays unread.
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let unread = request_tx.max_capacity() - request_tx.capacity();
    assert!(unread > 2, "the session read {} of {} requests", frames + 1 - unread, frames + 1);
    // Let every push through (the leading silence's too): the session reads the rest.
    for _ in 0..frames + 2 {
        open.send(()).unwrap();
    }
    drop(request_tx);
    run.await.unwrap();
    let mut steps = 0;
    while let Some(r) = reply_rx.recv().await {
        steps += usize::from(matches!(r, AsrReply::Step { .. }));
    }
    assert_eq!(steps, frames);
}

#[tokio::test(flavor = "multi_thread")]
async fn without_a_model_the_route_answers_501() {
    use futures_util::StreamExt;
    let router = axum::Router::new()
        .route("/speech/asr", axum::routing::any(ws_handler))
        .with_state(None::<AsrApp>);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("ws://{}/speech/asr", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let (mut ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
    let msg = ws.next().await.unwrap().unwrap().into_text().unwrap();
    let reply: AsrReply = serde_json::from_str(&msg).unwrap();
    assert!(matches!(reply, AsrReply::Error { code: 501, .. }));
    server.abort();
}

/// With a real export (`GRAPHON_MODEL`) and raw f32 24 kHz speech (`GRAPHON_PCM`): every client
/// frame gets its step, and a session flushed at the end of the audio writes what one pass
/// of the model over the same audio and silence does.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires GRAPHON_MODEL (an export folder) and GRAPHON_PCM (raw f32le 24 kHz speech)"]
async fn a_real_model_writes_what_one_pass_does() {
    use clap::Parser;
    use graphon::SpeechStream;
    use ptts::Tokenizer;
    let dir = std::env::var("GRAPHON_MODEL").unwrap();
    let bytes = std::fs::read(std::env::var("GRAPHON_PCM").unwrap()).unwrap();
    let (samples, _) = bytes.as_chunks::<4>();
    let pcm: Vec<f32> = samples.iter().map(|&b| f32::from_le_bytes(b)).collect();
    let args = ["server", "--asr-model", &dir, "--asr-quant", "q8_0", "--device", "cpu"];
    let args = crate::Args::try_parse_from(args).unwrap();
    let app = crate::load_asr(&args).await.unwrap().unwrap();
    let info = app.transcriber.info().clone();
    let mut messages = vec![setup_msg()];
    // Chunks of 20 ms, as LiveKit sends them.
    messages.extend(pcm.chunks(480).map(audio));
    messages.push(flush(1));
    messages.push(end_of_stream());
    let (others, steps) = split(session(app, messages).await);
    assert_eq!(steps.len(), pcm.len().div_ceil(FRAME_SIZE));
    assert_close(steps.last().unwrap().1, pcm.len() as f64 / SAMPLE_RATE as f64);
    let flushed = others.iter().position(|r| r == &AsrReply::Flushed { flush_id: 1 }).unwrap();
    let mut words = vec![];
    let mut last_start = 0.0;
    for r in &others[..flushed] {
        if let AsrReply::Text { text, start_s, .. } = r {
            assert!(*start_s >= last_start && *start_s <= pcm.len() as f64 / 24000.0);
            last_start = *start_s;
            words.push(text.clone());
        }
    }
    // The same audio through the model in one pass: the leading silence, the audio as the
    // server quantizes it, its last frame padded, then the flush's silence.
    let checkpoint = graphon::checkpoint::Checkpoint::open(&dir, Default::default()).unwrap();
    let model = graphon::Graphon::<xn::quantized::Q80F32>::load(&checkpoint, xn::CPU).unwrap();
    let model = Arc::new(model);
    let pieces = graphon::tokenizer::Pieces::load(&checkpoint.tokenizer).unwrap();
    let mut stream = model.stream().unwrap();
    let mut input = vec![0f32; 2 * FRAME_SIZE];
    input.extend(
        pcm.iter()
            .map(|&s| ((s * 32768.0).round().clamp(-32768.0, 32767.0) as i16) as f32 / 32768.0),
    );
    let flush_frames = info.flush_steps as usize;
    input.resize((input.len().div_ceil(FRAME_SIZE) + flush_frames) * FRAME_SIZE, 0.0);
    let tokens = stream.push(&input).unwrap();
    let text: Vec<u32> = tokens.into_iter().filter(|&t| stream.is_text(t)).collect();
    let expected = pieces.decode(&text).unwrap();
    assert!(!words.is_empty());
    assert_eq!(words.join(" "), expected.split_whitespace().collect::<Vec<_>>().join(" "));
}

#[test]
fn a_flush_id_can_be_a_string_of_a_number() {
    let parse = |id: serde_json::Value| {
        serde_json::from_value::<AsrRequest>(serde_json::json!({"type": "flush", "flush_id": id}))
    };
    for (id, expected) in [(serde_json::json!(7), 7), (serde_json::json!("1"), 1)] {
        assert!(
            matches!(parse(id).unwrap(), AsrRequest::Flush { flush_id } if flush_id == expected)
        );
    }
    assert!(matches!(
        parse(serde_json::json!(u64::MAX.to_string())).unwrap(),
        AsrRequest::Flush { flush_id: u64::MAX }
    ));
    for bad in
        [serde_json::json!(-1), serde_json::json!("a"), serde_json::json!("18446744073709551616")]
    {
        assert!(parse(bad).is_err());
    }
}
