//! The Wyoming protocol, which Home Assistant uses to talk to local voice services. A connection
//! carries events, each a JSON header line followed by optional JSON data and a binary payload.
//! `describe` lists what the server serves, text-to-speech, speech-to-text or both.
//!
//! Text to speech: `synthesize` speaks a text, and `synthesize-start`, `-chunk` and `-stop` speak a
//! reply a sentence at a time while it is still being written. A request names a voice but never
//! a language, so each voice is listed in one language, the voice catalog's for a catalog voice
//! and `--lang` for any other, and its text is normalized as that language.
//!
//! Speech to text: `transcribe`, then the audio as `audio-start`, `audio-chunk`s and `audio-stop`.
//! The audio runs through the model as it arrives, and the transcript so far comes back as
//! `transcript-chunk`s between `transcript-start` and `transcript-stop`, then whole as
//! `transcript`, for clients that do not stream.
//!
//! Requests share the HTTP API's slots for their direction, but wait for one instead of being
//! turned away.

use crate::asr_model::AsrApp;
use crate::speech::next_seed;
use crate::tts_model::TtsApp;
use anyhow::Context as _;
use graphon::transcriber::{Event as Heard, Session, SessionOptions, Transcriber};
use ptts::audio::Resampler;
use ptts::preprocess::{Normalize, Rules};
use ptts::synth::SpeechOptions;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::sync::Semaphore;

/// Sent in every header, as the Python library sends its own version. Clients do not check it.
const VERSION: &str = "1.7.0";

/// The most a header line, an event's JSON data and its payload may take: far above what a real
/// client sends, a text and a voice name, or an `audio-chunk` of a fraction of a second.
const MAX_HEADER: usize = 64 * 1024;
const MAX_DATA: usize = 1 << 20;
const MAX_PAYLOAD: usize = 16 << 20;

/// How long a client may stop reading before its connection is closed and its slot freed.
const SEND_TIMEOUT: Duration = Duration::from_secs(30);

/// How long a connection may send nothing before it is closed. Home Assistant opens one per
/// request, so this only ends abandoned ones.
const IDLE_TIMEOUT: Duration = Duration::from_secs(300);

/// Streamed text is spoken once a sentence ends at least this many characters in, so that an
/// abbreviation such as "Dr." is not spoken on its own; or once this much has arrived without one.
const MIN_PIECE_CHARS: usize = 20;
const MAX_PENDING_BYTES: usize = 4096;

/// Generates speech. A trait so the protocol can be tested without a checkpoint.
pub trait Speaker: Send + Sync + 'static {
    fn speak(&self, text: &str, opts: &SpeechOptions) -> ptts::Result<Pcm>;
}

/// The audio of one request, a chunk at a time.
pub type Pcm = Box<dyn Iterator<Item = ptts::Result<Vec<f32>>>>;

impl Speaker for TtsApp {
    fn speak(&self, text: &str, opts: &SpeechOptions) -> ptts::Result<Pcm> {
        Ok(Box::new(self.synth.stream_with(text, opts)?))
    }
}

pub struct Server<S> {
    tts: Option<Tts<S>>,
    asr: Option<Asr>,
    /// The encoded `info` event.
    info: Vec<u8>,
}

/// What text-to-speech needs.
struct Tts<S> {
    speaker: S,
    voices: Vec<String>,
    /// The voice of a request that names none, or `default`.
    default_voice: String,
    /// How each voice's text is normalized: as the language it is listed in.
    normalize: HashMap<String, Normalize>,
    requests: Arc<Semaphore>,
    seed_base: u64,
    sample_rate: u32,
}

/// What speech-to-text needs.
struct Asr {
    transcriber: Transcriber,
    requests: Arc<Semaphore>,
    /// The language a transcript is in.
    language: Option<String>,
}

impl Server<TtsApp> {
    pub fn new(tts: Option<&TtsApp>, asr: Option<&AsrApp>) -> anyhow::Result<Self> {
        let mut info = serde_json::Map::new();
        info.insert("tts".into(), json!([]));
        let tts = match tts {
            Some(app) => {
                let languages = voice_languages(app)?;
                info.insert("tts".into(), json!([tts_program(app, &languages)]));
                let normalize = languages.into_iter().map(|(v, (_, n))| (v, n)).collect();
                Some(Tts {
                    speaker: app.clone(),
                    voices: app.voices.clone(),
                    default_voice: app.default_voice.clone(),
                    normalize,
                    requests: app.requests.clone(),
                    seed_base: app.seed_base,
                    sample_rate: app.sample_rate,
                })
            }
            None => None,
        };
        let asr = asr.map(|app| {
            info.insert("asr".into(), json!([asr_program(app)]));
            Asr {
                transcriber: app.transcriber.clone(),
                requests: app.requests.clone(),
                language: app.languages().into_iter().next(),
            }
        });
        Ok(Self { tts, asr, info: encode("info", &Value::Object(info), &[]) })
    }
}

/// Each voice's language, and how its text is normalized: the voice catalog's language for a
/// catalog voice, with the server's `--rewrites`, and `--lang` for any other. A catalog language
/// the normalizer does not know is listed, and its text left as written.
fn voice_languages(app: &TtsApp) -> anyhow::Result<HashMap<String, (String, Normalize)>> {
    languages_of(&app.voices, &app.voice_languages, app.normalize, app.rewrites)
}

/// [`voice_languages`] for `voices`, given the catalog's language for some of them, `normalize`
/// for the others and `rewrites` for the catalog's.
fn languages_of(
    voices: &[String],
    catalog: &HashMap<String, String>,
    normalize: Normalize,
    rewrites: Rules,
) -> anyhow::Result<HashMap<String, (String, Normalize)>> {
    let lang = normalize.as_str();
    anyhow::ensure!(
        lang != "none",
        "Wyoming lists each voice with its language: set --lang to the one the checkpoint speaks"
    );
    let language = |voice: &String| match catalog.get(voice) {
        Some(language) => match language.parse::<Normalize>() {
            Ok(own) => (language.clone(), own.with_rules(rewrites)),
            Err(_) => (language.clone(), Normalize::OFF),
        },
        None => (lang.to_string(), normalize),
    };
    Ok(voices.iter().map(|v| (v.clone(), language(v))).collect())
}

fn tts_program(app: &TtsApp, languages: &HashMap<String, (String, Normalize)>) -> Value {
    let attribution = json!({ "name": app.model_name, "url": app.model_url });
    let voices: Vec<_> = (app.voices.iter())
        .map(|v| {
            json!({
                "name": v, "description": v, "attribution": attribution, "installed": true,
                "languages": [languages[v].0],
            })
        })
        .collect();
    json!({
        "name": "Phonon",
        "description": "Phonon text to speech",
        "attribution": { "name": "Gradium", "url": env!("CARGO_PKG_REPOSITORY") },
        "installed": true,
        "version": env!("CARGO_PKG_VERSION"),
        "voices": voices,
        "supports_synthesize_streaming": true,
    })
}

fn asr_program(app: &AsrApp) -> Value {
    let model = json!({
        "name": app.model_name,
        "description": app.model_name,
        "attribution": { "name": app.model_name, "url": app.model_url },
        "installed": true,
        "languages": app.languages(),
    });
    json!({
        "name": "Graphon",
        "description": "Graphon speech to text",
        "attribution": { "name": "Gradium", "url": env!("CARGO_PKG_REPOSITORY") },
        "installed": true,
        "version": env!("CARGO_PKG_VERSION"),
        "models": [model],
        "supports_transcript_streaming": true,
    })
}

impl<S> Tts<S> {
    /// The voice a request's `voice` names, matched as on the HTTP API, or the default voice
    /// when it names none or `default`.
    fn voice(&self, voice: Option<&Value>) -> Result<String, String> {
        let Some(name) = voice.and_then(|v| v.get("name")).and_then(Value::as_str) else {
            return Ok(self.default_voice.clone());
        };
        let voice = crate::compat::resolve(name, &self.voices)?;
        Ok(voice.unwrap_or_else(|| self.default_voice.clone()))
    }
}

/// Accept connections on `listener` until the process ends.
pub async fn serve<S: Speaker>(listener: tokio::net::TcpListener, server: Arc<Server<S>>) {
    loop {
        match listener.accept().await {
            Ok((stream, _)) => {
                let _ = stream.set_nodelay(true);
                let (read, write) = stream.into_split();
                let server = server.clone();
                tokio::spawn(async move {
                    let read = tokio::io::BufReader::new(read);
                    if let Err(e) = connection(read, write, server).await {
                        tracing::debug!(error = %e, "wyoming connection ended");
                    }
                });
            }
            Err(e) => {
                // Out of file descriptors, most likely. Wait rather than spin.
                tracing::warn!(error = %e, "cannot accept a wyoming connection");
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        }
    }
}

/// Text in progress between `synthesize-start` and `synthesize-stop`.
struct Stream {
    /// An unknown voice is `Err`: the error has been sent, and the rest of the stream is ignored.
    voice: Result<String, String>,
    pending: String,
    /// Whether `audio-start` has been sent.
    started: bool,
}

/// Audio being transcribed, between `transcribe` and `audio-stop`.
struct Listening {
    /// Taken while the model runs on a piece of audio.
    session: Option<Session>,
    _permit: tokio::sync::OwnedSemaphorePermit,
    /// The rate and channels `audio-start` gave.
    format: Option<(u32, usize)>,
    resampler: Option<Resampler>,
    words: Vec<String>,
    /// Whether `transcript-start` has been sent.
    started: bool,
}

/// Serve one connection. Events are handled in order, so while a sentence is spoken or audio
/// transcribed, the events after it wait in the socket.
async fn connection<R, W, S>(
    mut read: R,
    mut write: W,
    server: Arc<Server<S>>,
) -> anyhow::Result<()>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin,
    S: Speaker,
{
    let mut stream: Option<Stream> = None;
    let mut listening: Option<Listening> = None;
    while let Some(event) = tokio::time::timeout(IDLE_TIMEOUT, read_event(&mut read)).await?? {
        let text = event.data.get("text").and_then(Value::as_str).unwrap_or_default().to_string();
        let kind = event.kind.as_str();
        if kind.starts_with("synthesize") && server.tts.is_none() {
            send(&mut write, &error("this server serves no text-to-speech")).await?;
            continue;
        }
        if (kind == "transcribe" || kind.starts_with("audio-")) && server.asr.is_none() {
            send(&mut write, &error("this server serves no speech-to-text")).await?;
            continue;
        }
        // Only asked for by `synthesize` events, which a server without text-to-speech refused.
        let voice = || match &server.tts {
            Some(tts) => tts.voice(event.data.get("voice")),
            None => Err("this server serves no text-to-speech".to_string()),
        };
        match kind {
            "describe" => send(&mut write, &server.info).await?,
            "ping" => send(&mut write, &encode("pong", &json!({ "text": text }), &[])).await?,
            // Inside a stream, Home Assistant also sends the whole text this way, for servers
            // that predate streaming. It is spoken already.
            "synthesize" if stream.is_some() => {}
            "synthesize" => {
                let mut started = false;
                match voice() {
                    Ok(voice) => {
                        speak(&server, &mut write, text, voice, false, &mut started).await?
                    }
                    Err(message) => send(&mut write, &error(&message)).await?,
                }
                // A client may wait for `audio-stop`, so it ends every request, failed or not.
                if !started {
                    send(&mut write, &audio_start(tts_rate(&server))).await?;
                }
                send(&mut write, &encode("audio-stop", &json!({}), &[])).await?;
            }
            "synthesize-start" => {
                let voice = voice();
                if let Err(message) = &voice {
                    send(&mut write, &error(message)).await?;
                }
                stream = Some(Stream { voice, pending: String::new(), started: false });
            }
            "synthesize-chunk" => {
                if let Some(Stream { voice: Ok(voice), pending, started }) = &mut stream {
                    pending.push_str(&text);
                    if let Some(piece) = take_sentences(pending) {
                        speak(&server, &mut write, piece, voice.clone(), true, started).await?;
                    }
                }
            }
            "synthesize-stop" => {
                if let Some(Stream { voice: Ok(voice), pending, mut started }) = stream.take() {
                    speak(&server, &mut write, pending, voice, true, &mut started).await?;
                    if started {
                        send(&mut write, &encode("audio-stop", &json!({}), &[])).await?;
                    }
                }
                send(&mut write, &encode("synthesize-stopped", &json!({}), &[])).await?;
            }
            // A client may start with the audio, without `transcribe`.
            "transcribe" | "audio-start" | "audio-chunk" | "audio-stop" => {
                let Some(asr) = &server.asr else { continue };
                if listening.is_none() || kind == "transcribe" {
                    // Release the previous session's permit before waiting for a new one.
                    drop(listening.take());
                    listening = Some(listen(asr).await?);
                }
                let Some(state) = &mut listening else { continue };
                let heard = match kind {
                    "audio-start" => start_audio(state, &event.data, asr).map(|()| None),
                    "audio-chunk" => hear(state, &event.payload, asr).await.map(Some),
                    "audio-stop" => stop_audio(state).await.map(Some),
                    _ => Ok(None),
                };
                match heard {
                    Ok(Some(words)) => {
                        tell(&mut write, state, words).await?;
                        if kind == "audio-stop" {
                            let text = state.words.join(" ");
                            if !state.started {
                                send(&mut write, &encode("transcript-start", &json!({}), &[]))
                                    .await?;
                            }
                            send(&mut write, &encode("transcript-stop", &json!({}), &[])).await?;
                            let mut transcript = json!({ "text": text });
                            if let Some(language) = &asr.language {
                                transcript["language"] = language.clone().into();
                            }
                            send(&mut write, &encode("transcript", &transcript, &[])).await?;
                            listening = None;
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        send(&mut write, &error(&e.to_string())).await?;
                        listening = None;
                    }
                }
            }
            other => tracing::debug!(event = other, "ignoring a wyoming event"),
        }
    }
    Ok(())
}

fn tts_rate<S>(server: &Server<S>) -> u32 {
    server.tts.as_ref().map_or(24000, |t| t.sample_rate)
}

/// A new transcription, once a slot is free.
async fn listen(asr: &Asr) -> anyhow::Result<Listening> {
    let permit = asr.requests.clone().acquire_owned().await.expect("the semaphore stays open");
    let transcriber = asr.transcriber.clone();
    let session =
        tokio::task::spawn_blocking(move || transcriber.session(&SessionOptions::default()))
            .await??;
    Ok(Listening {
        session: Some(session),
        _permit: permit,
        format: None,
        resampler: None,
        words: vec![],
        started: false,
    })
}

/// The audio's format, from `audio-start`: 16-bit samples at any rate and channels.
fn start_audio(state: &mut Listening, data: &Value, asr: &Asr) -> anyhow::Result<()> {
    let field = |key: &str| data.get(key).and_then(Value::as_u64);
    let (rate, width, channels) = (field("rate"), field("width"), field("channels"));
    let (Some(rate), Some(2), Some(channels @ 1..)) = (rate, width, channels) else {
        anyhow::bail!("audio-start needs a rate, 16-bit samples (width 2) and channels")
    };
    let model_rate = asr.transcriber.info().sample_rate;
    state.format = Some((rate as u32, channels as usize));
    state.resampler = match rate as usize {
        r if r == model_rate => None,
        r => Some(Resampler::new(r, model_rate, r.div_ceil(100))?),
    };
    Ok(())
}

/// Run an `audio-chunk`'s samples through the model; returns the words they bring out.
async fn hear(state: &mut Listening, payload: &[u8], asr: &Asr) -> anyhow::Result<Vec<String>> {
    if state.format.is_none() {
        // Home Assistant sends 16 kHz mono; the chunk itself may say so too.
        start_audio(state, &json!({ "rate": 16000, "width": 2, "channels": 1 }), asr)?;
    }
    let (_, channels) = state.format.unwrap_or((16000, 1));
    let (samples, _) = payload.as_chunks::<2>();
    let pcm: Vec<f32> = samples
        .chunks(channels)
        .map(|frame| {
            frame.iter().map(|&b| i16::from_le_bytes(b) as f32 / 32768.0).sum::<f32>()
                / channels as f32
        })
        .collect();
    let pcm = match &mut state.resampler {
        Some(r) => r.push(&pcm)?,
        None => pcm,
    };
    run(state, pcm, false).await
}

/// The end of the audio: what the resampler holds, then the flush that brings out the last
/// words.
async fn stop_audio(state: &mut Listening) -> anyhow::Result<Vec<String>> {
    let pcm = match &mut state.resampler {
        Some(r) => r.flush()?,
        None => vec![],
    };
    run(state, pcm, true).await
}

async fn run(state: &mut Listening, pcm: Vec<f32>, flush: bool) -> anyhow::Result<Vec<String>> {
    let mut session = state.session.take().context("the transcription failed earlier")?;
    let (session, words) = tokio::task::spawn_blocking(move || {
        let mut words = vec![];
        let mut emit = |heard: Heard| {
            if let Heard::Word { text, .. } = heard {
                words.push(text);
            }
        };
        session.push(&pcm, &mut emit)?;
        if flush {
            session.flush(&mut emit)?;
        }
        Ok::<_, xn::Error>((session, words))
    })
    .await??;
    state.session = Some(session);
    Ok(words)
}

/// Send the transcript so far, if `words` added to it.
async fn tell<W: AsyncWrite + Unpin>(
    write: &mut W,
    state: &mut Listening,
    words: Vec<String>,
) -> io::Result<()> {
    if words.is_empty() {
        return Ok(());
    }
    if !state.started {
        send(write, &encode("transcript-start", &json!({}), &[])).await?;
        state.started = true;
    }
    state.words.extend(words);
    let chunk = json!({ "text": state.words.join(" ") });
    send(write, &encode("transcript-chunk", &chunk, &[])).await
}

/// Speak `text`, sending `audio-start` before the first audio unless `started` says it was sent.
/// A streamed piece with nothing left to say once normalized, such as an emoji on its own, is
/// skipped rather than failing the whole reply.
async fn speak<W: AsyncWrite + Unpin, S: Speaker>(
    server: &Arc<Server<S>>,
    write: &mut W,
    text: String,
    voice: String,
    streamed: bool,
    started: &mut bool,
) -> io::Result<()> {
    if streamed && text.trim().is_empty() {
        return Ok(());
    }
    let Some(tts) = &server.tts else { return Ok(()) };
    let permit = tts.requests.clone().acquire_owned().await.expect("the semaphore stays open");
    let (tx, mut rx) = tokio::sync::mpsc::channel(4);
    let generator = server.clone();
    tokio::task::spawn_blocking(move || {
        // Released once the stream below has stopped.
        let _permit = permit;
        let Some(tts) = &generator.tts else { return };
        let mut opts = SpeechOptions::default().seed(next_seed(tts.seed_base));
        if let Some(normalize) = tts.normalize.get(&voice) {
            opts = opts.normalize(*normalize);
        }
        let opts = opts.voice(voice);
        let pcm = match tts.speaker.speak(&text, &opts) {
            Ok(pcm) => pcm,
            Err(e) => {
                let _ = tx.blocking_send(Err(e));
                return;
            }
        };
        for chunk in pcm {
            let failed = chunk.is_err();
            // A closed channel means the client is gone: dropping `pcm` stops the generation.
            if tx.blocking_send(chunk).is_err() || failed {
                return;
            }
        }
    });
    while let Some(chunk) = rx.recv().await {
        match chunk {
            Ok(samples) => {
                if !*started {
                    send(write, &audio_start(tts.sample_rate)).await?;
                    *started = true;
                }
                let mut pcm = Vec::with_capacity(samples.len() * 2);
                ptts::wav::write_samples(&mut pcm, &samples)?;
                send(write, &encode("audio-chunk", &audio_format(tts.sample_rate), &pcm)).await?;
            }
            Err(ptts::Error::InvalidArgument(e)) if streamed => {
                tracing::warn!(error = %e, "skipping a piece of streamed text");
            }
            Err(e) => send(write, &error(&e.to_string())).await?,
        }
    }
    Ok(())
}

/// Take the streamed text up to its last sentence end off `pending`, if that is at least
/// [`MIN_PIECE_CHARS`] in; or all of it, past [`MAX_PENDING_BYTES`]. A sentence ends at a line
/// break, or at `.`, `!`, `?` or `…` followed by a space. A final mark with nothing after it
/// waits for the next chunk: "3." may be the start of "3.5".
fn take_sentences(pending: &mut String) -> Option<String> {
    const ENDS: &[char] = &['.', '!', '?', '…', '。', '！', '？'];
    let ends = pending.char_indices().zip(pending.chars().skip(1)).filter_map(|((i, c), next)| {
        (c == '\n' || ENDS.contains(&c) && next.is_whitespace()).then_some(i + c.len_utf8())
    });
    let end = ends
        .filter(|&end| pending[..end].trim().chars().count() >= MIN_PIECE_CHARS)
        .last()
        .or((pending.len() > MAX_PENDING_BYTES).then_some(pending.len()))?;
    let piece = pending[..end].trim().to_string();
    pending.replace_range(..end, "");
    Some(piece)
}

/// Write one event. A client that has not read for [`SEND_TIMEOUT`] is given up on, which ends
/// its connection and frees its slot.
async fn send<W: AsyncWrite + Unpin>(write: &mut W, event: &[u8]) -> io::Result<()> {
    let written = tokio::time::timeout(SEND_TIMEOUT, write.write_all(event)).await;
    written.map_err(|_| io::Error::from(io::ErrorKind::TimedOut))?
}

/// One event received. Its `data` is always an object.
#[derive(Debug, PartialEq)]
struct Event {
    kind: String,
    data: Value,
    /// Audio, for an `audio-chunk`.
    payload: Vec<u8>,
}

/// Read the next event, or `None` at the end of the connection.
async fn read_event<R: AsyncBufRead + Unpin>(read: &mut R) -> io::Result<Option<Event>> {
    let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidData, message);
    let mut line = Vec::new();
    while line.iter().all(u8::is_ascii_whitespace) {
        line.clear();
        if (&mut *read).take(MAX_HEADER as u64 + 1).read_until(b'\n', &mut line).await? == 0 {
            return Ok(None);
        }
        if line.len() > MAX_HEADER {
            return Err(invalid("an event header is too long"));
        }
    }
    let header: Value = serde_json::from_slice(&line).map_err(|_| invalid("bad event header"))?;
    let kind = header["type"].as_str().ok_or_else(|| invalid("an event has no type"))?;
    // Data can be in the header itself, and after it.
    let mut data = header["data"].as_object().cloned().unwrap_or_default();
    let length = |key: &str| header[key].as_u64().unwrap_or(0) as usize;
    let (data_length, payload_length) = (length("data_length"), length("payload_length"));
    if data_length > MAX_DATA || payload_length > MAX_PAYLOAD {
        return Err(invalid("an event is too long"));
    }
    if data_length > 0 {
        let mut bytes = vec![0; data_length];
        read.read_exact(&mut bytes).await?;
        let more =
            serde_json::from_slice::<Value>(&bytes).map_err(|_| invalid("bad event data"))?;
        data.extend(more.as_object().cloned().ok_or_else(|| invalid("bad event data"))?);
    }
    let mut payload = vec![0; payload_length];
    read.read_exact(&mut payload).await?;
    Ok(Some(Event { kind: kind.to_string(), data: Value::Object(data), payload }))
}

/// An event, with its data left out when empty, as the Python library does.
fn encode(kind: &str, data: &Value, payload: &[u8]) -> Vec<u8> {
    let mut header = json!({ "type": kind, "version": VERSION });
    let data = match data.as_object() {
        Some(map) if !map.is_empty() => data.to_string().into_bytes(),
        _ => Vec::new(),
    };
    if !data.is_empty() {
        header["data_length"] = data.len().into();
    }
    if !payload.is_empty() {
        header["payload_length"] = payload.len().into();
    }
    let mut event = header.to_string().into_bytes();
    event.push(b'\n');
    event.extend(data);
    event.extend(payload);
    event
}

/// 16-bit mono, which is what Home Assistant writes into its WAV files.
fn audio_format(sample_rate: u32) -> Value {
    json!({ "rate": sample_rate, "width": 2, "channels": 1 })
}

fn audio_start(sample_rate: u32) -> Vec<u8> {
    encode("audio-start", &audio_format(sample_rate), &[])
}

fn error(text: &str) -> Vec<u8> {
    encode("error", &json!({ "text": text }), &[])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[tokio::test]
    async fn events_round_trip_and_payloads_are_skipped() {
        let mut bytes = encode("audio-chunk", &json!({ "rate": 24000 }), &[1, 2, 3]);
        bytes.extend(encode("synthesize", &json!({ "text": "Hi ✓" }), &[]));
        // Data in the header itself, merged with the data after it, and a blank line before.
        bytes.extend(
            b"\n{\"type\": \"ping\", \"data\": {\"a\": 1}, \"data_length\": 8}\n{\"b\": 2}",
        );
        let mut read = &bytes[..];
        let chunk = read_event(&mut read).await.unwrap().unwrap();
        let data = json!({ "rate": 24000 });
        assert_eq!(chunk, Event { kind: "audio-chunk".into(), data, payload: vec![1, 2, 3] });
        assert_eq!(read_event(&mut read).await.unwrap().unwrap().data["text"], "Hi ✓");
        assert_eq!(read_event(&mut read).await.unwrap().unwrap().data, json!({ "a": 1, "b": 2 }));
        assert_eq!(read_event(&mut read).await.unwrap(), None);

        assert_eq!(
            encode("audio-stop", &json!({}), &[]),
            b"{\"type\":\"audio-stop\",\"version\":\"1.7.0\"}\n"
        );
        let long = [b"{\"type\": \"", &vec![b'a'; MAX_HEADER][..], b"\"}\n"].concat();
        assert!(read_event(&mut &long[..]).await.is_err());
    }

    #[test]
    fn streamed_text_is_cut_at_sentence_ends() {
        let mut pending = String::new();
        let mut pieces = vec![];
        let chunks =
            ["Sure. Dr. Smith is ", "in at 3.", "5 today! Turning on the", " lights now.", " Done"];
        for chunk in chunks {
            pending.push_str(chunk);
            pieces.extend(take_sentences(&mut pending));
        }
        assert_eq!(pieces, ["Sure. Dr. Smith is in at 3.5 today!", "Turning on the lights now."]);
        assert_eq!(pending, " Done");

        let mut pending = "These lights are now on:\nKitchen".to_string();
        assert_eq!(take_sentences(&mut pending).unwrap(), "These lights are now on:");
        assert_eq!(pending, "Kitchen");
        let mut pending = "word ".repeat(MAX_PENDING_BYTES / 5 + 1);
        assert!(take_sentences(&mut pending).is_some() && pending.is_empty());
    }

    /// What a fake speaker was asked: the text, the voice and the language it is normalized as,
    /// `None` for the server's.
    type Spoken = (String, Option<String>, Option<&'static str>);

    /// Speaks every text as one chunk per word, refuses text without letters as normalization
    /// would, and records what it was asked.
    #[derive(Default)]
    struct Words(Mutex<Vec<Spoken>>);

    impl Speaker for Arc<Words> {
        fn speak(&self, text: &str, opts: &SpeechOptions) -> ptts::Result<Pcm> {
            if !text.chars().any(char::is_alphabetic) {
                return Err(ptts::Error::InvalidArgument("nothing to synthesize".into()));
            }
            let language = opts.normalize.map(Normalize::as_str);
            self.0.lock().unwrap().push((text.to_string(), opts.voice.clone(), language));
            Ok(Box::new((0..text.split_whitespace().count()).map(|_| Ok(vec![0.5; 4]))))
        }
    }

    /// Send `events` over a fresh connection. Returns the types of the events that came back,
    /// and what was spoken in which voice.
    async fn exchange(events: &[Vec<u8>]) -> (Vec<String>, Vec<Spoken>) {
        let words = Arc::new(Words::default());
        let tts = Tts {
            speaker: words.clone(),
            voices: vec!["alba".into(), "marius".into()],
            default_voice: "marius".into(),
            // A catalog voice in another language than the server's.
            normalize: [("alba".into(), Normalize::for_lang(ptts::preprocess::Lang::Fr))].into(),
            requests: Arc::new(Semaphore::new(1)),
            seed_base: 0,
            sample_rate: 24000,
        };
        let info = encode("info", &json!({ "tts": [] }), &[]);
        let server = Arc::new(Server { tts: Some(tts), asr: None, info });
        let (client, served) = tokio::io::duplex(1 << 16);
        let (read, write) = tokio::io::split(served);
        let task = tokio::spawn(connection(tokio::io::BufReader::new(read), write, server));
        let (from_server, mut to_server) = tokio::io::split(client);
        to_server.write_all(&events.concat()).await.unwrap();
        to_server.shutdown().await.unwrap();
        let mut received = vec![];
        let mut from_server = tokio::io::BufReader::new(from_server);
        while let Some(event) = read_event(&mut from_server).await.unwrap() {
            received.push(event.kind);
        }
        task.await.unwrap().unwrap();
        let spoken = words.0.lock().unwrap().clone();
        (received, spoken)
    }

    fn event(kind: &str, data: Value) -> Vec<u8> {
        encode(kind, &data, &[])
    }

    #[tokio::test]
    async fn a_synthesize_is_answered_with_audio() {
        let (received, spoken) = exchange(&[
            event("describe", json!({})),
            event(
                "synthesize",
                json!({ "text": "Hello there everyone.", "voice": { "name": "Alba" } }),
            ),
            event("synthesize", json!({ "text": "Hi.", "voice": { "name": "nobody" } })),
            event("synthesize", json!({ "text": " " })),
            // `default` is the default voice, though no voice has that name.
            event("synthesize", json!({ "text": "Good morning.", "voice": { "name": "default" } })),
            // As is no voice at all, which is what Home Assistant's `tts.speak` sends.
            event("synthesize", json!({ "text": "Lights on." })),
        ])
        .await;
        let expected = [
            "info",
            "audio-start",
            "audio-chunk",
            "audio-chunk",
            "audio-chunk",
            "audio-stop",
            "error",
            "audio-start",
            "audio-stop",
            "error",
            "audio-start",
            "audio-stop",
            "audio-start",
            "audio-chunk",
            "audio-chunk",
            "audio-stop",
            "audio-start",
            "audio-chunk",
            "audio-chunk",
            "audio-stop",
        ];
        assert_eq!(received, expected);
        let expected = [
            ("Hello there everyone.".to_string(), Some("alba".to_string()), Some("fr")),
            ("Good morning.".to_string(), Some("marius".to_string()), None),
            ("Lights on.".to_string(), Some("marius".to_string()), None),
        ];
        assert_eq!(spoken, expected);
    }

    /// Send `events` to a server of speech-to-text alone, on the fake model of
    /// `crate::transcription::tests`. Returns the events that came back.
    async fn transcribe(events: &[Vec<u8>]) -> Vec<Event> {
        let server =
            Arc::new(Server::new(None, Some(&crate::transcription::tests::app())).unwrap());
        let (client, served) = tokio::io::duplex(1 << 20);
        let (read, write) = tokio::io::split(served);
        let task = tokio::spawn(connection(tokio::io::BufReader::new(read), write, server));
        let (from_server, mut to_server) = tokio::io::split(client);
        to_server.write_all(&events.concat()).await.unwrap();
        to_server.shutdown().await.unwrap();
        let mut received = vec![];
        let mut from_server = tokio::io::BufReader::new(from_server);
        while let Some(event) = read_event(&mut from_server).await.unwrap() {
            received.push(event);
        }
        task.await.unwrap().unwrap();
        received
    }

    #[tokio::test]
    async fn restarting_transcription_releases_the_previous_slot() {
        // The server has one slot. A new request can replace an unfinished one.
        let events = [
            event("transcribe", json!({})),
            event("transcribe", json!({})),
            event("audio-stop", json!({})),
        ];
        let received = tokio::time::timeout(Duration::from_secs(5), transcribe(&events))
            .await
            .expect("the replacement waited for its own slot");
        assert_eq!(received.last().unwrap().kind, "transcript");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn audio_is_transcribed_as_it_arrives() {
        // 16 kHz audio in chunks of 100 ms, as Home Assistant sends it: 16 steps of 80 ms.
        let chunk = |samples: usize| encode("audio-chunk", &json!({}), &vec![0u8; 2 * samples]);
        let mut events = vec![
            event("describe", json!({})),
            event("transcribe", json!({ "language": "en" })),
            event("audio-start", json!({ "rate": 16000, "width": 2, "channels": 1 })),
        ];
        events.extend((0..12).map(|_| chunk(1600)));
        events.push(chunk(16 * 1280 - 12 * 1600));
        events.push(event("audio-stop", json!({})));
        let received = transcribe(&events).await;
        let info = &received[0];
        assert_eq!(info.kind, "info");
        assert_eq!(info.data["asr"][0]["models"][0]["languages"], json!(["en"]));
        assert_eq!(info.data["asr"][0]["supports_transcript_streaming"], true);
        assert_eq!(info.data["tts"], json!([]));
        let kinds: Vec<_> = received[1..].iter().map(|e| e.kind.as_str()).collect();
        assert_eq!(kinds.first(), Some(&"transcript-start"));
        assert_eq!(&kinds[kinds.len() - 2..], ["transcript-stop", "transcript"]);
        let chunks: Vec<_> = received.iter().filter(|e| e.kind == "transcript-chunk").collect();
        assert_eq!(chunks.last().unwrap().data["text"], "w5 w6. w7");
        let transcript = received.last().unwrap();
        assert_eq!(transcript.data, json!({ "text": "w5 w6. w7", "language": "en" }));

        // Text-to-speech on a server without it is an error, and the connection carries on.
        let received = transcribe(&[
            event("synthesize", json!({ "text": "Hi." })),
            event("describe", json!({})),
        ])
        .await;
        let kinds: Vec<_> = received.iter().map(|e| e.kind.as_str()).collect();
        assert_eq!(kinds, ["error", "info"]);
    }

    #[test]
    fn each_voice_is_listed_and_normalized_in_its_catalog_language() {
        use ptts::preprocess::Lang;
        let voices = ["Zoey", "Noémie", "Mine", "default"].map(String::from);
        let catalog =
            [("Zoey", "en"), ("Noémie", "fr"), ("Mine", "tlh")].map(|(v, l)| (v.into(), l.into()));
        let english = Normalize::for_lang(Lang::En);
        let languages =
            languages_of(&voices, &HashMap::from(catalog), english, Rules::NONE).unwrap();
        let french = Normalize::for_lang(Lang::Fr).with_rules(Rules::NONE);
        assert_eq!(languages["Zoey"], ("en".into(), english.with_rules(Rules::NONE)));
        assert_eq!(languages["Noémie"], ("fr".into(), french));
        // A language the normalizer does not know is listed, and the text left as written.
        assert_eq!(languages["Mine"], ("tlh".into(), Normalize::OFF));
        // A voice the catalog does not have takes the server's language.
        assert_eq!(languages["default"], ("en".into(), english));
        assert!(languages_of(&voices, &HashMap::new(), Normalize::OFF, Rules::NONE).is_err());
    }

    #[tokio::test]
    async fn streamed_text_is_spoken_a_sentence_at_a_time() {
        // What Home Assistant sends: the chunks, then the whole text again, then the stop.
        let whole = "The living room lights are on. And now that is all done. 😀";
        let (received, spoken) = exchange(&[
            event("synthesize-start", json!({})),
            event("synthesize-chunk", json!({ "text": "The living room lights " })),
            event("synthesize-chunk", json!({ "text": "are on. And" })),
            event("synthesize-chunk", json!({ "text": " now that is all done. 😀" })),
            event("synthesize", json!({ "text": whole })),
            event("synthesize-stop", json!({})),
        ])
        .await;
        // The emoji left at the end has nothing to say, and is skipped without an error.
        let texts: Vec<_> = spoken.iter().map(|(text, ..)| text.as_str()).collect();
        assert_eq!(texts, ["The living room lights are on.", "And now that is all done."]);
        let mut expected = vec!["audio-start"];
        expected.extend(["audio-chunk"; 12]);
        expected.extend(["audio-stop", "synthesize-stopped"]);
        assert_eq!(received, expected);

        // An unknown voice is one error, and the rest of the stream is ignored.
        let (received, spoken) = exchange(&[
            event("synthesize-start", json!({ "voice": { "name": "nobody" } })),
            event("synthesize-chunk", json!({ "text": "Turning the kitchen lights on. " })),
            event("synthesize", json!({ "text": "Turning the kitchen lights on. " })),
            event("synthesize-stop", json!({})),
        ])
        .await;
        assert_eq!((received, spoken), (vec!["error".into(), "synthesize-stopped".into()], vec![]));
    }
}
