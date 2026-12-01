//! Locating the speech-to-text export, a Graphon or Graphlet, on disk or on the Hub, and loading
//! it for the request handlers, as `crate::tts_model` does for text-to-speech.
//!
//! The handler sees the model only through [`Recognizer`] and [`RecognizerStream`], so its tests
//! can drive it with a fake. Sessions run on 24 kHz audio; a model on another rate gets it
//! resampled here, aligned so that its steps cover the same audio as the session's frames.

use crate::decoder::{Resample, SAMPLE_RATE};
use anyhow::{Context as _, Result};
use graphon::checkpoint::{Checkpoint, Weights};
use graphon::graphlet::Graphlet;
use graphon::tokenizer::Pieces;
use graphon::{Arch, Graphon, SpeechStream};
use ptts::Tokenizer as _;
use std::collections::HashMap;
use std::sync::Arc;
use xn::BackendQ;

/// Session samples per step: 80 ms.
pub const FRAME_SIZE: usize = 1920;

/// What the handler needs to know about the model.
#[derive(Clone, Debug)]
pub struct ModelInfo {
    /// Steps the text runs behind the audio.
    pub delay_steps: u64,
    /// Steps of silence past the delay that bring out the last words, unless a session asks for
    /// another number.
    pub additional_flush_steps: u64,
    /// The windows of the voice activity heads, in seconds; empty without them.
    pub vad_windows: Vec<f32>,
    pub padding_id: u32,
    pub end_of_padding_id: u32,
    /// The conditions the export was made with, `lang` among them.
    pub conditions: HashMap<String, String>,
}

/// What one model step gives.
#[derive(Clone, Debug, PartialEq)]
pub struct StepOut {
    pub token: u32,
    /// The probability that no speech follows within each of [`ModelInfo::vad_windows`].
    pub inactivity: Vec<f32>,
}

/// A loaded model, shared by every connection.
pub trait Recognizer: Send + Sync {
    fn info(&self) -> &ModelInfo;
    /// A new stream on the model.
    fn stream(&self) -> Result<Box<dyn RecognizerStream>>;
    /// Text for the tokens of one word.
    fn decode(&self, tokens: &[u32]) -> Result<String>;
}

/// One stream: [`FRAME_SIZE`] session samples in, the steps that ran out. A model whose steps
/// need audio past their own frame returns them on a later push.
pub trait RecognizerStream: Send {
    fn push(&mut self, frame: &[f32]) -> Result<Vec<StepOut>>;
}

/// What `/speech/asr` serves.
#[derive(Clone)]
pub struct AsrApp(Arc<Inner>);

pub struct Inner {
    pub recognizer: Arc<dyn Recognizer>,
    pub requests: Arc<tokio::sync::Semaphore>,
    /// The export that loaded: its repo id, or for a local export the name of its folder.
    pub model_name: String,
}

impl std::ops::Deref for AsrApp {
    type Target = Inner;

    fn deref(&self) -> &Inner {
        &self.0
    }
}

impl AsrApp {
    pub fn new(
        recognizer: Arc<dyn Recognizer>,
        model_name: String,
        max_concurrent_requests: std::num::NonZeroUsize,
    ) -> Self {
        let requests = Arc::new(tokio::sync::Semaphore::new(max_concurrent_requests.get()));
        Self(Arc::new(Inner { recognizer, requests, model_name }))
    }
}

/// Load the export `model` names, `hf://owner/name[@revision]` or a local folder, with its
/// linears in `quant` (`f32` or `q8_0`), on the CPU.
pub async fn load(
    model: &str,
    quant: &str,
    max_concurrent_requests: std::num::NonZeroUsize,
) -> Result<AsrApp> {
    let weights = match quant {
        "f32" => Weights::Float,
        "q8_0" | "q8" => Weights::Q8,
        _ => anyhow::bail!("unsupported --asr-quant {quant}; use f32 or q8_0"),
    };
    let source = model.to_string();
    // The blocking Hub client runs its own runtime, which cannot be started inside this one.
    let checkpoint =
        tokio::task::spawn_blocking(move || Checkpoint::locate(&source, weights)).await??;
    let model_name = match ptts::hub::HubSource::parse(model)? {
        Some(hub) => hub.repo,
        None => {
            let dir = std::fs::canonicalize(model)?;
            dir.file_name().unwrap_or_default().to_string_lossy().into_owned()
        }
    };
    let recognizer = match weights {
        Weights::Float => load_q::<xn::Unquantized<f32, xn::CpuDevice>>(&checkpoint),
        Weights::Q8 => load_q::<xn::quantized::Q80F32>(&checkpoint),
    }
    .with_context(|| format!("loading {model}"))?;
    let info = recognizer.info();
    tracing::info!(
        model = model_name,
        arch = ?checkpoint.arch,
        weights = quant,
        delay_steps = info.delay_steps,
        vad_windows = ?info.vad_windows,
        "speech-to-text model loaded"
    );
    Ok(AsrApp::new(recognizer, model_name, max_concurrent_requests))
}

fn load_q<Q: BackendQ<B = xn::CpuDevice> + 'static>(
    checkpoint: &Checkpoint,
) -> Result<Arc<dyn Recognizer>>
where
    Graphon<Q>: Send + Sync,
    Graphlet<Q>: Send + Sync,
    graphon::Stream<Q, Q>: Send,
    graphon::graphlet::Stream<Q, Q>: Send,
{
    let pieces = Pieces::load(&checkpoint.tokenizer)?;
    let recognizer: Arc<dyn Recognizer> = match checkpoint.arch {
        Arch::Graphon => {
            let model = Arc::new(Graphon::<Q>::load(checkpoint, xn::CPU)?);
            let c = &model.config;
            let info = ModelInfo {
                delay_steps: c.delay_steps as u64,
                additional_flush_steps: (c.flush_steps() - c.delay_steps) as u64,
                vad_windows: model.vad.as_ref().map(|v| v.windows().to_vec()).unwrap_or_default(),
                padding_id: c.text.padding_id,
                end_of_padding_id: c.text.end_of_padding_id,
                conditions: c.conditions.clone(),
            };
            check_rate(c.frame_rate)?;
            let sample_rate = c.sample_rate;
            let stream = move || model.stream();
            Arc::new(Model { stream, pieces, info, sample_rate })
        }
        Arch::Graphlet => {
            let model = Arc::new(Graphlet::<Q>::load(checkpoint, xn::CPU)?);
            let c = &model.config;
            let info = ModelInfo {
                delay_steps: c.delay_steps as u64,
                additional_flush_steps: (c.flush_steps() - c.delay_steps) as u64,
                vad_windows: vec![],
                padding_id: c.text.padding_id,
                end_of_padding_id: c.text.end_of_padding_id,
                conditions: c.conditions.clone(),
            };
            check_rate(c.frame_rate)?;
            let sample_rate = c.sample_rate();
            let stream = move || model.stream();
            Arc::new(Model { stream, pieces, info, sample_rate })
        }
    };
    Ok(recognizer)
}

fn check_rate(frame_rate: f64) -> Result<()> {
    let session = SAMPLE_RATE as f64 / FRAME_SIZE as f64;
    anyhow::ensure!(
        (frame_rate - session).abs() < 1e-9,
        "the model steps {frame_rate} times a second; the server serves {session}"
    );
    Ok(())
}

/// Either model, by the streams it makes.
struct Model<F> {
    stream: F,
    pieces: Pieces,
    info: ModelInfo,
    sample_rate: usize,
}

impl<F, S> Recognizer for Model<F>
where
    F: Fn() -> xn::Result<S> + Send + Sync,
    S: SpeechStream + Send + 'static,
{
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn stream(&self) -> Result<Box<dyn RecognizerStream>> {
        let resample = match self.sample_rate {
            SAMPLE_RATE => None,
            rate => Some(Resample::new(SAMPLE_RATE, rate, FRAME_SIZE)?),
        };
        Ok(Box::new(Resampled { stream: (self.stream)()?, resample }))
    }

    fn decode(&self, tokens: &[u32]) -> Result<String> {
        Ok(self.pieces.decode(tokens)?)
    }
}

/// A model stream fed session audio, resampled to the model's rate when it differs.
struct Resampled<S> {
    stream: S,
    resample: Option<Resample>,
}

impl<S: SpeechStream + Send> RecognizerStream for Resampled<S> {
    fn push(&mut self, frame: &[f32]) -> Result<Vec<StepOut>> {
        let tokens = match &mut self.resample {
            None => self.stream.push(frame)?,
            Some(resample) => self.stream.push(&resample.push(frame)?)?,
        };
        // The heads' output is the last step's, so it belongs to the last token.
        let last = tokens.len().saturating_sub(1);
        let steps = tokens.into_iter().enumerate().map(|(i, token)| StepOut {
            token,
            inactivity: if i == last { self.stream.inactivity().to_vec() } else { vec![] },
        });
        Ok(steps.collect())
    }
}
