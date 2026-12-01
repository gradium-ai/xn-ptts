//! Loading the speech-recognition model `/speech/asr` serves: a Graphon or Graphlet export.
//!
//! The handler sees the model only through [`Recognizer`] and [`RecognizerStream`], so its tests
//! can drive it with a fake. Clients send 24 kHz audio; a model on another rate gets it
//! resampled here, aligned so that its steps cover the same audio as the client's frames.

use anyhow::{Context as _, Result};
use graphon::graphlet::Graphlet;
use graphon::tokenizer::Pieces;
use graphon::{Arch, Graphon, SpeechStream};
use ptts::Tokenizer as _;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use xn::BackendQ;

/// The rate of the audio clients send.
pub const SAMPLE_RATE: usize = 24000;
/// Client samples per step: 80 ms.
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
    /// Run `session` on a new stream. The stream borrows the model, so it lives in this call.
    fn with_stream(
        &self,
        session: &mut dyn FnMut(&mut dyn RecognizerStream) -> Result<()>,
    ) -> Result<()>;
    /// Text for the tokens of one word.
    fn decode(&self, tokens: &[u32]) -> Result<String>;
}

/// One stream: [`FRAME_SIZE`] client samples in, the steps that ran out. A model whose steps
/// need audio past their own frame returns them on a later push.
pub trait RecognizerStream {
    fn push(&mut self, frame: &[f32]) -> Result<Vec<StepOut>>;
}

/// What `/speech/asr` serves, or `None` when the server was started without `--asr-model`.
#[derive(Clone)]
pub struct AsrApp(pub Option<Arc<AsrInner>>);

pub struct AsrInner {
    pub recognizer: Arc<dyn Recognizer>,
    pub requests: Arc<tokio::sync::Semaphore>,
    /// The export's folder name.
    pub model_name: String,
}

impl AsrApp {
    pub fn new(
        recognizer: Arc<dyn Recognizer>,
        model_name: String,
        max_concurrent_requests: std::num::NonZeroUsize,
    ) -> Self {
        Self(Some(Arc::new(AsrInner {
            recognizer,
            requests: Arc::new(tokio::sync::Semaphore::new(max_concurrent_requests.get())),
            model_name,
        })))
    }
}

/// Load the Graphon or Graphlet export in `dir`, its linears quantized as `quant` (`f32` or
/// `q8_0`), on the CPU.
pub fn load(dir: &Path, quant: &str) -> Result<Arc<dyn Recognizer>> {
    match quant {
        "f32" => load_q::<xn::Unquantized<f32, xn::CpuDevice>>(dir),
        "q8_0" | "q8" => load_q::<xn::quantized::Q80F32>(dir),
        _ => anyhow::bail!("unsupported --asr-quant {quant}; use f32 or q8_0"),
    }
}

fn load_q<Q: BackendQ<B = xn::CpuDevice> + 'static>(dir: &Path) -> Result<Arc<dyn Recognizer>>
where
    Graphon<Q>: Send + Sync,
    Graphlet<Q>: Send + Sync,
{
    let pieces = Pieces::load(&dir.join("tokenizer.json"))?;
    let arch = Arch::of(dir).with_context(|| format!("loading {}", dir.display()))?;
    let recognizer: Arc<dyn Recognizer> = match arch {
        Arch::Graphon => {
            let model = Graphon::<Q>::load(dir, xn::CPU)?;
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
            Arc::new(GraphonRecognizer { model, pieces, info, sample_rate })
        }
        Arch::Graphlet => {
            let model = Graphlet::<Q>::load(dir, xn::CPU)?;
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
            Arc::new(GraphletRecognizer { model, pieces, info, sample_rate })
        }
    };
    Ok(recognizer)
}

fn check_rate(frame_rate: f64) -> Result<()> {
    let client = SAMPLE_RATE as f64 / FRAME_SIZE as f64;
    anyhow::ensure!(
        (frame_rate - client).abs() < 1e-9,
        "the model steps {frame_rate} times a second; the server serves {client}"
    );
    Ok(())
}

struct GraphonRecognizer<Q: BackendQ> {
    model: Graphon<Q>,
    pieces: Pieces,
    info: ModelInfo,
    sample_rate: usize,
}

impl<Q: BackendQ> Recognizer for GraphonRecognizer<Q>
where
    Graphon<Q>: Send + Sync,
{
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn with_stream(
        &self,
        session: &mut dyn FnMut(&mut dyn RecognizerStream) -> Result<()>,
    ) -> Result<()> {
        let stream = self.model.stream()?;
        session(&mut Resampled::new(stream, self.sample_rate)?)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String> {
        Ok(self.pieces.decode(tokens)?)
    }
}

struct GraphletRecognizer<Q: BackendQ> {
    model: Graphlet<Q>,
    pieces: Pieces,
    info: ModelInfo,
    sample_rate: usize,
}

impl<Q: BackendQ> Recognizer for GraphletRecognizer<Q>
where
    Graphlet<Q>: Send + Sync,
{
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn with_stream(
        &self,
        session: &mut dyn FnMut(&mut dyn RecognizerStream) -> Result<()>,
    ) -> Result<()> {
        let stream = self.model.stream()?;
        session(&mut Resampled::new(stream, self.sample_rate)?)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String> {
        Ok(self.pieces.decode(tokens)?)
    }
}

/// A model stream fed client audio, resampled to the model's rate when it differs.
struct Resampled<S> {
    stream: S,
    resampler: Option<Resampler>,
}

struct Resampler {
    fft: rubato::FftFixedInOut<f32>,
    /// Client samples waiting for a whole resampler chunk.
    input: Vec<f32>,
    /// Leading output samples still to drop: the resampler's delay, so that the model's audio
    /// lines up with the client's.
    skip: usize,
}

impl<S: SpeechStream> Resampled<S> {
    fn new(stream: S, sample_rate: usize) -> Result<Self> {
        let resampler = if sample_rate == SAMPLE_RATE {
            None
        } else {
            use rubato::Resampler as _;
            let fft = rubato::FftFixedInOut::<f32>::new(SAMPLE_RATE, sample_rate, FRAME_SIZE, 1)?;
            let skip = fft.output_delay();
            Some(Resampler { fft, input: Vec::new(), skip })
        };
        Ok(Self { stream, resampler })
    }
}

impl<S: SpeechStream> RecognizerStream for Resampled<S> {
    fn push(&mut self, frame: &[f32]) -> Result<Vec<StepOut>> {
        let pcm = match &mut self.resampler {
            None => frame.to_vec(),
            Some(r) => {
                use rubato::Resampler as _;
                r.input.extend_from_slice(frame);
                let mut out = Vec::new();
                while r.input.len() >= r.fft.input_frames_next() {
                    let chunk: Vec<f32> = r.input.drain(..r.fft.input_frames_next()).collect();
                    let resampled = r.fft.process(&[&chunk], None)?;
                    out.extend_from_slice(&resampled[0]);
                }
                let skip = r.skip.min(out.len());
                r.skip -= skip;
                out.split_off(skip)
            }
        };
        let tokens = self.stream.push(&pcm)?;
        // The heads' output is the last step's, so it belongs to the last token.
        let last = tokens.len().saturating_sub(1);
        let steps = tokens.into_iter().enumerate().map(|(i, token)| StepOut {
            token,
            inactivity: if i == last { self.stream.inactivity().to_vec() } else { vec![] },
        });
        Ok(steps.collect())
    }
}
