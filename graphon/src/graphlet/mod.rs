//! Graphlet: a small Graphon. A Conformer encoder on log-mel features and a moshi-style text
//! decoder (the LM), each a few unique blocks run many times with static hyper-connections
//! between the runs.
//!
//! 16 kHz audio becomes 100 Hz log-mel frames, two strided 3x3 convolutions bring them to 25 Hz
//! ([`frontend`]), and the Conformer runs its schedule of blocks over each frame ([`encoder`]).
//! Its output frames, projected, are stacked in pairs into one 12.5 Hz latent frame per 80 ms
//! step, which the LM ([`lm`]) adds to its input, as Graphon's trunk does with Gemimi's. The
//! text comes out as with Graphon: one token per step, `delay_steps` behind the audio.
//!
//! Looping: run `r` uses the weights of block `schedule[r]` but keeps its own caches. Static
//! hyper-connections: `streams` copies of the hidden state; run `r` reads the mix `am[r]` of
//! them, and they become `ar[r] @ streams + b[r] * output`; `am[runs]` reads the result.
//!
//! The streaming front end is exact: a mel frame, and each strided convolution's output frame,
//! is computed once its last input has arrived, which puts one sample of lookahead (rounded up
//! to whatever was pushed) on every latent frame.

mod encoder;
mod frontend;
mod lm;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

use encoder::{Encoder, EncoderState};
use lm::{Lm, LmState};
use xn::nn::{RmsNorm, var_builder::Path};
use xn::{Backend, BackendQ, Result, Tensor, WithDTypeF};

/// The `config.json` of a Graphlet export.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Config {
    pub frame_rate: f64,
    /// How many steps the text runs behind the audio.
    pub delay_steps: usize,
    pub text: crate::config::TextConfig,
    pub lm: LmConfig,
    pub encoder: EncoderConfig,
    pub frontend: FrontendConfig,
    /// The values `condition_sum` was computed for, as a record.
    #[serde(default)]
    pub conditions: HashMap<String, String>,
}

impl Config {
    pub fn load(path: &std::path::Path) -> Result<Self> {
        let json = std::fs::read_to_string(path)
            .map_err(|e| xn::Error::msg(format!("reading {}: {e}", path.display())))?;
        serde_json::from_str(&json)
            .map_err(|e| xn::Error::msg(format!("parsing {}: {e}", path.display())))
    }

    /// The rate of the audio a stream takes.
    pub fn sample_rate(&self) -> usize {
        self.frontend.sampling_rate
    }

    /// Audio samples per step.
    pub fn frame_size(&self) -> usize {
        (self.sample_rate() as f64 / self.frame_rate).round() as usize
    }

    /// Values the code cannot run with, which would otherwise panic or hang later.
    fn validate(&self) -> Result<()> {
        let (e, f, lm) = (&self.encoder, &self.frontend, &self.lm);
        let bad = if e.context_left < 2 {
            "encoder.context_left is below 2"
        } else if e.subsampling_channels.len() != 2 {
            "encoder.subsampling_channels needs two entries"
        } else if e.stack == 0 || e.schedule.is_empty() || lm.schedule.is_empty() {
            "encoder.stack and both schedules must not be empty"
        } else if e.hyper_streams == 0 || lm.hyper_streams == 0 {
            "hyper_streams must be at least 1"
        } else if e.num_heads == 0 || e.hidden % e.num_heads != 0 || lm.head_dim % 2 != 0 {
            "encoder.hidden must split into its heads and lm.head_dim must be even"
        } else if f.frame_length > f.fft_length || f.feature_size % 4 != 0 {
            "frontend.frame_length is over fft_length or feature_size is not a multiple of 4"
        } else {
            return Ok(());
        };
        xn::bail!("graphlet config: {bad}")
    }

    /// Steps of silence a stream needs at its end for its last words to come out, as for
    /// Graphon ([`crate::config::Config::flush_steps`]).
    pub fn flush_steps(&self) -> usize {
        self.delay_steps + self.frame_rate.ceil() as usize
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LmConfig {
    pub dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub ffn_hidden: usize,
    /// Attention window, in steps.
    pub context: usize,
    pub max_period: f32,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
    /// The block each run uses.
    pub schedule: Vec<usize>,
    pub hyper_streams: usize,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct EncoderConfig {
    pub hidden: usize,
    pub num_heads: usize,
    pub ffw_hidden: usize,
    pub conv_kernel: usize,
    pub residual_weight: f32,
    /// Keys a frame attends to: itself and `context_left - 2` frames before it.
    pub context_left: usize,
    pub logit_cap: f32,
    pub eps: f32,
    pub output_dims: usize,
    pub subsampling_channels: Vec<usize>,
    /// The block each run uses.
    pub schedule: Vec<usize>,
    pub hyper_streams: usize,
    /// Encoder frames per latent frame.
    pub stack: usize,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FrontendConfig {
    pub sampling_rate: usize,
    pub frame_length: usize,
    pub hop_length: usize,
    pub fft_length: usize,
    pub feature_size: usize,
    pub mel_floor: f32,
}

/// The blocks a schedule runs: `0` up to its largest index.
fn blocks(schedule: &[usize]) -> std::ops::Range<usize> {
    0..schedule.iter().max().map_or(0, |m| m + 1)
}

/// Static hyper-connection scalars for `runs` runs over `n` streams.
struct Hyper<T: WithDTypeF, B: Backend> {
    /// Per run and one more for the output: `[1, n]`.
    am: Vec<Tensor<T, B>>,
    /// Per run: `[n, n]`.
    ar: Vec<Tensor<T, B>>,
    /// Per run: `[n, 1]`.
    b: Vec<Tensor<T, B>>,
    n: usize,
}

impl<T: WithDTypeF, B: Backend> Hyper<T, B> {
    fn load(vb: &Path<B>, names: [&str; 3], runs: usize, n: usize) -> Result<Self> {
        let am = vb.tensor::<T>(names[0], (runs + 1, n))?;
        let ar = vb.tensor::<T>(names[1], (runs, n, n))?;
        let b = vb.tensor::<T>(names[2], (runs, n))?;
        let am = (0..=runs).map(|r| am.narrow(0, r..r + 1)?.contiguous()).collect::<Result<_>>()?;
        let ar = (0..runs)
            .map(|r| ar.narrow(0, r..r + 1)?.contiguous()?.reshape((n, n)))
            .collect::<Result<_>>()?;
        let b = (0..runs)
            .map(|r| b.narrow(0, r..r + 1)?.contiguous()?.reshape((n, 1)))
            .collect::<Result<_>>()?;
        Ok(Self { am, ar, b, n })
    }

    /// `[t, d]` to the `[n, t * d]` streams.
    fn start(&self, x: &Tensor<T, B>) -> Result<Tensor<T, B>> {
        let row = x.reshape((1, x.elem_count()))?;
        Tensor::cat(&vec![&row; self.n], 0)
    }

    /// Run `r`'s input, or the output for `r == runs`, as `[1, t * d]`.
    fn read(&self, r: usize, streams: &Tensor<T, B>) -> Result<Tensor<T, B>> {
        self.am[r].matmul(streams)
    }

    fn write(&self, r: usize, streams: &Tensor<T, B>, y: &Tensor<T, B>) -> Result<Tensor<T, B>> {
        let y = y.reshape((1, y.elem_count()))?;
        self.ar[r].matmul(streams)?.add(&self.b[r].matmul(&y)?)
    }
}

/// An RMS norm whose weight may be stored with extra unit dimensions.
fn rms_norm<T: WithDTypeF, B: Backend>(
    vb: &Path<B>,
    dim: usize,
    eps: f32,
) -> Result<RmsNorm<T, B>> {
    let alpha = vb.tensor::<T>("alpha", vb.shape("alpha").cloned().unwrap_or((dim,).into()))?;
    Ok(RmsNorm::new(alpha.reshape((dim,))?, eps))
}

fn host<T: WithDTypeF, B: Backend>(x: &Tensor<T, B>) -> Result<Vec<f32>> {
    x.to::<f32>()?.to_vec()
}

fn device<T: WithDTypeF, B: Backend>(
    data: Vec<f32>,
    shape: impl Into<xn::Shape>,
    dev: &B,
) -> Result<Tensor<T, B>> {
    Tensor::from_vec(data.into_iter().map(T::from_f32).collect(), shape.into(), dev)
}

/// The LM with weights `Q`, the encoder with weights `C`. Both compute in the same dtype.
pub struct Graphlet<Q: BackendQ, C: BackendQ<T = Q::T, B = Q::B> = Q> {
    pub config: Config,
    encoder: Encoder<C>,
    lm: Lm<Q>,
    device: Q::B,
}

impl<Q: BackendQ, C: BackendQ<T = Q::T, B = Q::B>> Graphlet<Q, C> {
    /// Load from an export directory: `config.json` and `model.safetensors`.
    pub fn load(dir: &std::path::Path, device: Q::B) -> Result<Self> {
        let config = Config::load(&dir.join("config.json"))?;
        Self::load_files(config, &dir.join("model.safetensors"), device)
    }

    pub fn load_files(config: Config, model: &std::path::Path, device: Q::B) -> Result<Self> {
        config.validate()?;
        let vb = xn::nn::VB::load(&[model], device.clone())?.root();
        let e = &config.encoder;
        let encoder = Encoder::load(&vb, e, &config.frontend)?;
        let lm = Lm::load(&vb, &config.lm, config.text.card, e.output_dims * e.stack)?;
        Ok(Self { config, encoder, lm, device })
    }

    pub fn device(&self) -> &Q::B {
        &self.device
    }

    pub fn stream(&self) -> Result<Stream<'_, Q, C>> {
        Ok(Stream {
            model: self,
            encoder: self.encoder.init_state(),
            lm: self.lm.init_state(self.config.text.card, &self.device)?,
            stacking: Vec::new(),
            latents: VecDeque::new(),
            pushed: 0,
        })
    }
}

/// Time spent in each stage, added up over calls, for benchmarks.
#[derive(Debug, Clone, Copy, Default)]
pub struct Timing {
    /// Log-mel features, the strided convolutions and the projection.
    pub frontend: Duration,
    /// The Conformer.
    pub encoder: Duration,
    /// The LM's runs.
    pub lm: Duration,
    /// The text head.
    pub head: Duration,
}

/// One stream of audio. [`Stream::push`] takes samples as they arrive and runs a step for every
/// latent frame they complete; [`Stream::encode`] and [`Stream::step`] are its two halves.
pub struct Stream<'a, Q: BackendQ, C: BackendQ<T = Q::T, B = Q::B>> {
    model: &'a Graphlet<Q, C>,
    encoder: EncoderState,
    lm: LmState<Q::T, Q::B>,
    /// Encoder output frames not yet stacked into a latent frame, `[output_dims]` each.
    stacking: Vec<Vec<f32>>,
    /// Latent frames waiting for their step.
    latents: VecDeque<Tensor<Q::T, Q::B>>,
    /// Samples pushed so far.
    pushed: usize,
}

impl<Q: BackendQ, C: BackendQ<T = Q::T, B = Q::B>> Stream<'_, Q, C> {
    /// Feed samples at [`Config::sample_rate`]; returns the text tokens of the steps that ran,
    /// padding included.
    pub fn push(&mut self, pcm: &[f32]) -> Result<Vec<u32>> {
        let mut timing = Timing::default();
        self.encode(pcm, &mut timing)?;
        let mut tokens = Vec::with_capacity(self.latents.len());
        while let Some(token) = self.step(&mut timing)? {
            tokens.push(token);
        }
        Ok(tokens)
    }

    /// Run the encoder over new samples and queue the latent frames they complete.
    pub fn encode(&mut self, pcm: &[f32], timing: &mut Timing) -> Result<()> {
        self.pushed += pcm.len();
        let encoder = &self.model.encoder;
        let start = Instant::now();
        let x = encoder.frontend.push(&mut self.encoder.frontend, pcm)?;
        timing.frontend += start.elapsed();
        let Some(x) = x else { return Ok(()) };
        let start = Instant::now();
        let y = host(&encoder.layers(&x, &mut self.encoder)?)?;
        let (dims, stack) = (encoder.cfg.output_dims, encoder.cfg.stack);
        self.stacking.extend(y.chunks(dims).map(|c| c.to_vec()));
        while self.stacking.len() >= stack {
            let frame: Vec<f32> = self.stacking.drain(..stack).flatten().collect();
            self.latents.push_back(device(frame, (1, 1, dims * stack), &self.model.device)?);
        }
        timing.encoder += start.elapsed();
        Ok(())
    }

    /// Latent frames queued for a step.
    pub fn ready(&self) -> usize {
        self.latents.len()
    }

    /// One step on the oldest queued latent frame: its text token, or `None` when none is
    /// queued.
    pub fn step(&mut self, timing: &mut Timing) -> Result<Option<u32>> {
        let Some(latent) = self.latents.pop_front() else { return Ok(None) };
        let lm = &self.model.lm;
        let start = Instant::now();
        let x = lm.runs(&lm.input(&latent, &self.lm)?, &mut self.lm)?;
        timing.lm += start.elapsed();
        let start = Instant::now();
        let token = argmax(&host(&lm.head(&x)?)?) as u32;
        timing.head += start.elapsed();
        self.lm.prev_token = token;
        Ok(Some(token))
    }

    /// End the stream: pads the last partial step, then feeds [`Config::flush_steps`] steps of
    /// silence, enough for the last words to come out, and the one sample past them the front end
    /// reads, so every step whose audio was pushed runs.
    pub fn flush(&mut self) -> Result<Vec<u32>> {
        self.flush_steps(self.model.config.flush_steps())
    }

    /// [`Stream::flush`] with `steps` steps of silence after the last partial step.
    pub fn flush_steps(&mut self, steps: usize) -> Result<Vec<u32>> {
        let frame = self.model.config.frame_size();
        let pad = (frame - self.pushed % frame) % frame;
        self.push(&vec![0.0; pad + steps * frame + 1])
    }

    /// Whether a token is text rather than padding.
    pub fn is_text(&self, token: u32) -> bool {
        let text = &self.model.config.text;
        token != text.padding_id && token != text.end_of_padding_id
    }
}

fn argmax(xs: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in xs.iter().enumerate() {
        if x > xs[best] {
            best = i;
        }
    }
    best
}
