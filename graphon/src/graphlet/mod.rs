//! Graphlet: a small Graphon. A Conformer encoder on log-mel features and a moshi-style text
//! decoder (the LM), each a few unique blocks run many times with static hyper-connections
//! between the runs.
//!
//! 16 kHz audio becomes 100 Hz log-mel frames, two strided 3x3 convolutions bring them to 25 Hz
//! (`frontend.rs`), and the Conformer runs its schedule of blocks over each frame (`encoder.rs`).
//! Its output frames, projected, are stacked in pairs into one 12.5 Hz latent frame per 80 ms
//! step, which the LM (`lm.rs`) adds to its input, as Graphon's trunk does with Gemimi's. The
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
use std::sync::Arc;

use encoder::{Encoder, EncoderState};
use lm::{Lm, LmState};
use xn::nn::var_builder::Path;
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
        crate::config::read_json(path)
    }

    /// The config of a `config.json` already read.
    pub(crate) fn from_bytes(json: &[u8]) -> Result<Self> {
        crate::config::parse_json(json, "config.json")
    }

    /// The rate of the audio a stream takes.
    pub fn sample_rate(&self) -> usize {
        self.frontend.sampling_rate
    }

    /// Audio samples per step.
    pub fn frame_size(&self) -> usize {
        crate::config::samples_per_frame(self.sample_rate(), self.frame_rate) as usize
    }

    /// Values the code cannot run with, which would otherwise panic or hang later.
    fn validate(&self) -> Result<()> {
        let (e, f, lm) = (&self.encoder, &self.frontend, &self.lm);
        lm.layer.validate("lm")?;
        if f.frame_length == 0 || f.hop_length == 0 || f.hop_length > f.frame_length {
            xn::bail!(
                "graphlet config: frontend.hop_length must be positive and no larger than frame_length"
            )
        }
        if e.context_left < 2 {
            xn::bail!("graphlet config: encoder.context_left is below 2")
        }
        if e.subsampling_channels.len() != 2 {
            xn::bail!("graphlet config: encoder.subsampling_channels needs two entries")
        }
        if e.stack == 0 || e.schedule.is_empty() || lm.schedule.is_empty() {
            xn::bail!("graphlet config: encoder.stack and both schedules must not be empty")
        }
        if e.hyper_streams == 0 || lm.hyper_streams == 0 {
            xn::bail!("graphlet config: hyper_streams must be at least 1")
        }
        if e.hidden == 0
            || e.num_heads == 0
            || !e.hidden.is_multiple_of(e.num_heads)
            || !e.hidden.is_multiple_of(2)
        {
            xn::bail!(
                "graphlet config: encoder.hidden must be even and split into its attention heads"
            )
        }
        if e.output_dims == 0 || e.subsampling_channels.contains(&0) {
            xn::bail!(
                "graphlet config: encoder.output_dims and subsampling_channels must be positive"
            )
        }
        if f.frame_length > f.fft_length || f.feature_size == 0 || !f.feature_size.is_multiple_of(4)
        {
            xn::bail!(
                "graphlet config: frontend.frame_length exceeds fft_length or feature_size is not a positive multiple of 4"
            )
        }
        // Two stride-2 convolutions, then one latent per stack of encoder frames.
        let frame =
            f.hop_length.checked_mul(4).and_then(|n| n.checked_mul(e.stack)).ok_or_else(|| {
                xn::Error::msg("graphlet hop_length and stack overflow the frame size")
            })?;
        crate::config::validate_timing(self.sample_rate(), self.frame_rate, self.delay_steps, frame)
    }

    /// Steps of silence a stream needs at its end for its last words to come out, as for
    /// Graphon ([`crate::config::Config::flush_steps`]).
    pub fn flush_steps(&self) -> usize {
        self.delay_steps + self.frame_rate.ceil() as usize
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct LmConfig {
    #[serde(flatten)]
    pub layer: crate::config::LayerConfig,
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
    /// Load a Graphlet export.
    pub fn load(checkpoint: &crate::checkpoint::Checkpoint, device: Q::B) -> Result<Self> {
        if checkpoint.arch != crate::Arch::Graphlet {
            xn::bail!("{} is not a Graphlet export", checkpoint.config.display())
        }
        let config = Config::load(&checkpoint.config)?;
        Self::load_files(config, &checkpoint.weights, device)
    }

    pub fn load_files(config: Config, model: &std::path::Path, device: Q::B) -> Result<Self> {
        Self::load_weights(config, model, device, crate::checkpoint::weights)
    }

    /// Load an export from its weights file's contents, a safetensors or a GGUF file.
    pub fn load_bytes(config: Config, model: Vec<u8>, device: Q::B) -> Result<Self> {
        Self::load_weights(config, model, device, crate::checkpoint::weights_from_bytes)
    }

    fn load_weights<S>(
        config: Config,
        model: S,
        device: Q::B,
        read: impl FnOnce(S, &Q::B) -> Result<Path<Q::B>>,
    ) -> Result<Self> {
        config.validate()?;
        let vb = &read(model, &device)?;
        let e = &config.encoder;
        let encoder = Encoder::load(vb, e, &config.frontend)?;
        let lm = Lm::load(vb, &config.lm, config.text.card, e.output_dims * e.stack)?;
        Ok(Self { config, encoder, lm, device })
    }

    /// A new stream, which holds on to the model.
    pub fn stream(self: &Arc<Self>) -> Result<Stream<Q, C>> {
        Ok(Stream {
            model: self.clone(),
            encoder: self.encoder.init_state(),
            lm: self.lm.init_state(self.config.text.card, &self.device)?,
            stacking: Vec::new(),
            latents: VecDeque::new(),
            pushed: 0,
        })
    }
}

/// One stream of audio, driven through [`crate::SpeechStream`]: `push` takes samples as they
/// arrive and runs a step for every latent frame they complete; [`Stream::encode`] and
/// [`Stream::step`] are its two halves.
pub struct Stream<Q: BackendQ, C: BackendQ<T = Q::T, B = Q::B>> {
    model: Arc<Graphlet<Q, C>>,
    encoder: EncoderState,
    lm: LmState<Q::T, Q::B>,
    /// Encoder output frames not yet stacked into a latent frame, `[output_dims]` each.
    stacking: Vec<Vec<f32>>,
    /// Latent frames waiting for their step.
    latents: VecDeque<Tensor<Q::T, Q::B>>,
    /// Samples pushed so far.
    pushed: usize,
}

impl<Q: BackendQ, C: BackendQ<T = Q::T, B = Q::B>> Stream<Q, C> {
    /// Run the encoder over new samples and queue the latent frames they complete.
    pub fn encode(&mut self, pcm: &[f32]) -> Result<()> {
        self.pushed += pcm.len();
        let encoder = &self.model.encoder;
        let Some(x) = encoder.frontend.push(&mut self.encoder.frontend, pcm)? else {
            return Ok(());
        };
        let y = host(&encoder.layers(&x, &mut self.encoder)?)?;
        let (dims, stack) = (encoder.cfg.output_dims, encoder.cfg.stack);
        self.stacking.extend(y.chunks(dims).map(|c| c.to_vec()));
        while self.stacking.len() >= stack {
            let frame: Vec<f32> = self.stacking.drain(..stack).flatten().collect();
            self.latents.push_back(device(frame, (1, 1, dims * stack), &self.model.device)?);
        }
        Ok(())
    }

    /// One step on the oldest queued latent frame: its text token, or `None` when none is
    /// queued.
    pub fn step(&mut self) -> Result<Option<u32>> {
        let Some(latent) = self.latents.pop_front() else { return Ok(None) };
        let lm = &self.model.lm;
        let x = lm.io.input(self.lm.prev_token, self.lm.step, &latent)?;
        let x = lm.runs(&x, &mut self.lm)?;
        let token = crate::decoder::argmax(&host(&lm.io.head(&x)?)?) as u32;
        self.lm.prev_token = token;
        Ok(Some(token))
    }
}

impl<Q: BackendQ, C: BackendQ<T = Q::T, B = Q::B>> crate::SpeechStream for Stream<Q, C> {
    fn sample_rate(&self) -> usize {
        self.model.config.sample_rate()
    }

    fn frame_size(&self) -> usize {
        self.model.config.frame_size()
    }

    fn push(&mut self, pcm: &[f32]) -> Result<Vec<u32>> {
        self.encode(pcm)?;
        let mut tokens = Vec::with_capacity(self.latents.len());
        while let Some(token) = self.step()? {
            tokens.push(token);
        }
        Ok(tokens)
    }

    /// Also feeds the one sample past the last step that the front end reads.
    fn flush_steps(&mut self, steps: usize) -> Result<Vec<u32>> {
        let frame = self.model.config.frame_size();
        let pad = (frame - self.pushed % frame) % frame;
        self.push(&vec![0.0; pad + steps * frame + 1])
    }

    fn default_flush_steps(&self) -> usize {
        self.model.config.flush_steps()
    }

    fn is_text(&self, token: u32) -> bool {
        self.model.config.text.is_text(token)
    }
}
