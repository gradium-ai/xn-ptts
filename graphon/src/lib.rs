//! Graphon: streaming speech-to-text.
//!
//! 24 kHz audio goes through the Gemimi encoder ([`gemimi`]), one latent frame per 80 ms step,
//! and each frame is summed into the input of a text decoder ([`trunk`]) that emits one text
//! token per step, a fixed number of steps ([`config::Config::delay_steps`]) behind the audio.
//! [`Graphon`] holds both and [`Stream`] drives them over a stream of samples. A checkpoint with
//! voice activity heads ([`vad`]) also gives, at every step, the probability that the speaker
//! stays silent for each of a few windows.
//!
//! [`graphlet`] is a much smaller model with its own encoder on log-mel features and the same
//! token stream. [`checkpoint::Checkpoint`] finds an export, in a folder or on the Hugging Face
//! Hub, and tells which of the two it holds.

mod attention;
pub mod checkpoint;
pub mod config;
mod decoder;
pub mod gemimi;
pub mod graphlet;
pub mod quantize;
#[cfg(test)]
mod test_weights;
pub mod tokenizer;
pub mod transcriber;
pub mod trunk;
pub mod vad;
pub mod words;

use checkpoint::Checkpoint;
use config::Config;
use gemimi::{Gemimi, GemimiState};
use std::sync::Arc;
use trunk::{Trunk, TrunkState};
use vad::Vad;
use xn::{BackendQ, Result, Tensor, WithDTypeF};

/// Which model an export holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    /// [`Graphon`]: a Gemimi encoder and a trunk.
    Graphon,
    /// [`graphlet::Graphlet`].
    Graphlet,
}

impl Arch {
    /// Read an export's `config.json`: a Graphlet's has an `lm`, a Graphon's a `trunk`.
    pub(crate) fn read(path: &std::path::Path) -> Result<Self> {
        Self::of(&config::read_json(path)?)
            .map_err(|e| xn::Error::msg(format!("{}: {e}", path.display())))
    }

    /// Tell the two apart by the contents of a `config.json`.
    pub(crate) fn from_config(json: &[u8]) -> Result<Self> {
        Self::of(&config::parse_json(json, "config.json")?)
    }

    fn of(config: &serde_json::Value) -> Result<Self> {
        match (config.get("trunk"), config.get("lm")) {
            (Some(_), None) => Ok(Self::Graphon),
            (None, Some(_)) => Ok(Self::Graphlet),
            _ => xn::bail!("neither a Graphon nor a Graphlet config"),
        }
    }
}

/// The trunk with weights `Q`, the encoder with weights `C`. Both compute in the same dtype.
pub struct Graphon<Q: BackendQ, C: BackendQ<T = Q::T, B = Q::B> = Q> {
    pub config: Config,
    pub gemimi: Gemimi<C>,
    pub trunk: Trunk<Q>,
    pub vad: Option<Vad<Q>>,
    device: Q::B,
}

impl<Q: BackendQ, C: BackendQ<T = Q::T, B = Q::B>> Graphon<Q, C> {
    /// Load a Graphon export.
    pub fn load(checkpoint: &Checkpoint, device: Q::B) -> Result<Self> {
        let Some(encoder) = &checkpoint.encoder else {
            xn::bail!("{} is not a Graphon export", checkpoint.config.display())
        };
        let config = Config::load(&checkpoint.config)?;
        Self::load_files(config, &checkpoint.weights, encoder, device)
    }

    pub fn load_files(
        config: Config,
        model: &std::path::Path,
        gemimi: &std::path::Path,
        device: Q::B,
    ) -> Result<Self> {
        let gemimi = checkpoint::weights(gemimi, &device)?;
        let model = checkpoint::weights(model, &device)?;
        Self::load_weights(config, &model, &gemimi, device)
    }

    /// Load an export from its files' contents: the bytes of `model` and `gemimi`, each a
    /// safetensors or a GGUF file.
    pub fn load_bytes(
        config: Config,
        model: Vec<u8>,
        gemimi: Vec<u8>,
        device: Q::B,
    ) -> Result<Self> {
        let gemimi = checkpoint::weights_from_bytes(gemimi, &device)?;
        let model = checkpoint::weights_from_bytes(model, &device)?;
        Self::load_weights(config, &model, &gemimi, device)
    }

    fn load_weights(
        config: Config,
        vb: &xn::nn::var_builder::Path<Q::B>,
        gemimi: &xn::nn::var_builder::Path<Q::B>,
        device: Q::B,
    ) -> Result<Self> {
        let gemimi = Gemimi::load(gemimi, &config.gemimi)?;
        let mut trunk = Trunk::load(vb, &config.trunk, config.text.card, config.gemimi.latent_dim)?;
        let vad = match &config.vad {
            Some(cfg) => {
                trunk.set_taps(&cfg.layers)?;
                Some(Vad::load(vb, cfg, config.trunk.layer.dim)?)
            }
            None => None,
        };
        if gemimi.frame_size() != config.frame_size() {
            xn::bail!(
                "the encoder makes one frame per {} samples, the config steps every {}",
                gemimi.frame_size(),
                config.frame_size()
            )
        }
        Ok(Self { config, gemimi, trunk, vad, device })
    }

    /// A new stream, which holds on to the model. It runs the voice activity heads when the model
    /// has them ([`Stream::set_vad`] turns them off).
    pub fn stream(self: &Arc<Self>) -> Result<Stream<Q, C>> {
        Ok(Stream {
            model: self.clone(),
            gemimi: self.gemimi.init_state(1)?,
            trunk: self.trunk.init_state(1)?,
            pending: Vec::new(),
            vad: self.vad.is_some(),
            inactivity: Vec::new(),
        })
    }
}

/// One stream of audio, driven through [`SpeechStream`]: push samples as they arrive, and each
/// whole step's worth runs at once.
pub struct Stream<Q: BackendQ, C: BackendQ<T = Q::T, B = Q::B>> {
    model: Arc<Graphon<Q, C>>,
    pub gemimi: GemimiState<Q::T, Q::B>,
    pub trunk: TrunkState<Q::T, Q::B>,
    pending: Vec<f32>,
    /// Whether steps run the voice activity heads.
    vad: bool,
    inactivity: Vec<f32>,
}

impl<Q: BackendQ, C: BackendQ<T = Q::T, B = Q::B>> Stream<Q, C> {
    /// One step: exactly one frame of samples in, one text token out.
    pub fn step(&mut self, frame: &[f32]) -> Result<u32> {
        let model = &*self.model;
        let samples = frame.iter().map(|&s| Q::T::from_f32(s)).collect();
        let pcm = Tensor::from_vec(samples, (1, 1, frame.len()), &model.device)?;
        let latent = model.gemimi.step(&pcm, &mut self.gemimi)?;
        let token = model.trunk.step(&latent, &mut self.trunk)?;
        if let (true, Some(vad)) = (self.vad, &model.vad) {
            self.inactivity = vad.inactivity(self.trunk.taps())?;
        }
        Ok(token)
    }

    /// Run the voice activity heads at every step (the default when the model has them) or not.
    pub fn set_vad(&mut self, on: bool) {
        self.vad = on && self.model.vad.is_some();
        self.inactivity.clear();
    }
}

/// What the streams of both models have in common, for code that runs either: [`Stream`] and
/// [`graphlet::Stream`]. After an error a stream's state is undefined: start a new one.
pub trait SpeechStream {
    /// The rate of the mono audio [`SpeechStream::push`] takes.
    fn sample_rate(&self) -> usize;

    /// Audio samples per step.
    fn frame_size(&self) -> usize;

    /// Feed samples as they arrive; returns the text tokens of the steps that ran, padding
    /// included.
    fn push(&mut self, pcm: &[f32]) -> Result<Vec<u32>>;

    /// End the stream: pads the last partial step, then feeds `steps` steps of silence and runs
    /// every step whose audio was pushed. Call it once; start a new stream for more audio.
    fn flush_steps(&mut self, steps: usize) -> Result<Vec<u32>>;

    /// The steps of silence [`SpeechStream::flush`] feeds: the text delay and a second more,
    /// since the model writes a word's last pieces a few steps after the delay.
    fn default_flush_steps(&self) -> usize;

    /// End the stream with enough silence for the last words to come out.
    fn flush(&mut self) -> Result<Vec<u32>> {
        let steps = self.default_flush_steps();
        self.flush_steps(steps)
    }

    /// Whether a token is text rather than padding.
    fn is_text(&self, token: u32) -> bool;

    /// The last step's probabilities that no speech follows within each of the model's windows
    /// ([`vad::Vad::windows`]); empty when the model has no voice activity heads or they did not
    /// run.
    fn inactivity(&self) -> &[f32] {
        &[]
    }
}

impl<Q: BackendQ, C: BackendQ<T = Q::T, B = Q::B>> SpeechStream for Stream<Q, C> {
    fn sample_rate(&self) -> usize {
        self.model.config.sample_rate
    }

    fn frame_size(&self) -> usize {
        self.model.config.frame_size()
    }

    fn push(&mut self, pcm: &[f32]) -> Result<Vec<u32>> {
        let mut pending = std::mem::take(&mut self.pending);
        pending.extend_from_slice(pcm);
        let frame = self.model.config.frame_size();
        let whole = pending.len() / frame * frame;
        let tokens = pending[..whole].chunks(frame).map(|c| self.step(c)).collect();
        pending.drain(..whole);
        self.pending = pending;
        tokens
    }

    fn flush_steps(&mut self, steps: usize) -> Result<Vec<u32>> {
        let frame = self.model.config.frame_size();
        let pad = (frame - self.pending.len() % frame) % frame;
        let mut tail = std::mem::take(&mut self.pending);
        tail.resize(tail.len() + pad + steps * frame, 0.0);
        self.push(&tail)
    }

    fn default_flush_steps(&self) -> usize {
        self.model.config.flush_steps()
    }

    fn is_text(&self, token: u32) -> bool {
        self.model.config.text.is_text(token)
    }

    fn inactivity(&self) -> &[f32] {
        &self.inactivity
    }
}
