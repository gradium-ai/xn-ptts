//! Live transcription for frontends, as `ptts::synth::Synth` is speech for Phonon's: either
//! model on whichever backend it runs on, behind one [`Transcriber`], and [`Session`]s on it that
//! take audio as it arrives and give back each step's voice activity and each word with its
//! times.
//!
//! A session also handles the silence around the speaker's audio that a stream needs: a little
//! before it, and at a flush the model's delay and more, so that the last words come out. That
//! silence is the session's own: no step is reported for it, and every time a session reports
//! counts the caller's audio only.

use crate::checkpoint::{Checkpoint, Weights};
use crate::graphlet::Graphlet;
use crate::tokenizer::Pieces;
use crate::words::{Word, Words};
use crate::{Arch, Graphon, SpeechStream};
use ptts::Tokenizer as _;
use ptts::synth::DeviceKind;
use std::collections::HashMap;
use std::sync::Arc;
use xn::{BackendQ, Result};

/// What a session needs to know about the model.
#[derive(Clone, Debug)]
pub struct ModelInfo {
    /// The rate of the audio a session takes.
    pub sample_rate: usize,
    /// Audio samples per step.
    pub frame_size: usize,
    /// Steps the text runs behind the audio.
    pub delay_steps: u64,
    /// Steps of silence a flush runs by default: the delay, and enough more to bring out every
    /// word.
    pub flush_steps: u64,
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

/// A loaded model, as a [`Transcriber`] drives it: implemented for Graphon and Graphlet, and by
/// tests for fakes.
pub trait Model: Send + Sync {
    fn info(&self) -> &ModelInfo;
    /// A new stream on the model.
    fn stream(&self) -> Result<Box<dyn ModelStream>>;
    /// Text for the tokens of one word.
    fn decode(&self, tokens: &[u32]) -> Result<String>;
}

/// One stream: [`ModelInfo::frame_size`] samples in, the steps that ran out. A model whose steps
/// need audio past their own frame returns them on a later push.
pub trait ModelStream: Send {
    fn push(&mut self, frame: &[f32]) -> Result<Vec<StepOut>>;
}

/// A loaded model, shared by any number of sessions.
#[derive(Clone)]
pub struct Transcriber {
    model: Arc<dyn Model>,
    device: &'static str,
}

impl Transcriber {
    /// Load an export with its linears' `weights` on `device`. Graphon runs on the CPU, and with
    /// float weights on CUDA (with the `cuda` feature); Graphlet runs on the CPU. `Auto` takes
    /// CUDA when the model and weights can run there and the build has it, else the CPU; Metal
    /// and Vulkan, which Graphon has no kernels tested on, take the CPU.
    pub fn load(checkpoint: &Checkpoint, weights: Weights, device: DeviceKind) -> Result<Self> {
        let cuda_ok = checkpoint.arch == Arch::Graphon && weights == Weights::Float;
        let cuda = match device {
            DeviceKind::Cuda if !cfg!(feature = "cuda") => {
                xn::bail!("this build has no CUDA: build with the `cuda` feature")
            }
            DeviceKind::Cuda if !cuda_ok => xn::bail!(
                "only Graphon with f32 weights runs on CUDA; this is a {:?} export with {:?} \
                 weights",
                checkpoint.arch,
                weights
            ),
            DeviceKind::Cuda => true,
            DeviceKind::Auto => cfg!(feature = "cuda") && cuda_ok,
            DeviceKind::Cpu | DeviceKind::Metal | DeviceKind::Vulkan => false,
        };
        if cuda {
            #[cfg(feature = "cuda")]
            {
                let gpu = xn::cuda_backend::Device::new(0);
                match (gpu, device) {
                    (Ok(gpu), _) => {
                        type F32 = xn::Unquantized<f32, xn::cuda_backend::Device>;
                        return Ok(Self { model: load::<F32>(checkpoint, gpu)?, device: "cuda" });
                    }
                    (Err(e), DeviceKind::Cuda) => return Err(e),
                    (Err(e), _) => tracing::warn!(error = %e, "CUDA did not start; on the CPU"),
                }
            }
        }
        let model = match weights {
            Weights::Float => load::<xn::Unquantized<f32, xn::CpuDevice>>(checkpoint, xn::CPU)?,
            Weights::Q8 => load::<xn::quantized::Q80F32>(checkpoint, xn::CPU)?,
        };
        Ok(Self { model, device: "cpu" })
    }

    /// A transcriber on a model of the caller's: a fake, in tests.
    pub fn from_model(model: Arc<dyn Model>) -> Self {
        Self { model, device: "cpu" }
    }

    pub fn info(&self) -> &ModelInfo {
        self.model.info()
    }

    /// `cpu` or `cuda`.
    pub fn device_name(&self) -> &'static str {
        self.device
    }

    /// A new session.
    pub fn session(&self, options: &SessionOptions) -> Result<Session> {
        let info = self.model.info();
        let mut session = Session {
            model: self.model.clone(),
            stream: self.model.stream()?,
            timeline: Timeline::default(),
            frame: Vec::with_capacity(info.frame_size),
            words: Words::with_ids(info.padding_id, info.end_of_padding_id),
            steps: 0,
            reported: 0,
            flush_steps: options.flush_steps.unwrap_or(info.flush_steps),
        };
        let silence = vec![0f32; options.initial_silence_steps as usize * info.frame_size];
        session.feed(&silence, true, &mut |_| {})?;
        Ok(session)
    }
}

fn load<Q: BackendQ>(checkpoint: &Checkpoint, device: Q::B) -> Result<Arc<dyn Model>>
where
    Graphon<Q>: Send + Sync,
    Graphlet<Q>: Send + Sync,
    crate::Stream<Q, Q>: Send,
    crate::graphlet::Stream<Q, Q>: Send,
{
    let pieces = Pieces::load(&checkpoint.tokenizer)?;
    let model: Arc<dyn Model> = match checkpoint.arch {
        Arch::Graphon => {
            let model = Arc::new(Graphon::<Q>::load(checkpoint, device)?);
            let c = &model.config;
            let info = ModelInfo {
                sample_rate: c.sample_rate,
                frame_size: c.frame_size(),
                delay_steps: c.delay_steps as u64,
                flush_steps: c.flush_steps() as u64,
                vad_windows: model.vad.as_ref().map(|v| v.windows().to_vec()).unwrap_or_default(),
                padding_id: c.text.padding_id,
                end_of_padding_id: c.text.end_of_padding_id,
                conditions: c.conditions.clone(),
            };
            Arc::new(Loaded { stream: move || model.stream(), pieces, info })
        }
        Arch::Graphlet => {
            let model = Arc::new(Graphlet::<Q>::load(checkpoint, device)?);
            let c = &model.config;
            let info = ModelInfo {
                sample_rate: c.sample_rate(),
                frame_size: c.frame_size(),
                delay_steps: c.delay_steps as u64,
                flush_steps: c.flush_steps() as u64,
                vad_windows: vec![],
                padding_id: c.text.padding_id,
                end_of_padding_id: c.text.end_of_padding_id,
                conditions: c.conditions.clone(),
            };
            Arc::new(Loaded { stream: move || model.stream(), pieces, info })
        }
    };
    Ok(model)
}

/// Either model, by the streams it makes.
struct Loaded<F> {
    stream: F,
    pieces: Pieces,
    info: ModelInfo,
}

impl<F, S> Model for Loaded<F>
where
    F: Fn() -> Result<S> + Send + Sync,
    S: SpeechStream + Send + 'static,
{
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn stream(&self) -> Result<Box<dyn ModelStream>> {
        Ok(Box::new(Steps((self.stream)()?)))
    }

    fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.pieces.decode(tokens)
    }
}

/// A [`SpeechStream`] read a step at a time.
struct Steps<S>(S);

impl<S: SpeechStream + Send> ModelStream for Steps<S> {
    fn push(&mut self, frame: &[f32]) -> Result<Vec<StepOut>> {
        let tokens = self.0.push(frame)?;
        // The heads' output is the last step's, so it belongs to the last token.
        let last = tokens.len().saturating_sub(1);
        let steps = tokens.into_iter().enumerate().map(|(i, token)| StepOut {
            token,
            inactivity: if i == last { self.0.inactivity().to_vec() } else { vec![] },
        });
        Ok(steps.collect())
    }
}

/// How a session runs.
#[derive(Clone, Debug)]
pub struct SessionOptions {
    /// Steps of silence the stream starts on, before the caller's audio.
    pub initial_silence_steps: u64,
    /// Steps of silence a flush runs; by default [`ModelInfo::flush_steps`].
    pub flush_steps: Option<u64>,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self { initial_silence_steps: 2, flush_steps: None }
    }
}

/// What a session reports, in the order it happens.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// One step of the caller's audio: the `index`th, ending `end_s` into that audio, with the
    /// probability that no speech follows within each voice activity window, as
    /// `(window_s, probability)`; empty for a model without the heads.
    Step { index: u64, end_s: f64, inactivity: Vec<(f32, f32)> },
    /// A word (sometimes a few short ones), once the model has written it: about where it
    /// starts and ends in the caller's audio.
    Word { text: String, start_s: f64, stop_s: f64 },
}

/// One stream of audio, at the model's rate ([`ModelInfo::sample_rate`]).
pub struct Session {
    model: Arc<dyn Model>,
    stream: Box<dyn ModelStream>,
    timeline: Timeline,
    /// Samples waiting for a whole frame.
    frame: Vec<f32>,
    words: Words,
    /// Model steps run so far.
    steps: u64,
    /// Steps reported so far.
    reported: u64,
    flush_steps: u64,
}

impl Session {
    pub fn info(&self) -> &ModelInfo {
        self.model.info()
    }

    /// Feed the caller's audio, in pieces of any length; `emit` gets what the steps it
    /// completes give.
    pub fn push(&mut self, pcm: &[f32], emit: &mut dyn FnMut(Event)) -> Result<()> {
        self.feed(pcm, false, emit)
    }

    /// Bring out every word of the audio pushed so far: complete its last step and run the
    /// flush's silence, then close the word in progress. The session carries on after it.
    pub fn flush(&mut self, emit: &mut dyn FnMut(Event)) -> Result<()> {
        let frame = self.info().frame_size as u64;
        let end = self.timeline.pushed + self.flush_steps * frame;
        let silence = vec![0f32; frame as usize];
        let mut fed = 0;
        while self.steps * frame < end {
            // The flush's silence, then to the end of its last frame, then a frame at a time,
            // until a model that reads past a step's frame has run them all.
            let pushed = self.timeline.pushed;
            let len = if pushed < end {
                ((end - pushed) as usize).min(frame as usize)
            } else {
                frame as usize - self.frame.len()
            };
            self.feed(&silence[..len], true, emit)?;
            fed += 1;
            if fed >= self.flush_steps + 64 {
                xn::bail!("the model ran no step on {fed} frames of silence")
            }
        }
        if let Some(word) = self.words.close() {
            self.word(word, emit)?;
        }
        Ok(())
    }

    /// Seconds of the caller's audio pushed so far.
    pub fn duration_s(&self) -> f64 {
        self.timeline.seconds(self.timeline.pushed, self.info().sample_rate)
    }

    /// Run `pcm` through the model, the session's own silence when `blank`.
    fn feed(&mut self, pcm: &[f32], blank: bool, emit: &mut dyn FnMut(Event)) -> Result<()> {
        let frame = self.info().frame_size;
        self.timeline.push(pcm.len() as u64, blank);
        self.frame.extend_from_slice(pcm);
        while self.frame.len() >= frame {
            let samples: Vec<f32> = self.frame.drain(..frame).collect();
            for step in self.stream.push(&samples)? {
                self.step(step, emit)?;
            }
        }
        Ok(())
    }

    fn step(&mut self, step: StepOut, emit: &mut dyn FnMut(Event)) -> Result<()> {
        let (frame, rate) = (self.info().frame_size as u64, self.info().sample_rate);
        let k = self.steps;
        self.steps += 1;
        let (start, end) = (k * frame, (k + 1) * frame);
        // A frame of the session's silence alone is not the caller's: no step for it.
        if self.timeline.client(end) > self.timeline.client(start) {
            let windows = &self.info().vad_windows;
            let inactivity = windows.iter().copied().zip(step.inactivity).collect();
            let end_s = self.timeline.seconds(end, rate);
            emit(Event::Step { index: self.reported, end_s, inactivity });
            self.reported += 1;
        }
        match self.words.push(step.token) {
            Some(word) => self.word(word, emit),
            None => Ok(()),
        }
    }

    fn word(&self, word: Word, emit: &mut dyn FnMut(Event)) -> Result<()> {
        // The pieces carry the space before the word; callers join words with their own.
        let text = self.model.decode(&word.tokens)?.trim().to_string();
        if !text.is_empty() {
            let start_s = self.step_seconds(word.marker_step);
            let stop_s = self.step_seconds(word.end_step).max(start_s);
            emit(Event::Word { text, start_s, stop_s });
        }
        Ok(())
    }

    /// The time in the caller's audio at which the audio of step `step`'s text starts: the
    /// delay before it.
    fn step_seconds(&self, step: u64) -> f64 {
        let info = self.info();
        let at = step.saturating_sub(info.delay_steps) * info.frame_size as u64;
        self.timeline.seconds(at, info.sample_rate)
    }
}

/// Where the model's audio stands against the caller's: positions count every sample run
/// through the model, and the session's silence is left out of the caller's times.
#[derive(Debug, Default)]
struct Timeline {
    /// Ranges of the session's silence.
    blanks: Vec<(u64, u64)>,
    /// Samples run through the model so far.
    pushed: u64,
}

impl Timeline {
    /// Record `len` samples, the session's silence when `blank`.
    fn push(&mut self, len: u64, blank: bool) {
        if blank && len > 0 {
            match self.blanks.last_mut() {
                Some((_, end)) if *end == self.pushed => *end += len,
                _ => self.blanks.push((self.pushed, self.pushed + len)),
            }
        }
        self.pushed += len;
    }

    /// The caller's samples before position `pos`.
    fn client(&self, pos: u64) -> u64 {
        let blank: u64 =
            self.blanks.iter().map(|&(start, end)| pos.clamp(start, end) - start).sum();
        pos - blank
    }

    /// The caller's time of position `pos`, in seconds.
    fn seconds(&self, pos: u64, rate: usize) -> f64 {
        self.client(pos) as f64 / rate as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_timeline_leaves_the_sessions_silence_out() {
        let mut t = Timeline::default();
        t.push(100, true);
        t.push(50, false);
        t.push(30, true);
        t.push(20, true);
        t.push(10, false);
        assert_eq!(t.blanks, [(0, 100), (150, 200)]);
        assert_eq!(t.client(0), 0);
        assert_eq!(t.client(120), 20);
        assert_eq!(t.client(170), 50);
        assert_eq!(t.client(210), 60);
    }
}
