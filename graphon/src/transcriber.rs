//! Live transcription for frontends, as `ptts::synth::Synth` is speech for Phonon's: either
//! model on whichever backend it runs on, behind one [`Transcriber`], and [`Session`]s on it that
//! take audio as it arrives and give back each step's voice activity and each word with its
//! times.
//!
//! A session also handles the silence around the speaker's audio that a stream needs: a little
//! before it, and at a flush the model's delay and more, so that the last words come out. That
//! silence is the session's own: no step is reported for it, and every time a session reports
//! counts the caller's audio only. With the `audio` feature, a session takes audio at any rate
//! and resamples it to the model's as it arrives.

#[cfg(not(target_arch = "wasm32"))]
use crate::checkpoint::Checkpoint;
use crate::checkpoint::{InMemory, Weights};
use crate::graphlet::Graphlet;
use crate::tokenizer::Pieces;
use crate::words::{Word, Words};
use crate::{Arch, Graphon, SpeechStream};
use ptts::Tokenizer as _;
// `Synth`, and its device choice with it, is not built for wasm, where this crate runs on the CPU.
#[cfg(not(target_arch = "wasm32"))]
use ptts::synth::DeviceKind;
use std::collections::HashMap;
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use xn::{BackendQ, Result, ThreadSafe};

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

impl ModelInfo {
    /// The languages the export was made for, from its `lang` condition, which can list several;
    /// empty when it does not say.
    pub fn languages(&self) -> Vec<String> {
        let lang = self.conditions.get("lang");
        lang.map(|l| l.split(',').map(|l| l.trim().to_string()).collect()).unwrap_or_default()
    }

    /// Seconds the text runs behind the audio.
    pub fn delay_s(&self) -> f64 {
        (self.delay_steps * self.frame_size as u64) as f64 / self.sample_rate as f64
    }
}

/// What one model step gives.
#[derive(Clone, Debug, PartialEq)]
pub struct StepOut {
    pub token: u32,
    /// The probability that no speech follows within each of [`ModelInfo::vad_windows`].
    pub inactivity: Vec<f32>,
}

/// `Send` on native; no bound in a browser, where WebGPU objects stay on the thread that made them
/// (as [`xn::ThreadSafe`], which adds `Sync`).
#[cfg(not(target_arch = "wasm32"))]
pub trait MaybeSend: Send {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + ?Sized> MaybeSend for T {}
#[cfg(target_arch = "wasm32")]
pub trait MaybeSend {}
#[cfg(target_arch = "wasm32")]
impl<T: ?Sized> MaybeSend for T {}

/// A loaded model, as a [`Transcriber`] drives it: implemented for Graphon and Graphlet, and by
/// tests for fakes. `Send + Sync`, except in a browser.
pub trait Model: ThreadSafe {
    fn info(&self) -> &ModelInfo;
    /// A new stream on the model.
    fn stream(&self) -> Result<Box<dyn ModelStream>>;
    /// Text for the tokens of one word.
    fn decode(&self, tokens: &[u32]) -> Result<String>;
}

/// One stream: [`ModelInfo::frame_size`] samples in, the steps that ran out. A model whose steps
/// need audio past their own frame returns them on a later push. `Send`, except in a browser.
pub trait ModelStream: MaybeSend {
    fn push(&mut self, frame: &[f32]) -> Result<Vec<StepOut>>;

    /// [`ModelStream::push`] for a device whose results can only be awaited: WebGPU in a browser.
    fn push_async<'a>(&'a mut self, frame: &'a [f32]) -> StepsFuture<'a> {
        Box::pin(std::future::ready(self.push(frame)))
    }
}

/// What [`ModelStream::push_async`] returns.
pub type StepsFuture<'a> = Pin<Box<dyn Future<Output = Result<Vec<StepOut>>> + 'a>>;

/// Error if this build has no `device`, or `weights` do not run on it: what can be refused before
/// an export is downloaded. [`Transcriber::load`] checks this too, and then that the export's
/// model runs there.
#[cfg(not(target_arch = "wasm32"))]
pub fn check_device(weights: Weights, device: DeviceKind) -> ptts::Result<()> {
    let (name, feature, compiled) = match device {
        DeviceKind::Auto | DeviceKind::Cpu => return Ok(()),
        DeviceKind::Cuda => ("CUDA", "cuda", cfg!(feature = "cuda")),
        DeviceKind::Metal => ("Metal", "metal", cfg!(feature = "metal")),
        DeviceKind::Vulkan => ("Vulkan", "vulkan", cfg!(feature = "vulkan")),
    };
    if !compiled {
        return Err(ptts::Error::Unsupported(format!(
            "this build has no {name} for speech to text: build with the `{feature}` feature"
        )));
    }
    if weights != Weights::Float {
        return Err(ptts::Error::Unsupported(format!(
            "q8_0 speech-to-text weights run on the CPU; {name} takes f32"
        )));
    }
    Ok(())
}

/// A loaded model, shared by any number of sessions.
#[derive(Clone)]
pub struct Transcriber {
    model: Arc<dyn Model>,
    device: &'static str,
}

impl Transcriber {
    /// Load an export with its linears' `weights` on `device`. Graphon runs on the CPU, and with
    /// float weights on CUDA, Metal or Vulkan, each with the feature of its name; Graphlet runs on
    /// the CPU. `Auto` takes CUDA when the model and weights can run there and the build has it,
    /// else the CPU: Metal and Vulkan run only when asked for. A GPU asked for that cannot run the
    /// export, or does not start, is an error.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load(checkpoint: &Checkpoint, weights: Weights, device: DeviceKind) -> Result<Self> {
        check_device(weights, device)?;
        let gpu_ok = checkpoint.arch == Arch::Graphon && weights == Weights::Float;
        if !gpu_ok && !matches!(device, DeviceKind::Auto | DeviceKind::Cpu) {
            xn::bail!(
                "only Graphon runs on a GPU; this is a {:?} export, which runs on the CPU, not on \
                 {device:?}",
                checkpoint.arch
            )
        }
        match device {
            #[cfg(feature = "cuda")]
            DeviceKind::Cuda => {
                return Self::load_gpu(checkpoint, xn::cuda_backend::Device::new(0)?, "cuda");
            }
            #[cfg(feature = "metal")]
            DeviceKind::Metal => {
                let gpu = xn::metal_backend::Device::new(0)?;
                let Self { model, device } = Self::load_gpu(checkpoint, gpu, "metal")?;
                return Ok(Self {
                    model: Arc::new(OneAtATime { model, turn: <_>::default() }),
                    device,
                });
            }
            #[cfg(feature = "vulkan")]
            DeviceKind::Vulkan => {
                return Self::load_gpu(checkpoint, xn::vulkan_backend::Device::new(0)?, "vulkan");
            }
            #[cfg(feature = "cuda")]
            DeviceKind::Auto if gpu_ok => match xn::cuda_backend::Device::new(0) {
                Ok(gpu) => return Self::load_gpu(checkpoint, gpu, "cuda"),
                Err(e) => tracing::warn!(error = %e, "CUDA did not start; on the CPU"),
            },
            _ => {}
        }
        let model = match weights {
            Weights::Float => load::<xn::Unquantized<f32, xn::CpuDevice>>(checkpoint, xn::CPU)?,
            Weights::Q8 => load::<xn::quantized::Q80F32>(checkpoint, xn::CPU)?,
        };
        Ok(Self { model, device: "cpu" })
    }

    #[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
    fn load_gpu<B: xn::Backend>(
        checkpoint: &Checkpoint,
        gpu: B,
        device: &'static str,
    ) -> Result<Self> {
        Ok(Self { model: load::<xn::Unquantized<f32, B>>(checkpoint, gpu)?, device })
    }

    /// Load an export from its files' contents, on the CPU, with its linears' `weights`: for a
    /// frontend that has no file system, the browser. `Weights::Q8` quantizes float weights at
    /// load, as [`Transcriber::load`] does.
    pub fn load_in_memory(files: InMemory, weights: Weights) -> Result<Self> {
        let model = match weights {
            Weights::Float => load_in_memory::<xn::Unquantized<f32, xn::CpuDevice>>(files)?,
            Weights::Q8 => load_in_memory::<xn::quantized::Q80F32>(files)?,
        };
        Ok(Self { model, device: "cpu" })
    }

    /// Load a Graphon export from its files' contents on `device`. `Weights::Q8` takes GGUF files
    /// that `quantize` wrote, whose weights go to the GPU as they are, and `Weights::Float` runs
    /// float weights in f32. A Graphlet is an error: it runs on the CPU only.
    ///
    /// In a browser, start its sessions and drive them with the `_async` calls. The others need
    /// the GPU's results at once, which a browser cannot give, and return an error.
    #[cfg(feature = "webgpu")]
    pub fn load_webgpu(
        files: InMemory,
        weights: Weights,
        device: xn::WebGpuDevice,
    ) -> Result<Self> {
        Ok(Self { model: crate::webgpu::load(files, weights, device)?, device: "webgpu" })
    }

    /// A transcriber on a model of the caller's: a fake, in tests.
    pub fn from_model(model: Arc<dyn Model>) -> Self {
        Self { model, device: "cpu" }
    }

    pub fn info(&self) -> &ModelInfo {
        self.model.info()
    }

    /// `cpu`, `cuda`, `metal`, `vulkan` or `webgpu`.
    pub fn device_name(&self) -> &'static str {
        self.device
    }

    /// A new session.
    pub fn session(&self, options: &SessionOptions) -> Result<Session> {
        let (mut session, silence) = self.start(options)?;
        session.feed(&silence, true, &mut |_| {})?;
        Ok(session)
    }

    /// [`Transcriber::session`] on a device whose results can only be awaited.
    pub async fn session_async(&self, options: &SessionOptions) -> Result<Session> {
        let (mut session, silence) = self.start(options)?;
        session.feed_async(&silence, true, &mut |_| {}).await?;
        Ok(session)
    }

    /// A session, and the silence to feed it before the caller's audio.
    fn start(&self, options: &SessionOptions) -> Result<(Session, Vec<f32>)> {
        let info = self.model.info();
        // A custom Model can bypass the export loaders. feed must consume samples on every step.
        if info.frame_size == 0 {
            xn::bail!("a model's frame size must be positive")
        }
        let model_rate = info.sample_rate;
        let rate = options.input_rate(model_rate)?;
        let session = Session {
            sample_rate: rate,
            #[cfg(feature = "audio")]
            resampler: if rate == model_rate {
                None
            } else {
                // Use 10 ms chunks to keep the delay small on a live stream.
                Some(Box::new(ptts::audio::Resampler::new(rate, model_rate, rate.div_ceil(100))?))
            },
            inactivity: vec![],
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
        Ok((session, silence))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn load<Q: BackendQ>(checkpoint: &Checkpoint, device: Q::B) -> Result<Arc<dyn Model>> {
    let pieces = Pieces::load(&checkpoint.tokenizer)?;
    Ok(match checkpoint.arch {
        Arch::Graphon => graphon(Graphon::<Q>::load(checkpoint, device)?, pieces),
        Arch::Graphlet => graphlet(Graphlet::<Q>::load(checkpoint, device)?, pieces),
    })
}

fn load_in_memory<Q: BackendQ<B = xn::CpuDevice, LinearQ: Send + Sync>>(
    files: InMemory,
) -> Result<Arc<dyn Model>> {
    let InMemory { config, tokenizer, weights, encoder } = files;
    let pieces = Pieces::from_bytes(&tokenizer)?;
    Ok(match Arch::from_config(&config)? {
        Arch::Graphon => {
            let Some(encoder) = encoder else {
                xn::bail!("a Graphon export needs its encoder's weights too, gemimi")
            };
            let config = crate::config::Config::from_bytes(&config)?;
            graphon(Graphon::<Q>::load_bytes(config, weights, encoder, xn::CPU)?, pieces)
        }
        Arch::Graphlet => {
            let config = crate::graphlet::Config::from_bytes(&config)?;
            graphlet(Graphlet::<Q>::load_bytes(config, weights, xn::CPU)?, pieces)
        }
    })
}

fn graphon<Q: BackendQ>(model: Graphon<Q>, pieces: Pieces) -> Arc<dyn Model>
where
    Graphon<Q>: Send + Sync,
    crate::Stream<Q, Q>: Send,
{
    let model = Arc::new(model);
    let info = graphon_info(&model);
    Arc::new(Loaded { stream: move || model.stream(), pieces, info })
}

pub(crate) fn graphon_info<Q: BackendQ>(model: &Graphon<Q>) -> ModelInfo {
    let c = &model.config;
    ModelInfo {
        sample_rate: c.sample_rate,
        frame_size: c.frame_size(),
        delay_steps: c.delay_steps as u64,
        flush_steps: c.flush_steps() as u64,
        vad_windows: model.vad.as_ref().map(|v| v.windows().to_vec()).unwrap_or_default(),
        padding_id: c.text.padding_id,
        end_of_padding_id: c.text.end_of_padding_id,
        conditions: c.conditions.clone(),
    }
}

fn graphlet<Q: BackendQ>(model: Graphlet<Q>, pieces: Pieces) -> Arc<dyn Model>
where
    Graphlet<Q>: Send + Sync,
    crate::graphlet::Stream<Q, Q>: Send,
{
    let model = Arc::new(model);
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

/// Either model, by the streams it makes.
pub(crate) struct Loaded<F> {
    pub(crate) stream: F,
    pub(crate) pieces: Pieces,
    pub(crate) info: ModelInfo,
}

impl<F, S> Model for Loaded<F>
where
    F: Fn() -> Result<S> + ThreadSafe,
    Steps<S>: ModelStream + 'static,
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

/// The session has already assembled an exact frame.
pub(crate) struct Steps<S>(pub(crate) S);

impl<Q: BackendQ> ModelStream for Steps<crate::Stream<Q, Q>>
where
    Self: Send,
{
    fn push(&mut self, frame: &[f32]) -> Result<Vec<StepOut>> {
        let token = self.0.step(frame)?;
        Ok(vec![StepOut { token, inactivity: self.0.inactivity().to_vec() }])
    }
}

impl<Q: BackendQ> ModelStream for Steps<crate::graphlet::Stream<Q, Q>>
where
    Self: Send,
{
    fn push(&mut self, frame: &[f32]) -> Result<Vec<StepOut>> {
        // Graphlet needs lookahead and has no voice activity heads.
        let tokens = self.0.push(frame)?;
        Ok(tokens.into_iter().map(|token| StepOut { token, inactivity: vec![] }).collect())
    }
}

/// A model whose streams take turns on their device, one step at a time. Metal needs it: xn 0.2.16
/// tags a buffer with the open batch before it locks the batch to record the command. When another
/// thread submits in between, the command runs in a later batch than its tag says, and a read
/// waits for the wrong one. The device has a single queue, so taking turns costs little. Streams
/// made from a [`Graphon`] directly do not get this.
#[cfg(feature = "metal")]
struct OneAtATime<M> {
    turn: Arc<std::sync::Mutex<()>>,
    model: M,
}

#[cfg(feature = "metal")]
impl<M> OneAtATime<M> {
    fn turn(&self) -> std::sync::MutexGuard<'_, ()> {
        // It guards no data, so a panic in another stream's step leaves nothing broken here.
        self.turn.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(feature = "metal")]
impl Model for OneAtATime<Arc<dyn Model>> {
    fn info(&self) -> &ModelInfo {
        self.model.info()
    }

    fn stream(&self) -> Result<Box<dyn ModelStream>> {
        let _turn = self.turn();
        Ok(Box::new(OneAtATime { turn: self.turn.clone(), model: self.model.stream()? }))
    }

    fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.model.decode(tokens)
    }
}

#[cfg(feature = "metal")]
impl ModelStream for OneAtATime<Box<dyn ModelStream>> {
    fn push(&mut self, frame: &[f32]) -> Result<Vec<StepOut>> {
        // Not through `turn`, which would borrow the whole of `self`.
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        self.model.push(frame)
    }
}

/// How a session runs.
#[derive(Clone, Debug)]
pub struct SessionOptions {
    /// The rate of the audio the session takes, in Hz; by default the model's
    /// ([`ModelInfo::sample_rate`]). Another rate needs the `audio` feature.
    pub sample_rate: Option<usize>,
    /// Steps of silence the stream starts on, before the caller's audio.
    pub initial_silence_steps: u64,
    /// Steps of silence a flush runs; by default [`ModelInfo::flush_steps`].
    pub flush_steps: Option<u64>,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self { sample_rate: None, initial_silence_steps: 2, flush_steps: None }
    }
}

impl SessionOptions {
    fn input_rate(&self, model_rate: usize) -> Result<usize> {
        let rate = self.sample_rate.unwrap_or(model_rate);
        if rate == 0 {
            xn::bail!("a session's sample rate must be positive")
        }
        if !cfg!(feature = "audio") && rate != model_rate {
            xn::bail!(
                "audio at {rate} Hz for a model that reads {model_rate} Hz: resampling needs the `audio` feature"
            )
        }
        Ok(rate)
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

/// One stream of audio, at [`Session::sample_rate`].
pub struct Session {
    sample_rate: usize,
    #[cfg(feature = "audio")]
    resampler: Option<Box<ptts::audio::Resampler>>,
    /// The last step's voice activity, as `(window_s, probability)`.
    inactivity: Vec<(f32, f32)>,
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

    /// The rate of the audio the session takes, in Hz.
    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    /// The probability that no speech follows within each voice activity window, as
    /// `(window_s, probability)`, after the last step of the caller's audio; empty before the
    /// first step and for a model without the heads.
    pub fn inactivity(&self) -> &[(f32, f32)] {
        &self.inactivity
    }

    /// Feed the caller's audio, at [`Session::sample_rate`], in pieces of any length; `emit`
    /// gets what the steps it completes give.
    pub fn push(&mut self, pcm: &[f32], emit: &mut dyn FnMut(Event)) -> Result<()> {
        ready(self.push_async(pcm, emit))
    }

    /// [`Session::push`] on a device whose results can only be awaited. Drive one session's
    /// futures to their end, one at a time: after one is dropped, or an error, start a new session.
    pub async fn push_async(&mut self, pcm: &[f32], emit: &mut dyn FnMut(Event)) -> Result<()> {
        #[cfg(feature = "audio")]
        if let Some(resampler) = &mut self.resampler {
            let samples = resampler.push(pcm)?;
            return self.feed_async(&samples, false, emit).await;
        }
        self.feed_async(pcm, false, emit).await
    }

    /// Bring out every word of the audio pushed so far: complete its last step and run the
    /// flush's silence, then close the word in progress. The session carries on after it.
    pub fn flush(&mut self, emit: &mut dyn FnMut(Event)) -> Result<()> {
        ready(self.flush_async(emit))
    }

    /// [`Session::flush`] on a device whose results can only be awaited, as
    /// [`Session::push_async`].
    pub async fn flush_async(&mut self, emit: &mut dyn FnMut(Event)) -> Result<()> {
        #[cfg(feature = "audio")]
        if let Some(resampler) = &mut self.resampler {
            let rest = resampler.flush()?;
            self.feed_async(&rest, false, emit).await?;
        }
        let frame = self.info().frame_size as u64;
        let end = self.timeline.pushed + self.flush_steps * frame;
        let silence = vec![0f32; frame as usize];
        let mut fed = 0;
        while self.steps * frame < end {
            // Complete the pending frame, then feed whole frames until lookahead is satisfied.
            let len = frame as usize - self.frame.len();
            self.feed_async(&silence[..len], true, emit).await?;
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

    fn feed(&mut self, pcm: &[f32], blank: bool, emit: &mut dyn FnMut(Event)) -> Result<()> {
        ready(self.feed_async(pcm, blank, emit))
    }

    /// Run `pcm` through the model, the session's own silence when `blank`.
    async fn feed_async(
        &mut self,
        mut pcm: &[f32],
        blank: bool,
        emit: &mut dyn FnMut(Event),
    ) -> Result<()> {
        let frame = self.info().frame_size;
        self.timeline.push(pcm.len() as u64, blank);
        while !pcm.is_empty() {
            let (part, rest) = pcm.split_at((frame - self.frame.len()).min(pcm.len()));
            pcm = rest;
            // Borrow whole frames. Only samples split across pushes need buffering.
            let samples = if part.len() == frame {
                part
            } else {
                self.frame.extend_from_slice(part);
                if self.frame.len() < frame {
                    break;
                }
                &self.frame
            };
            let steps = self.stream.push_async(samples).await;
            self.frame.clear();
            for step in steps? {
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
            let inactivity: Vec<_> = windows.iter().copied().zip(step.inactivity).collect();
            // A step that ran with others in one push carries none: the last one has them.
            if !inactivity.is_empty() {
                self.inactivity.clone_from(&inactivity);
            }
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

/// The result of a future that has nothing to wait for, as on every device but WebGPU in a
/// browser. There it is an error.
pub(crate) fn ready<T>(future: impl Future<Output = Result<T>>) -> Result<T> {
    match pin!(future).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(result) => result,
        Poll::Pending => {
            xn::bail!("this device's results can only be awaited: use the `_async` calls")
        }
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
    fn model_info_gives_languages_and_delay() {
        let mut info = ModelInfo {
            sample_rate: 24000,
            frame_size: 1920,
            delay_steps: 10,
            flush_steps: 12,
            vad_windows: vec![],
            padding_id: 3,
            end_of_padding_id: 0,
            conditions: HashMap::from([("lang".to_string(), "en, fr".to_string())]),
        };
        assert_eq!(info.languages(), ["en", "fr"]);
        assert_eq!(info.delay_s(), 0.8);
        info.conditions.clear();
        assert!(info.languages().is_empty());
    }

    #[test]
    fn a_gpu_that_cannot_run_the_export_is_refused_before_its_files_are_read() {
        let missing = std::path::PathBuf::from("missing");
        let export = |arch| Checkpoint {
            arch,
            config: missing.clone(),
            weights: missing.clone(),
            encoder: Some(missing.clone()),
            tokenizer: missing.clone(),
        };
        let load = |arch, weights, device| {
            Transcriber::load(&export(arch), weights, device).err().unwrap().to_string()
        };
        for (device, name, feature, built) in [
            (DeviceKind::Cuda, "CUDA", "`cuda` feature", cfg!(feature = "cuda")),
            (DeviceKind::Metal, "Metal", "`metal` feature", cfg!(feature = "metal")),
            (DeviceKind::Vulkan, "Vulkan", "`vulkan` feature", cfg!(feature = "vulkan")),
        ] {
            let q8 = load(Arch::Graphon, Weights::Q8, device);
            let graphlet = load(Arch::Graphlet, Weights::Float, device);
            if built {
                assert!(q8.contains(&format!("{name} takes f32")), "{q8}");
                assert!(graphlet.contains("Graphlet export"), "{graphlet}");
            } else {
                assert!(q8.contains(feature) && graphlet.contains(feature), "{q8} {graphlet}");
            }
        }
        // `Auto` never refuses: it goes on to read the export.
        for arch in [Arch::Graphon, Arch::Graphlet] {
            let error = load(arch, Weights::Q8, DeviceKind::Auto);
            assert!(error.contains("reading missing"), "{error}");
        }
    }

    #[cfg(not(feature = "audio"))]
    #[test]
    fn another_rate_needs_the_audio_feature() {
        let opts = SessionOptions { sample_rate: Some(16000), ..Default::default() };
        let error = opts.input_rate(24000).unwrap_err().to_string();
        assert!(error.contains("`audio` feature"), "{error}");
        assert_eq!(opts.input_rate(16000).unwrap(), 16000);
    }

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
