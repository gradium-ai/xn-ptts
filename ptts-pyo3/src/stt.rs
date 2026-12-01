//! Speech to text: Graphon and Graphlet behind `STT`.
//!
//! ```python
//! import ptts
//!
//! stt = ptts.STT("/path/to/export", quant="q8_0")
//! print(stt.transcribe("speech.wav"))
//! ```
//!
//! The pipeline is `graphon::transcriber`, as `TTS`'s is `ptts::synth::Synth`, so this file
//! translates too: locating an export, numpy in, words out, and the GIL released while the
//! model runs.

use crate::{IntoPy, poisoned, to_py_err};
use graphon::checkpoint::{Checkpoint, Weights};
use graphon::transcriber::{Event, Session, SessionOptions, Transcriber};
use numpy::PyReadonlyArray1;
use ptts::audio::Resampler;
use ptts::synth::DeviceKind;
use pyo3::exceptions as exc;
use pyo3::prelude::*;
use std::path::PathBuf;
use std::sync::Mutex;

/// Seconds of audio `transcribe` runs between two checks for Ctrl-C.
const PUSH_SECONDS: usize = 1;

/// A loaded speech-to-text model, Graphon or Graphlet.
#[pyclass(name = "STT", module = "ptts")]
pub struct Stt {
    inner: Transcriber,
    quant: &'static str,
}

#[pymethods]
impl Stt {
    /// `STT(model, device=None, quant=None)`
    ///
    /// `model` is a local export folder, or a Hugging Face repo as `"hf://owner/name"` or
    /// `"hf://owner/name@revision"`, downloaded and cached on first use.
    ///
    /// `quant` is `"f32"` (what `None` means) or `"q8_0"`, which reads the export's q8_0 GGUF
    /// files when it has them and quantizes at load otherwise. `device` is `"auto"` (what
    /// `None` means), `"cpu"` or `"cuda"`: Graphon runs on CUDA with f32 weights, and both
    /// models on the CPU otherwise.
    #[new]
    #[pyo3(signature = (model, device = None, quant = None))]
    fn new(
        py: Python<'_>,
        model: String,
        device: Option<&str>,
        quant: Option<&str>,
    ) -> PyResult<Self> {
        let device = match device {
            None => DeviceKind::Auto,
            Some(name) => name.parse::<DeviceKind>().py()?,
        };
        let (weights, quant) = match quant.map(|q| q.trim().to_lowercase()).as_deref() {
            None | Some("f32") => (Weights::Float, "f32"),
            Some("q8" | "q8_0") => (Weights::Q8, "q8_0"),
            Some(other) => {
                return Err(exc::PyValueError::new_err(format!(
                    "unsupported quantization '{other}' for speech to text; expected f32 or q8_0"
                )));
            }
        };
        // What can be refused without the export is, before anything is downloaded.
        if device == DeviceKind::Cuda {
            if !cfg!(feature = "cuda") {
                return Err(to_py_err(ptts::Error::Unsupported(
                    "this build has no CUDA: speech to text runs on the CPU".into(),
                )));
            }
            if weights == Weights::Q8 {
                return Err(to_py_err(ptts::Error::Unsupported(
                    "q8_0 weights run on the CPU; CUDA takes f32".into(),
                )));
            }
        }
        if ptts::hub::HubSource::parse(&model).py()?.is_none()
            && !std::path::Path::new(&model).is_dir()
        {
            return Err(exc::PyLookupError::new_err(format!(
                "no export folder at {model}; a Hugging Face repo is named hf://owner/name"
            )));
        }
        let (inner, arch) = py.detach(move || -> PyResult<_> {
            let checkpoint = Checkpoint::locate(&model, weights).py()?;
            Ok((Transcriber::load(&checkpoint, weights, device).py()?, checkpoint.arch))
        })?;
        // `Transcriber::load` falls back from a GPU that fails to start with a `tracing`
        // warning, which Python never sees.
        let wanted_cuda = cfg!(feature = "cuda")
            && device == DeviceKind::Auto
            && weights == Weights::Float
            && arch == graphon::Arch::Graphon;
        if wanted_cuda && inner.device_name() == "cpu" {
            let warning = c"cuda failed to start, running on the CPU instead; \
                            pass device=\"cuda\" to see why";
            PyErr::warn(py, &py.get_type::<exc::PyUserWarning>(), warning, 1)?;
        }
        Ok(Self { inner, quant })
    }

    /// Sample rate of the audio the model reads, in Hz. Audio at another rate is resampled.
    #[getter]
    fn sample_rate(&self) -> usize {
        self.inner.info().sample_rate
    }

    /// Device the model is running on, `"cpu"` or `"cuda"`.
    #[getter]
    fn device(&self) -> &'static str {
        self.inner.device_name()
    }

    /// Weight format loaded, `"f32"` or `"q8_0"`.
    #[getter]
    fn quant(&self) -> &'static str {
        self.quant
    }

    /// The languages the export was made for; empty when it does not say.
    #[getter]
    fn languages(&self) -> Vec<String> {
        let lang = self.inner.info().conditions.get("lang");
        lang.map(|l| l.split(',').map(|l| l.trim().to_string()).collect()).unwrap_or_default()
    }

    /// Seconds the text runs behind the audio.
    #[getter]
    fn delay(&self) -> f64 {
        let info = self.inner.info();
        (info.delay_steps * info.frame_size as u64) as f64 / info.sample_rate as f64
    }

    /// The windows of the end-of-turn heads, in seconds; empty for a model without them.
    #[getter]
    fn inactivity_windows(&self) -> Vec<f32> {
        self.inner.info().vad_windows.clone()
    }

    /// Transcribe a whole recording and return its text.
    ///
    /// `audio` is a path to an audio file, or a 1-D float32 array of mono samples in
    /// [-1, 1] at `sample_rate`, which is the model's own rate when left out.
    #[pyo3(signature = (audio, *, sample_rate = None))]
    fn transcribe(
        &self,
        py: Python<'_>,
        audio: &Bound<'_, PyAny>,
        sample_rate: Option<usize>,
    ) -> PyResult<String> {
        let (pcm, from) = if let Ok(array) = audio.extract::<PyReadonlyArray1<'_, f32>>() {
            let from = rate_of(sample_rate, self.inner.info().sample_rate)?;
            (array.as_array().iter().copied().collect::<Vec<f32>>(), from)
        } else if let Ok(path) = audio.extract::<PathBuf>() {
            if sample_rate.is_some() {
                return Err(exc::PyValueError::new_err(
                    "sample_rate is for an array: a file carries its own",
                ));
            }
            if !path.is_file() {
                return Err(exc::PyFileNotFoundError::new_err(format!(
                    "no audio file at {}",
                    path.display()
                )));
            }
            let (pcm, from) = py.detach(move || ptts::audio::decode_file(&path).py())?;
            (pcm, from as usize)
        } else {
            return Err(exc::PyTypeError::new_err(
                "audio must be a path to an audio file or a 1-D float32 array",
            ));
        };
        // A session of its own, so the text is what pushing the same audio live gives. In
        // pieces, so that Ctrl-C gets through a long recording.
        let mut live = self.live(py, from)?;
        let mut words = Vec::new();
        for piece in pcm.chunks(from * PUSH_SECONDS) {
            words.extend(py.detach(|| live.run(piece, false).py())?);
            py.check_signals()?;
        }
        words.extend(py.detach(|| live.run(&[], true).py())?);
        Ok(words.iter().map(|word| word.text.as_str()).collect::<Vec<_>>().join(" "))
    }

    /// Start a live transcription: push audio as it arrives, get each word as it is written.
    ///
    /// `sample_rate` is the rate of the audio that will be pushed, the model's own when left
    /// out. Any number of sessions can run on one model.
    #[pyo3(signature = (*, sample_rate = None))]
    fn session(&self, py: Python<'_>, sample_rate: Option<usize>) -> PyResult<SttSession> {
        let from = rate_of(sample_rate, self.inner.info().sample_rate)?;
        Ok(SttSession { inner: Mutex::new(self.live(py, from)?), sample_rate: from })
    }

    fn __repr__(&self) -> String {
        format!(
            "STT(device='{}', quant='{}', sample_rate={})",
            self.inner.device_name(),
            self.quant,
            self.inner.info().sample_rate
        )
    }
}

impl Stt {
    /// A new session for audio at `from` Hz.
    fn live(&self, py: Python<'_>, from: usize) -> PyResult<Live> {
        let transcriber = &self.inner;
        py.detach(|| {
            let rate = transcriber.info().sample_rate;
            // In 10 ms chunks, as the servers resample their streams.
            let resample = match from == rate {
                true => None,
                false => Some(Resampler::new(from, rate, from.div_ceil(100)).py()?),
            };
            let session = transcriber.session(&SessionOptions::default()).py()?;
            Ok(Live { session, resample, inactivity: vec![] })
        })
    }
}

/// The rate of the caller's audio: `sample_rate`, or the model's when it is not given.
fn rate_of(sample_rate: Option<usize>, model: usize) -> PyResult<usize> {
    match sample_rate {
        Some(0) => Err(exc::PyValueError::new_err("sample_rate must be positive")),
        Some(rate) => Ok(rate),
        None => Ok(model),
    }
}

/// A word (sometimes a few short ones) and about where it starts and ends in the audio, in
/// seconds.
#[pyclass(module = "ptts", frozen, get_all)]
pub struct Word {
    text: String,
    start: f64,
    end: f64,
}

#[pymethods]
impl Word {
    fn __repr__(&self) -> String {
        format!("Word(text={:?}, start={:.2}, end={:.2})", self.text, self.start, self.end)
    }
}

/// A session and what the caller's audio goes through on its way to it.
struct Live {
    session: Session,
    /// `None` when the audio comes at the model's rate.
    resample: Option<Resampler>,
    /// The last step's end-of-turn probabilities, as `(window_s, probability)`.
    inactivity: Vec<(f32, f32)>,
}

impl Live {
    /// Run `pcm`, and the flush after it when `flush`; the words that came out.
    fn run(&mut self, pcm: &[f32], flush: bool) -> xn::Result<Vec<Word>> {
        let Self { session, resample, inactivity } = self;
        let mut words = Vec::new();
        let mut emit = |event: Event| match event {
            Event::Word { text, start_s, stop_s } => {
                words.push(Word { text, start: start_s, end: stop_s })
            }
            // A step that ran with others in one call carries none: the last one has them.
            Event::Step { inactivity: step, .. } if !step.is_empty() => *inactivity = step,
            Event::Step { .. } => {}
        };
        match resample {
            Some(resample) => session.push(&resample.push(pcm)?, &mut emit)?,
            None => session.push(pcm, &mut emit)?,
        }
        if flush {
            if let Some(resample) = resample {
                session.push(&resample.flush()?, &mut emit)?;
            }
            session.flush(&mut emit)?;
        }
        Ok(words)
    }
}

/// A live transcription of one stream of audio.
#[pyclass(name = "STTSession", module = "ptts")]
pub struct SttSession {
    // A session is `Send` but not `Sync`, while `#[pyclass]` wants both; the mutex bridges
    // that, and keeps two threads from interleaving one stream's audio.
    inner: Mutex<Live>,
    sample_rate: usize,
}

#[pymethods]
impl SttSession {
    /// Sample rate of the audio `push` takes, in Hz.
    #[getter]
    fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    /// The probability that the speaker stays silent for each of the model's windows, as
    /// `(window_s, probability)` after the last step of audio; empty before the first step
    /// and for a model without end-of-turn heads.
    #[getter]
    fn inactivity(&self) -> PyResult<Vec<(f32, f32)>> {
        Ok(self.inner.lock().map_err(|_| poisoned())?.inactivity.clone())
    }

    /// Feed audio, in pieces of any length: a 1-D float32 array of mono samples in [-1, 1] at
    /// `sample_rate`. Returns the words the model finished writing, which run `STT.delay`
    /// behind the audio.
    fn push(&self, py: Python<'_>, pcm: PyReadonlyArray1<'_, f32>) -> PyResult<Vec<Word>> {
        let pcm: Vec<f32> = pcm.as_array().iter().copied().collect();
        self.run(py, pcm, false)
    }

    /// Bring out the last words of the audio pushed so far, by running the model's delay on
    /// silence. The session carries on after it: a flush ends a turn, not the session.
    fn flush(&self, py: Python<'_>) -> PyResult<Vec<Word>> {
        self.run(py, vec![], true)
    }
}

impl SttSession {
    /// The lock is taken inside `py.detach`, and released before the GIL is taken back.
    fn run(&self, py: Python<'_>, pcm: Vec<f32>, flush: bool) -> PyResult<Vec<Word>> {
        let inner = &self.inner;
        py.detach(move || inner.lock().map_err(|_| poisoned())?.run(&pcm, flush).py())
    }
}
