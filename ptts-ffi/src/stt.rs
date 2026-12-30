//! Speech to text through the C interface: Graphon or Graphlet, on the CPU on every platform, and
//! Graphon through Core ML on Apple.
//!
//! `ptts_stt_new` loads an export folder, or a Core ML bundle; it is the expensive call. Each
//! `ptts_stt_session_new` on it is one stream of audio: `ptts_stt_push` takes the audio as it
//! arrives and passes each word the model finishes to a callback, and `ptts_stt_flush` brings
//! out the last ones. The pipeline is `graphon::transcriber`, as in the servers and in Python.
//!
//! The model is shared: sessions on one model can run on different threads, each session from
//! one thread at a time. So errors are kept per thread, not per handle: `ptts_stt_last_error`.

use crate::{c_string, guarded, nul_separated};
use graphon::checkpoint::{Checkpoint, Weights};
use graphon::transcriber::{Event, Session, SessionOptions, Transcriber};
use ptts::synth::DeviceKind;
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;

/// A loaded speech-to-text model.
pub struct PttsStt {
    transcriber: Transcriber,
    /// The languages as NUL-separated bytes, so `ptts_stt_languages` can hand out a borrowed
    /// pointer.
    language_blob: Vec<u8>,
}

/// One stream of audio on a [`PttsStt`]. It keeps the model alive.
pub struct PttsSttSession {
    session: Session,
    /// The last step's end-of-turn probabilities, one per window of the model.
    inactivity: Vec<f32>,
}

/// Called with each word (sometimes a few short ones) the model finishes, on the thread that
/// called `ptts_stt_push` or `ptts_stt_flush`: its text, borrowed for the call, and about where
/// it starts and ends in the audio pushed so far, in seconds.
pub type PttsWordFn = extern "C" fn(*const c_char, f64, f64, *mut c_void);

thread_local! {
    /// The last failure of a `ptts_stt_` call on this thread.
    // Clippy asks for a `const` initializer on Android, where it already is one.
    #[cfg_attr(target_os = "android", allow(clippy::missing_const_for_thread_local))]
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_error(e: &str) {
    LAST_ERROR.with(|l| *l.borrow_mut() = Some(c_string(e)));
}

impl PttsStt {
    fn new(transcriber: Transcriber) -> Self {
        Self { language_blob: nul_separated(&transcriber.info().languages()), transcriber }
    }

    /// The export in `dir`, its linears as q8_0, on the CPU; or, on Apple, the Core ML bundle.
    fn open(dir: &Path) -> Result<Self, String> {
        // Only a bundle has this file.
        if let Ok(json) = std::fs::read(dir.join("bundle.json")) {
            let meta: serde_json::Value =
                serde_json::from_slice(&json).map_err(|e| format!("bundle.json: {e}"))?;
            if meta["model"] != "graphon" {
                return Err(format!("{} is not a speech-to-text bundle", dir.display()));
            }
            #[cfg(target_vendor = "apple")]
            return crate::stt_coreml::open(dir).map(Self::new);
            #[cfg(not(target_vendor = "apple"))]
            return Err(format!(
                "{} is a Core ML bundle, which only runs on Apple platforms: use the export it \
                 was made from",
                dir.display()
            ));
        }
        let checkpoint = Checkpoint::open(dir, Weights::Q8).map_err(|e| e.to_string())?;
        let transcriber = Transcriber::load(&checkpoint, Weights::Q8, DeviceKind::Cpu)
            .map_err(|e| e.to_string())?;
        Ok(Self::new(transcriber))
    }

    /// A session for audio at `sample_rate` Hz, the model's own for 0.
    fn session(&self, sample_rate: u32) -> Result<PttsSttSession, String> {
        let sample_rate = (sample_rate > 0).then_some(sample_rate as usize);
        let options = SessionOptions { sample_rate, ..SessionOptions::default() };
        let session = self.transcriber.session(&options).map_err(|e| e.to_string())?;
        Ok(PttsSttSession { session, inactivity: vec![] })
    }
}

impl PttsSttSession {
    /// Run `pcm`, and the flush after it when `flush`, passing each word to `word`.
    fn run(
        &mut self,
        pcm: &[f32],
        flush: bool,
        word: &mut dyn FnMut(&str, f64, f64),
    ) -> Result<(), String> {
        let mut emit = |event: Event| {
            if let Event::Word { text, start_s, stop_s } = event {
                word(&text, start_s, stop_s)
            }
        };
        self.session.push(pcm, &mut emit).map_err(|e| e.to_string())?;
        if flush {
            self.session.flush(&mut emit).map_err(|e| e.to_string())?;
        }
        // Kept as bare floats, which `ptts_stt_inactivity` hands out.
        self.inactivity = self.session.inactivity().iter().map(|&(_, p)| p).collect();
        Ok(())
    }
}

/// Copy up to `capacity` of `values` to `out`, and return how many there are.
///
/// # Safety
/// `out` must be writable for `capacity` floats, or `capacity` zero.
unsafe fn copy_out(values: &[f32], out: *mut f32, capacity: usize) -> usize {
    let n = values.len().min(capacity);
    if n > 0 {
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), out, n) };
    }
    values.len()
}

/// Load the speech-to-text export in `dir`: a Graphon or Graphlet folder, as the other
/// frontends read it. It runs on the CPU on every platform, its transformers' linears as
/// q8_0, read from the folder's q8_0 GGUF files when it has them and quantized at load
/// otherwise. Null on failure; then `ptts_stt_last_error` says why.
///
/// On Apple `dir` can also be a Core ML bundle that `export_graphon` wrote from a Graphon
/// export. Core ML can use the CPU and Neural Engine. The first load compiles its graphs into `dir`,
/// which must be writable.
///
/// # Safety
/// `dir` must be NUL-terminated UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ptts_stt_new(dir: *const c_char) -> *mut PttsStt {
    let dir = unsafe { CStr::from_ptr(dir) }.to_string_lossy().to_string();
    match guarded(|| PttsStt::open(Path::new(&dir))) {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// The rate of the audio the model reads, in Hz. A session takes audio at any rate and
/// resamples it; this one needs no resampling.
///
/// # Safety
/// `h` must come from `ptts_stt_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ptts_stt_sample_rate(h: *const PttsStt) -> u32 {
    unsafe { (*h).transcriber.info().sample_rate as u32 }
}

/// Seconds the text runs behind the audio.
///
/// # Safety
/// `h` must come from `ptts_stt_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ptts_stt_delay(h: *const PttsStt) -> f64 {
    unsafe { (*h).transcriber.info().delay_s() }
}

/// The languages the export was made for, as one NUL-separated block ending in a second NUL;
/// empty when the export does not say. Borrowed.
///
/// # Safety
/// `h` must come from `ptts_stt_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ptts_stt_languages(h: *const PttsStt) -> *const c_char {
    unsafe { (*h).language_blob.as_ptr() as *const c_char }
}

/// The windows of the model's end-of-turn heads, in seconds: up to `capacity` of them are
/// written to `windows_s`, and their number is returned, 0 for a model without the heads.
///
/// # Safety
/// `h` must come from `ptts_stt_new`; `windows_s` must be writable for `capacity` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ptts_stt_inactivity_windows(
    h: *const PttsStt,
    windows_s: *mut f32,
    capacity: usize,
) -> usize {
    unsafe { copy_out(&(*h).transcriber.info().vad_windows, windows_s, capacity) }
}

/// Start a stream of audio at `sample_rate` Hz, or at the model's own rate for 0. Any number
/// of sessions can run on one model, and a session keeps its model alive. Null on failure;
/// see `ptts_stt_last_error`.
///
/// # Safety
/// `h` must come from `ptts_stt_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ptts_stt_session_new(
    h: *const PttsStt,
    sample_rate: u32,
) -> *mut PttsSttSession {
    let h = unsafe { &*h };
    match guarded(|| h.session(sample_rate)) {
        Ok(s) => Box::into_raw(Box::new(s)),
        Err(e) => {
            set_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Feed `n` mono samples in [-1, 1], in pieces of any length, calling `cb(text, start_s, end_s,
/// user)` with each word the model finishes. Words run `ptts_stt_delay` behind the audio.
/// Returns false on failure; see `ptts_stt_last_error`.
///
/// # Safety
/// `s` must come from `ptts_stt_session_new`; `pcm` must be readable for `n` floats; `cb` must
/// be valid for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ptts_stt_push(
    s: *mut PttsSttSession,
    pcm: *const f32,
    n: usize,
    cb: PttsWordFn,
    user: *mut c_void,
) -> bool {
    // An empty piece may come with any pointer, a null one included.
    let pcm = if n == 0 { &[] } else { unsafe { std::slice::from_raw_parts(pcm, n) } };
    unsafe { run(s, pcm, false, cb, user) }
}

/// Bring out the last words of the audio pushed so far, by running the model's delay on
/// silence. The session carries on after it: a flush ends a turn, not the session. Returns
/// false on failure; see `ptts_stt_last_error`.
///
/// # Safety
/// `s` must come from `ptts_stt_session_new`; `cb` must be valid for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ptts_stt_flush(
    s: *mut PttsSttSession,
    cb: PttsWordFn,
    user: *mut c_void,
) -> bool {
    unsafe { run(s, &[], true, cb, user) }
}

/// # Safety
/// As `ptts_stt_push`.
unsafe fn run(
    s: *mut PttsSttSession,
    pcm: &[f32],
    flush: bool,
    cb: PttsWordFn,
    user: *mut c_void,
) -> bool {
    let s = unsafe { &mut *s };
    let mut word =
        |text: &str, start_s: f64, end_s: f64| cb(c_string(text).as_ptr(), start_s, end_s, user);
    match guarded(|| s.run(pcm, flush, &mut word)) {
        Ok(()) => true,
        Err(e) => {
            set_error(&e);
            false
        }
    }
}

/// The probability that the speaker stays silent for each of the model's windows, after the
/// last step of the audio pushed so far: up to `capacity` of them are written to
/// `probabilities`, in the order of `ptts_stt_inactivity_windows`, and their number is
/// returned. 0 before the first step and for a model without end-of-turn heads.
///
/// # Safety
/// `s` must come from `ptts_stt_session_new`; `probabilities` must be writable for `capacity`
/// floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ptts_stt_inactivity(
    s: *const PttsSttSession,
    probabilities: *mut f32,
    capacity: usize,
) -> usize {
    unsafe { copy_out(&(*s).inactivity, probabilities, capacity) }
}

/// Why the last `ptts_stt_` call on this thread failed. Borrowed until the next failing call on
/// this thread; null when none has failed.
#[unsafe(no_mangle)]
pub extern "C" fn ptts_stt_last_error() -> *const c_char {
    LAST_ERROR.with(|l| l.borrow().as_ref().map_or(std::ptr::null(), |c| c.as_ptr()))
}

/// # Safety
/// `s` must come from `ptts_stt_session_new` and must not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ptts_stt_session_free(s: *mut PttsSttSession) {
    if !s.is_null() {
        drop(unsafe { Box::from_raw(s) });
    }
}

/// Free the model. Sessions started on it stay valid until they are freed.
///
/// # Safety
/// `h` must come from `ptts_stt_new` and must not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ptts_stt_free(h: *mut PttsStt) {
    if !h.is_null() {
        drop(unsafe { Box::from_raw(h) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use graphon::transcriber::{Model, ModelInfo, ModelStream, StepOut};
    use std::collections::{HashMap, VecDeque};
    use std::sync::Arc;

    const SAMPLE_RATE: usize = 24000;
    const FRAME_SIZE: usize = 1920;
    const DELAY: u64 = 2;
    const PAD: u32 = 3;
    const MARK: u32 = 0;

    /// A fake model: a frame whose samples are all `token / 1000` stands for that token, 0.999
    /// for the word marker and silence for padding, and each frame's token comes out `DELAY`
    /// steps later.
    struct Echo(ModelInfo);

    struct EchoStream(VecDeque<u32>);

    impl Model for Echo {
        fn info(&self) -> &ModelInfo {
            &self.0
        }

        fn stream(&self) -> xn::Result<Box<dyn ModelStream>> {
            Ok(Box::new(EchoStream(std::iter::repeat_n(PAD, DELAY as usize).collect())))
        }

        fn decode(&self, tokens: &[u32]) -> xn::Result<String> {
            Ok(tokens.iter().map(|t| format!(" w{t}")).collect())
        }
    }

    impl ModelStream for EchoStream {
        fn push(&mut self, frame: &[f32]) -> xn::Result<Vec<StepOut>> {
            let token = match (frame[frame.len() / 2] * 1000.0).round() as u32 {
                0 => PAD,
                999 => MARK,
                t => t,
            };
            self.0.push_back(token);
            let silent = if token == PAD { 1.0 } else { 0.0 };
            let token = self.0.pop_front().unwrap();
            Ok(vec![StepOut { token, inactivity: vec![silent, silent / 2.0] }])
        }
    }

    fn model() -> *mut PttsStt {
        let info = ModelInfo {
            sample_rate: SAMPLE_RATE,
            frame_size: FRAME_SIZE,
            delay_steps: DELAY,
            flush_steps: DELAY + 1,
            vad_windows: vec![0.5, 2.0],
            padding_id: PAD,
            end_of_padding_id: MARK,
            conditions: HashMap::from([("lang".to_string(), "en, fr".to_string())]),
        };
        Box::into_raw(Box::new(PttsStt::new(Transcriber::from_model(Arc::new(Echo(info))))))
    }

    /// One frame of samples at `rate` for each token.
    fn audio(tokens: &[u32], rate: usize) -> Vec<f32> {
        let frame = FRAME_SIZE * rate / SAMPLE_RATE;
        tokens.iter().flat_map(|&t| vec![t as f32 / 1000.0; frame]).collect()
    }

    type Words = Vec<(String, f64, f64)>;

    extern "C" fn collect(text: *const c_char, start_s: f64, end_s: f64, user: *mut c_void) {
        let words = unsafe { &mut *(user as *mut Words) };
        let text = unsafe { CStr::from_ptr(text) }.to_str().unwrap().to_string();
        words.push((text, start_s, end_s));
    }

    fn floats(read: impl Fn(*mut f32, usize) -> usize) -> Vec<f32> {
        let mut out = vec![0f32; 8];
        let n = read(out.as_mut_ptr(), out.len());
        out.truncate(n);
        out
    }

    #[test]
    fn the_model_describes_itself() {
        let h = model();
        unsafe {
            assert_eq!(ptts_stt_sample_rate(h), SAMPLE_RATE as u32);
            assert_eq!(ptts_stt_delay(h), 0.16);
            // Two names, each ending in a NUL, and a NUL to end the block.
            let languages = ptts_stt_languages(h);
            assert_eq!(CStr::from_ptr(languages), c"en");
            assert_eq!(CStr::from_ptr(languages.add(3)), c"fr");
            assert_eq!(*languages.add(6), 0);
            assert_eq!(floats(|out, n| ptts_stt_inactivity_windows(h, out, n)), [0.5, 2.0]);
            // A buffer that is too small is filled, and told how many there are.
            let mut one = [0f32; 1];
            assert_eq!(ptts_stt_inactivity_windows(h, one.as_mut_ptr(), 1), 2);
            assert_eq!(one, [0.5]);
            assert_eq!(ptts_stt_inactivity_windows(h, std::ptr::null_mut(), 0), 2);
            ptts_stt_free(h);
        }
    }

    #[test]
    fn words_come_out_with_their_times_and_the_last_at_the_flush() {
        let h = model();
        let mut words = Words::new();
        let user = &mut words as *mut Words as *mut c_void;
        unsafe {
            let s = ptts_stt_session_new(h, 0);
            assert_eq!(floats(|out, n| ptts_stt_inactivity(s, out, n)), [0f32; 0]);
            // Freed here: the session keeps the model alive.
            ptts_stt_free(h);
            // Two words, the second still open when the audio ends.
            let pcm = audio(&[PAD, 999, 7, PAD, 999, 8, 9], SAMPLE_RATE);
            // The final push completes a split frame and carries several whole ones.
            let (head, tail) = pcm.split_at(3 * FRAME_SIZE + 1);
            for piece in head.chunks(1000).chain([tail]) {
                assert!(ptts_stt_push(s, piece.as_ptr(), piece.len(), collect, user));
            }
            assert!(ptts_stt_push(s, std::ptr::null(), 0, collect, user));
            assert_eq!(words.iter().map(|w| w.0.as_str()).collect::<Vec<_>>(), ["w7"]);
            // The last frame was speech.
            assert_eq!(floats(|out, n| ptts_stt_inactivity(s, out, n)), [0.0, 0.0]);
            assert!(ptts_stt_flush(s, collect, user));
            assert_eq!(words.iter().map(|w| w.0.as_str()).collect::<Vec<_>>(), ["w7", "w8 w9"]);
            let frame = FRAME_SIZE as f64 / SAMPLE_RATE as f64;
            assert_eq!((words[0].1, words[1].1), (frame, 4.0 * frame));
            assert!(words.iter().all(|w| w.1 <= w.2 && w.2 <= 7.0 * frame));
            // The session carries on after a flush.
            let pcm = audio(&[999, 5, PAD, PAD, PAD], SAMPLE_RATE);
            assert!(ptts_stt_push(s, pcm.as_ptr(), pcm.len(), collect, user));
            assert_eq!(words.last().unwrap().0, "w5");
            assert_eq!(floats(|out, n| ptts_stt_inactivity(s, out, n)), [1.0, 0.5]);
            ptts_stt_session_free(s);
        }
    }

    #[test]
    fn audio_at_another_rate_is_resampled() {
        let h = model();
        let mut words = Words::new();
        let user = &mut words as *mut Words as *mut c_void;
        unsafe {
            let s = ptts_stt_session_new(h, 48000);
            // Each token for three frames, so the resampler's edges fall off the frame read.
            let tokens = [PAD, PAD, PAD, 999, 999, 999, 7, 7, 7, PAD, PAD, PAD];
            let pcm = audio(&tokens, 48000);
            for piece in pcm.chunks(777) {
                assert!(ptts_stt_push(s, piece.as_ptr(), piece.len(), collect, user));
            }
            assert!(ptts_stt_flush(s, collect, user));
            assert!(words.iter().any(|w| w.0.contains("w7")), "{words:?}");
            // Times are in the caller's audio, whatever its rate.
            assert!(words.iter().all(|w| w.2 <= 12.0 * 0.08 + 1e-9), "{words:?}");
            ptts_stt_session_free(s);
            ptts_stt_free(h);
        }
    }

    /// Phonon's bundles have a `bundle.json` too; and off Apple no bundle runs.
    #[test]
    fn a_bundle_that_cannot_run_is_refused_with_its_reason() {
        let dir = std::env::temp_dir().join(format!("ptts-ffi-bundle-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let error = |json: &str| {
            std::fs::write(dir.join("bundle.json"), json).unwrap();
            PttsStt::open(&dir).err().unwrap()
        };
        assert!(error(r#"{"ctx": 512}"#).contains("not a speech-to-text bundle"));
        let graphon = error(r#"{"model": "graphon"}"#);
        if cfg!(target_vendor = "apple") {
            assert!(graphon.contains("tokenizer.json"), "{graphon}");
        } else {
            assert!(graphon.contains("only runs on Apple"), "{graphon}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_folder_that_is_not_an_export_is_refused_with_its_reason() {
        let dir = c"no-such-export";
        unsafe {
            assert!(ptts_stt_new(dir.as_ptr()).is_null());
            let error = CStr::from_ptr(ptts_stt_last_error()).to_str().unwrap();
            assert!(error.contains("no-such-export"), "{error}");
        }
    }
}
