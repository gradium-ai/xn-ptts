//! Speech to text: a Graphon or Graphlet export behind `graphon::transcriber`, on the CPU, on one
//! thread or, in the `threads` build, on several. `phonon-tts`'s `GraphonSTT` runs it in a
//! worker and handles the downloads.

use graphon::checkpoint::{InMemory, Weights};
use graphon::transcriber::{Event, Session, SessionOptions};
use wasm_bindgen::prelude::*;

use crate::js_err;

/// `"q8"` or `"f32"`, as both transcribers take it.
pub(crate) fn weights_format(quant: &str) -> std::result::Result<Weights, JsError> {
    match quant {
        "q8" => Ok(Weights::Q8),
        "f32" => Ok(Weights::Float),
        other => Err(JsError::new(&format!("unsupported quantization '{other}'"))),
    }
}

/// What a page asks of a loaded model, the same on the CPU and on WebGPU.
macro_rules! info_methods {
    ($transcriber:ty) => {
        #[wasm_bindgen]
        impl $transcriber {
            /// The rate of the audio the model reads, in Hz. Sessions take any rate and resample
            /// it.
            pub fn sample_rate(&self) -> usize {
                self.inner.info().sample_rate
            }

            /// Seconds the words run behind the audio.
            pub fn delay(&self) -> f64 {
                self.inner.info().delay_s()
            }

            /// The windows of the end-of-turn heads, in seconds; empty for a model without them.
            pub fn inactivity_windows(&self) -> Vec<f32> {
                self.inner.info().vad_windows.clone()
            }
        }
    };
}
#[cfg(feature = "webgpu")]
pub(crate) use info_methods;

/// A loaded speech-to-text model.
#[wasm_bindgen]
pub struct Transcriber {
    inner: graphon::transcriber::Transcriber,
}

info_methods!(Transcriber);

#[wasm_bindgen]
impl Transcriber {
    /// Loads an export from its files: `config_json`, `tokenizer_json`, and the weights, each a
    /// safetensors or a GGUF file. `encoder` is a Graphon's encoder (`gemimi`); a Graphlet has
    /// none. `quant` is `"q8"`, which quantizes float weights at load, or `"f32"`.
    pub fn load(
        config_json: Vec<u8>,
        tokenizer_json: Vec<u8>,
        weights: Vec<u8>,
        encoder: Option<Vec<u8>>,
        quant: &str,
    ) -> std::result::Result<Transcriber, JsError> {
        let quant = weights_format(quant)?;
        let files = InMemory { config: config_json, tokenizer: tokenizer_json, weights, encoder };
        let inner =
            graphon::transcriber::Transcriber::load_in_memory(files, quant).map_err(js_err)?;
        Ok(Transcriber { inner })
    }

    /// Starts a stream of audio at `sample_rate` Hz.
    pub fn session(&self, sample_rate: usize) -> std::result::Result<TranscriberSession, JsError> {
        let options =
            SessionOptions { sample_rate: Some(sample_rate), ..SessionOptions::default() };
        let session = self.inner.session(&options).map_err(js_err)?;
        Ok(TranscriberSession { session })
    }
}

/// One stream of audio on a [`Transcriber`].
#[wasm_bindgen]
pub struct TranscriberSession {
    session: Session,
}

#[wasm_bindgen]
impl TranscriberSession {
    /// Feeds mono samples in [-1, 1] at the session's rate, in pieces of any length. Returns the
    /// words the model finished writing, each `{ text, start, end }` in seconds of that audio.
    pub fn push(&mut self, pcm: &[f32]) -> std::result::Result<js_sys::Array, JsError> {
        let words = js_sys::Array::new();
        self.session.push(pcm, &mut |event| collect(&words, event)).map_err(js_err)?;
        Ok(words)
    }

    /// Brings out the last words of the audio pushed so far, by running the model's delay on
    /// silence. The session carries on after it.
    pub fn flush(&mut self) -> std::result::Result<js_sys::Array, JsError> {
        let words = js_sys::Array::new();
        self.session.flush(&mut |event| collect(&words, event)).map_err(js_err)?;
        Ok(words)
    }

    /// The probability that the speaker stays silent for each of the model's windows, after the
    /// last step; empty before the first step and for a model without end-of-turn heads.
    pub fn inactivity(&self) -> Vec<f32> {
        self.session.inactivity().iter().map(|&(_, p)| p).collect()
    }
}

/// A word event as `{ text, start, end }`; steps are dropped.
pub(crate) fn collect(words: &js_sys::Array, event: Event) {
    if let Event::Word { text, start_s, stop_s } = event {
        let word = js_sys::Object::new();
        let set = |key: &str, value: JsValue| js_sys::Reflect::set(&word, &key.into(), &value);
        // `Reflect.set` on a fresh plain object cannot fail.
        let _ = set("text", text.into());
        let _ = set("start", start_s.into());
        let _ = set("end", stop_s.into());
        words.push(&word);
    }
}
