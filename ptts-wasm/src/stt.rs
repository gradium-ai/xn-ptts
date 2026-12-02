//! Speech to text: a Graphon or Graphlet export behind `graphon::transcriber`, on the CPU, on one
//! thread or, in the `threads` build, on several. `phonon-tts`'s `GraphonSTT` runs it in a
//! worker and handles the downloads.

use graphon::checkpoint::{InMemory, Weights};
use graphon::transcriber::{Event, Session, SessionOptions};
use wasm_bindgen::prelude::*;

use crate::js_err;

/// A loaded speech-to-text model.
#[wasm_bindgen]
pub struct Transcriber {
    inner: graphon::transcriber::Transcriber,
}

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
        let quant = match quant {
            "q8" => Weights::Q8,
            "f32" => Weights::Float,
            other => return Err(JsError::new(&format!("unsupported quantization '{other}'"))),
        };
        let files = InMemory { config: config_json, tokenizer: tokenizer_json, weights, encoder };
        let inner =
            graphon::transcriber::Transcriber::load_in_memory(files, quant).map_err(js_err)?;
        Ok(Transcriber { inner })
    }

    /// The rate of the audio the model reads, in Hz. Sessions take any rate and resample it.
    pub fn sample_rate(&self) -> usize {
        self.inner.info().sample_rate
    }

    /// Seconds the words run behind the audio.
    pub fn delay(&self) -> f64 {
        let info = self.inner.info();
        (info.delay_steps * info.frame_size as u64) as f64 / info.sample_rate as f64
    }

    /// The languages the export was made for; empty when it does not say.
    pub fn languages(&self) -> Vec<String> {
        let lang = self.inner.info().conditions.get("lang");
        lang.map(|l| l.split(',').map(|l| l.trim().to_string()).collect()).unwrap_or_default()
    }

    /// The windows of the end-of-turn heads, in seconds; empty for a model without them.
    pub fn inactivity_windows(&self) -> Vec<f32> {
        self.inner.info().vad_windows.clone()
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

    /// Seconds of audio pushed so far.
    pub fn duration(&self) -> f64 {
        self.session.duration_s()
    }
}

/// A word event as `{ text, start, end }`; steps are dropped.
fn collect(words: &js_sys::Array, event: Event) {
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
