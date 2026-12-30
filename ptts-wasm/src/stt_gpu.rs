//! Graphon on WebGPU, in the `webgpu` build (`pkg/wasm-webgpu/`): the [`crate::stt`] API with
//! promises, since a browser gives a GPU's results only through its event loop.
//!
//! A call holds its session until its promise settles, and another on it meanwhile throws, so the
//! worker queues each session's calls.

use graphon::checkpoint::InMemory;
use graphon::transcriber::{Session, SessionOptions, Transcriber};
use wasm_bindgen::prelude::*;

use crate::js_err;
use crate::stt::{collect, info_methods, weights_format};

/// A Graphon loaded on the GPU.
#[wasm_bindgen]
pub struct GpuTranscriber {
    inner: Transcriber,
}

info_methods!(GpuTranscriber);

#[wasm_bindgen]
impl GpuTranscriber {
    /// As `Transcriber.load`, on the browser's high-performance adapter. `"q8"` needs the GGUF
    /// files graphon's `quantize` writes. Resolves once the GPU has the weights and has run a
    /// first step, which compiles the kernels.
    pub async fn load(
        config_json: Vec<u8>,
        tokenizer_json: Vec<u8>,
        weights: Vec<u8>,
        encoder: Option<Vec<u8>>,
        quant: String,
    ) -> std::result::Result<GpuTranscriber, JsError> {
        let quant = weights_format(&quant)?;
        let files = InMemory { config: config_json, tokenizer: tokenizer_json, weights, encoder };
        let device = xn::WebGpuDevice::new_async(0).await.map_err(js_err)?;
        let inner = Transcriber::load_webgpu(files, quant, device).map_err(js_err)?;
        // A session starts by running steps of silence.
        inner.session_async(&SessionOptions::default()).await.map_err(js_err)?;
        Ok(GpuTranscriber { inner })
    }

    /// Starts a stream of audio at `sample_rate` Hz.
    pub async fn session(
        &self,
        sample_rate: usize,
    ) -> std::result::Result<GpuTranscriberSession, JsError> {
        let options =
            SessionOptions { sample_rate: Some(sample_rate), ..SessionOptions::default() };
        let session = self.inner.session_async(&options).await.map_err(js_err)?;
        Ok(GpuTranscriberSession { session })
    }
}

/// One stream of audio on a [`GpuTranscriber`].
#[wasm_bindgen]
pub struct GpuTranscriberSession {
    session: Session,
}

#[wasm_bindgen]
impl GpuTranscriberSession {
    /// As `TranscriberSession.push`.
    pub async fn push(&mut self, pcm: Vec<f32>) -> std::result::Result<js_sys::Array, JsError> {
        let words = js_sys::Array::new();
        self.session.push_async(&pcm, &mut |e| collect(&words, e)).await.map_err(js_err)?;
        Ok(words)
    }

    /// As `TranscriberSession.flush`.
    pub async fn flush(&mut self) -> std::result::Result<js_sys::Array, JsError> {
        let words = js_sys::Array::new();
        self.session.flush_async(&mut |e| collect(&words, e)).await.map_err(js_err)?;
        Ok(words)
    }

    /// As `TranscriberSession.inactivity`.
    pub fn inactivity(&self) -> Vec<f32> {
        self.session.inactivity().iter().map(|&(_, p)| p).collect()
    }
}
