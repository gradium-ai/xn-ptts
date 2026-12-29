//! Graphon on xn's WebGPU backend, which the browser build runs on. A browser hands back a GPU's
//! results only through its event loop, so a step records everything it computes, the encoder, the
//! trunk and the voice activity heads, and awaits one read back at its end.
//!
//! Loading must not read a weight back either. [`Q8`] refuses, by name, a linear xn would have to
//! quantize from the device.

use crate::checkpoint::{InMemory, Weights, weights_from_bytes};
use crate::config::Config;
use crate::tokenizer::Pieces;
use crate::transcriber::{Loaded, Model, ModelStream, StepOut, Steps, StepsFuture};
use crate::transcriber::{graphon_info, ready};
use crate::{Arch, Graphon, Stream, vad};
use std::borrow::Borrow;
use std::sync::Arc;
use xn::nn::{Linear, var_builder::Path};
use xn::quantized::GgmlDType;
use xn::webgpu_backend::quantization::{Q8F32, Q8Linear};
use xn::{BackendQ, Result, Tensor, Unquantized, WebGpuDevice};

/// q8_0 linears whose weights go from the file's blocks to the GPU.
#[derive(Clone)]
struct Q8;

impl BackendQ for Q8 {
    type T = f32;
    type B = WebGpuDevice;
    type LinearQ = Q8Linear;

    fn linear_load<V: Borrow<Path<WebGpuDevice>>>(
        vb: V,
        in_features: usize,
        out_features: usize,
    ) -> Result<Q8Linear> {
        let vb = vb.borrow();
        match vb.qtensor("weight")? {
            Some(t) if t.dtype() == GgmlDType::Q8_0 => {
                Q8F32::linear_load(vb, in_features, out_features)
            }
            _ => {
                xn::bail!("q8 on WebGPU needs q8_0 weights in a GGUF file: {} is not", vb.prefix())
            }
        }
    }

    /// Reached only by a feed-forward layer the file does not store padded, so not as q8_0.
    fn from_linear(_: Linear<f32, WebGpuDevice>) -> Result<Q8Linear> {
        xn::bail!("q8 on WebGPU needs the GGUF files graphon's `quantize` writes")
    }
}

pub(crate) fn load(
    files: InMemory,
    weights: Weights,
    device: WebGpuDevice,
) -> Result<Arc<dyn Model>> {
    match weights {
        Weights::Float => load_q::<Unquantized<f32, WebGpuDevice>>(files, device),
        Weights::Q8 => load_q::<Q8>(files, device),
    }
}

fn load_q<Q: BackendQ<T = f32, B = WebGpuDevice>>(
    files: InMemory,
    device: WebGpuDevice,
) -> Result<Arc<dyn Model>> {
    let InMemory { config, tokenizer, weights, encoder } = files;
    if Arch::from_config(&config)? != Arch::Graphon {
        xn::bail!("only Graphon runs on WebGPU: a Graphlet runs on the CPU")
    }
    let Some(encoder) = encoder else {
        xn::bail!("a Graphon export needs its encoder's weights too, gemimi")
    };
    let pieces = Pieces::from_bytes(&tokenizer)?;
    let config = Config::from_bytes(&config)?;
    let read = |bytes, device: &WebGpuDevice| weights_from_bytes(bytes, device);
    let model = Arc::new(Graphon::<Q>::load_weights(config, weights, encoder, device, read)?);
    let info = graphon_info(&model);
    Ok(Arc::new(Loaded { stream: move || model.stream().map(OnGpu), pieces, info }))
}

/// A stream whose steps await the GPU.
struct OnGpu<Q: BackendQ<T = f32, B = WebGpuDevice>>(Stream<Q, Q>);

impl<Q: BackendQ<T = f32, B = WebGpuDevice>> OnGpu<Q> {
    async fn step(&mut self, frame: &[f32]) -> Result<StepOut> {
        let Stream { model, gemimi, trunk, .. } = &mut self.0;
        let pcm = Tensor::from_vec(frame.to_vec(), (1, 1, frame.len()), &model.device)?;
        let latent = model.gemimi.step(&pcm, gemimi)?;
        let mut out = model.trunk.logits(&latent, trunk)?;
        if let Some(vad) = &model.vad {
            out = Tensor::cat(&[&out, &vad.probs(trunk.taps())?], 2)?;
        }
        let out = model.device.tensor_to_vec(&out).await?;
        let (logits, probs) = out.split_at(model.config.text.card);
        Ok(StepOut { token: trunk.choose(logits), inactivity: vad::no_speech(probs) })
    }
}

impl<Q: BackendQ<T = f32, B = WebGpuDevice>> ModelStream for Steps<OnGpu<Q>> {
    fn push(&mut self, frame: &[f32]) -> Result<Vec<StepOut>> {
        ready(self.push_async(frame))
    }

    fn push_async<'a>(&'a mut self, frame: &'a [f32]) -> StepsFuture<'a> {
        Box::pin(async move { Ok(vec![self.0.step(frame).await?]) })
    }
}
