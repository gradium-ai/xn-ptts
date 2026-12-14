use std::any::Any;
use xn::nn::{InterleavedLinear, LayerNorm, Linear, var_builder::Path};
use xn::{Backend, CpuDevice, D, ModuleT, Result, Tensor, WithDTypeF};

/// A linear layer of the flow net, which runs on one row a frame, or one per branch with
/// guidance: every product reads a whole weight once. In f32 on the CPU the weight is kept in
/// xn's interleaved layout, which is read as one stream and stays bf16 when the checkpoint
/// stored it so. Any other dtype or backend keeps the plain layer.
enum FlowLinear<T: WithDTypeF, B: Backend> {
    Plain(Linear<T, B>),
    Interleaved(InterleavedLinear),
}

impl<T: WithDTypeF, B: Backend> FlowLinear<T, B> {
    fn load_b(vb: Path<B>, in_features: usize, out_features: usize) -> Result<Self> {
        // A checked downcast: it succeeds exactly when the layer is f32 on the CPU.
        let linear: Box<dyn Any> = Box::new(Linear::<T, B>::load_b(vb, in_features, out_features)?);
        match linear.downcast::<Linear<f32, CpuDevice>>() {
            Ok(linear) => Ok(Self::Interleaved(InterleavedLinear::new(*linear)?)),
            Err(linear) => match linear.downcast::<Linear<T, B>>() {
                Ok(linear) => Ok(Self::Plain(*linear)),
                Err(_) => xn::bail!("a linear layer changed its type"),
            },
        }
    }

    fn forward(&self, x: &Tensor<T, B>) -> Result<Tensor<T, B>> {
        let layer = match self {
            Self::Plain(layer) => return layer.forward(x),
            Self::Interleaved(layer) => layer,
        };
        let Some(x) = (x as &dyn Any).downcast_ref::<Tensor<f32, CpuDevice>>() else {
            xn::bail!("the flow net was loaded in f32 on the CPU and given another tensor")
        };
        let y: Box<dyn Any> = Box::new(layer.forward(x)?);
        match y.downcast::<Tensor<T, B>>() {
            Ok(y) => Ok(*y),
            Err(_) => {
                xn::bail!("the flow net was loaded in f32 on the CPU and given another tensor")
            }
        }
    }
}

fn modulate<T: WithDTypeF, B: Backend>(
    x: &Tensor<T, B>,
    shift: &Tensor<T, B>,
    scale: &Tensor<T, B>,
) -> Result<Tensor<T, B>> {
    let one_plus_scale = scale.add_scalar(T::from_f32(1.0))?;
    x.broadcast_mul(&one_plus_scale)?.broadcast_add(shift)
}

// ---- TimestepEmbedder ----

/// The RMS norm closing each time embedder, which has to match the training code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeRmsNorm {
    /// `x * a / sqrt(mean(x^2) + eps)`, uncentred, as audiocraft (every phonon model) computes
    /// it. Phonon exports set it in their config.
    Rms,
    /// `x * a / sqrt(var(x) + eps)`, the variance centred and unbiased, as pocket-tts computes it
    /// (`torch.var`). The default, so pocket-tts checkpoints load unchanged. Before the choice
    /// existed this crate computed this with `eps` scaled by `n / (n - 1)`, for every checkpoint.
    #[default]
    RmsVar,
}

pub struct TimestepEmbedder<T: WithDTypeF, B: Backend> {
    linear1: Linear<T, B>,
    linear2: Linear<T, B>,
    alpha: Tensor<T, B>,
    norm: TimeRmsNorm,
    freqs: Tensor<T, B>,
}

impl<T: WithDTypeF, B: Backend> TimestepEmbedder<T, B> {
    pub fn load(
        vb: &Path<B>,
        hidden_size: usize,
        frequency_embedding_size: usize,
        norm: TimeRmsNorm,
    ) -> Result<Self> {
        let mlp = vb.pp("mlp");
        let linear1 = Linear::load_b(mlp.pp("0"), frequency_embedding_size, hidden_size)?;
        let linear2 = Linear::load_b(mlp.pp("2"), hidden_size, hidden_size)?;

        let alpha = mlp.tensor("3.alpha", (hidden_size,))?;
        let freqs = vb.tensor("freqs", (frequency_embedding_size / 2,))?;
        Ok(Self { linear1, linear2, alpha, norm, freqs })
    }

    #[tracing::instrument(name = "ts-embedder", skip_all)]
    pub fn forward(&self, t: &Tensor<T, B>) -> Result<Tensor<T, B>> {
        // t: [..., 1] -> frequency embedding
        let args = t.broadcast_mul(&self.freqs)?;
        let cos = args.cos()?;
        let sin = args.sin()?;
        let embedding = Tensor::cat(&[&cos, &sin], D::Minus1)?;
        let mut x = self.linear1.forward(&embedding)?;
        x = x.silu()?;
        x = self.linear2.forward(&x)?;
        self.normalize(&x)
    }

    fn normalize(&self, x: &Tensor<T, B>) -> Result<Tensor<T, B>> {
        let eps = T::from_f32(1e-5);
        let last = x.rank() - 1;
        let n = x.dims()[last] as f32;
        match self.norm {
            TimeRmsNorm::Rms => {
                let ms = x.sqr()?.sum_keepdim(vec![last])?.scale(T::from_f32(1.0 / n))?;
                x.broadcast_mul(&ms.add_scalar(eps)?.rsqrt()?)?.broadcast_mul(&self.alpha)
            }
            TimeRmsNorm::RmsVar => {
                let mean = x.sum_keepdim(vec![last])?.scale(T::from_f32(1.0 / n))?;
                let var = x.broadcast_sub(&mean)?.sqr()?.sum_keepdim(vec![last])?;
                let inv = var.scale(T::from_f32(1.0 / (n - 1.0)))?.add_scalar(eps)?.rsqrt()?;
                x.broadcast_mul(&inv)?.broadcast_mul(&self.alpha)
            }
        }
    }
}

// ---- ResBlock ----

pub struct ResBlock<T: WithDTypeF, B: Backend> {
    in_ln: LayerNorm<T, B>,
    mlp_linear1: FlowLinear<T, B>,
    mlp_linear2: FlowLinear<T, B>,
    ada_ln_silu_linear: FlowLinear<T, B>,
}

impl<T: WithDTypeF, B: Backend> ResBlock<T, B> {
    pub fn load(vb: &Path<B>, channels: usize) -> Result<Self> {
        let in_ln = LayerNorm::load(vb.pp("in_ln"), channels, 1e-6)?;
        let mlp = vb.pp("mlp");
        let mlp_linear1 = FlowLinear::load_b(mlp.pp("0"), channels, channels)?;
        let mlp_linear2 = FlowLinear::load_b(mlp.pp("2"), channels, channels)?;
        let ada = vb.pp("adaLN_modulation");
        let ada_ln_silu_linear = FlowLinear::load_b(ada.pp("1"), channels, 3 * channels)?;
        Ok(Self { in_ln, mlp_linear1, mlp_linear2, ada_ln_silu_linear })
    }

    /// `y_act` is the conditioning after its SiLU, which every block shares.
    #[tracing::instrument(name = "resblock", skip_all)]
    pub fn forward(&self, x: &Tensor<T, B>, y_act: &Tensor<T, B>) -> Result<Tensor<T, B>> {
        let ada = self.ada_ln_silu_linear.forward(y_act)?;
        let channels = x.dim(xn::D::Minus1)?;
        let shift_mlp = ada.narrow(ada.rank() - 1, 0..channels)?.contiguous()?;
        let scale_mlp = ada.narrow(ada.rank() - 1, channels..2 * channels)?.contiguous()?;
        let gate_mlp = ada.narrow(ada.rank() - 1, 2 * channels..3 * channels)?.contiguous()?;

        // h = modulate(ln(x), shift, scale)
        let h = self.in_ln.forward(x)?;
        let h = modulate(&h, &shift_mlp, &scale_mlp)?;

        // MLP
        let h = self.mlp_linear1.forward(&h)?;
        let h = h.silu()?;
        let h = self.mlp_linear2.forward(&h)?;
        x.add(&gate_mlp.broadcast_mul(&h)?)
    }
}

// ---- FinalLayer ----

pub struct FinalLayer<T: WithDTypeF, B: Backend> {
    norm_final: LayerNorm<T, B>,
    linear: FlowLinear<T, B>,
    ada_ln_silu_linear: FlowLinear<T, B>,
}

impl<T: WithDTypeF, B: Backend> FinalLayer<T, B> {
    pub fn load(vb: &Path<B>, model_channels: usize, out_channels: usize) -> Result<Self> {
        let zeros = Tensor::zeros(model_channels, vb.device())?;
        let ones = zeros.add_scalar(T::from_f32(1.0))?;
        let norm_final = LayerNorm::new(ones, zeros, 1e-6)?;
        let linear = FlowLinear::load_b(vb.pp("linear"), model_channels, out_channels)?;
        let ada = vb.pp("adaLN_modulation");
        let ada_ln_silu_linear =
            FlowLinear::load_b(ada.pp("1"), model_channels, 2 * model_channels)?;
        Ok(Self { norm_final, linear, ada_ln_silu_linear })
    }

    /// `c_act` is the conditioning after its SiLU, as for [`ResBlock::forward`].
    pub fn forward(&self, x: &Tensor<T, B>, c_act: &Tensor<T, B>) -> Result<Tensor<T, B>> {
        let ada = self.ada_ln_silu_linear.forward(c_act)?;
        let model_channels = x.dim(D::Minus1)?;
        let shift = ada.narrow(D::Minus1, 0..model_channels)?.contiguous()?;
        let scale = ada.narrow(D::Minus1, model_channels..2 * model_channels)?.contiguous()?;
        let x = self.norm_final.forward(x)?;
        let x = modulate(&x, &shift, &scale)?;
        self.linear.forward(&x)
    }
}

// ---- SimpleMLPAdaLN ----

pub struct SimpleMLPAdaLN<T: WithDTypeF, B: Backend> {
    time_embeds: Vec<TimestepEmbedder<T, B>>,
    cond_embed: FlowLinear<T, B>,
    input_proj: FlowLinear<T, B>,
    res_blocks: Vec<ResBlock<T, B>>,
    final_layer: FinalLayer<T, B>,
    pub num_time_conds: usize,
}

impl<T: WithDTypeF, B: Backend> SimpleMLPAdaLN<T, B> {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        vb: &Path<B>,
        in_channels: usize,
        model_channels: usize,
        out_channels: usize,
        cond_channels: usize,
        num_res_blocks: usize,
        num_time_conds: usize,
        time_norm: TimeRmsNorm,
    ) -> Result<Self> {
        let mut time_embeds = Vec::new();
        for i in 0..num_time_conds {
            time_embeds.push(TimestepEmbedder::load(
                &vb.pp("time_embed").pp(i),
                model_channels,
                256,
                time_norm,
            )?);
        }

        let cond_embed = FlowLinear::load_b(vb.pp("cond_embed"), cond_channels, model_channels)?;
        let input_proj = FlowLinear::load_b(vb.pp("input_proj"), in_channels, model_channels)?;
        let mut res_blocks = Vec::new();
        for i in 0..num_res_blocks {
            res_blocks.push(ResBlock::load(&vb.pp("res_blocks").pp(i), model_channels)?);
        }
        let final_layer = FinalLayer::load(&vb.pp("final_layer"), model_channels, out_channels)?;
        Ok(Self { time_embeds, cond_embed, input_proj, res_blocks, final_layer, num_time_conds })
    }

    /// The time conditioning, from one time tensor per time embedding, e.g. the start and
    /// target times. It depends on nothing else, so a sampler that runs the same times every
    /// frame computes it once.
    pub fn time_embedding(&self, ts: &[&Tensor<T, B>]) -> Result<Tensor<T, B>> {
        let mut t_combined = self.time_embeds[0].forward(ts[0])?;
        for (embed, &t_input) in self.time_embeds[1..].iter().zip(ts[1..].iter()) {
            t_combined = t_combined.add(&embed.forward(t_input)?)?;
        }
        let scale = T::from_f32(1.0 / self.num_time_conds as f32);
        t_combined.scale(scale)
    }

    /// Forward pass.
    /// c: conditioning from AR transformer
    /// t_emb: [`Self::time_embedding`] of the step's times, one row or one per row of `c`, or
    /// `None` for a head without time conditions
    /// x: input tensor [N, C]
    #[tracing::instrument(name = "mlp-adaln", skip_all)]
    pub fn forward(
        &self,
        c: &Tensor<T, B>,
        t_emb: Option<&Tensor<T, B>>,
        x: &Tensor<T, B>,
    ) -> Result<Tensor<T, B>> {
        let mut x = self.input_proj.forward(x)?;
        let c = self.cond_embed.forward(c)?;
        // A head without time conditions (drifting, pointwise) is conditioned on `c` alone.
        let y = match t_emb {
            None => c,
            Some(t) if t.dims() == c.dims() => t.add(&c)?,
            Some(t) => t.broadcast_add(&c)?,
        };
        let y_act = y.silu()?;
        for block in &self.res_blocks {
            x = block.forward(&x, &y_act)?;
        }
        self.final_layer.forward(&x, &y_act)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xn::CpuDevice;

    /// A weight file with one linear layer, `[n, k]` and its bias, and the path into it.
    fn linear_file(name: &str, n: usize, k: usize) -> Path<CpuDevice> {
        let weight: Vec<f32> = (0..n * k).map(|i| ((i * 37 % 211) as f32 - 105.0) / 64.0).collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 / 8.0).collect();
        let tensors = std::collections::HashMap::from([
            ("weight", xn::TypedTensor::F32(Tensor::from_vec(weight, (n, k), &CpuDevice).unwrap())),
            ("bias", xn::TypedTensor::F32(Tensor::from_vec(bias, n, &CpuDevice).unwrap())),
        ]);
        let path = std::env::temp_dir().join(name);
        xn::safetensors::save_with_data_info(&tensors, None, &path).unwrap();
        xn::nn::VB::load(&[path], CpuDevice).unwrap().root()
    }

    #[test]
    fn flow_linear_is_interleaved_in_f32_on_the_cpu_and_agrees_with_the_plain_layer() {
        let (n, k) = (40, 24);
        let vb = linear_file("ptts-flow-linear.safetensors", n, k);
        let plain = Linear::<f32, CpuDevice>::load_b(vb.clone(), k, n).unwrap();
        let flow = FlowLinear::<f32, CpuDevice>::load_b(vb.clone(), k, n).unwrap();
        assert!(matches!(flow, FlowLinear::Interleaved(_)));
        // One row, as a frame runs it, and two, as guidance does.
        for m in [1, 2] {
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 53 % 173) as f32 - 86.0) / 32.0).collect();
            let x = Tensor::from_vec(x, (m, k), &CpuDevice).unwrap();
            let want = plain.forward(&x).unwrap().to_vec().unwrap();
            let got = flow.forward(&x).unwrap();
            assert_eq!(got.dims(), &[m, n]);
            for (g, w) in got.to_vec().unwrap().iter().zip(&want) {
                assert!((g - w).abs() <= 1e-4 * w.abs().max(1.0), "{g} against {w}");
            }
        }
        // Another dtype keeps the plain layer.
        let other = FlowLinear::<half::bf16, CpuDevice>::load_b(vb, k, n).unwrap();
        assert!(matches!(other, FlowLinear::Plain(_)));
    }

    #[test]
    fn both_time_norms_follow_their_formulas() {
        // A row with a clear mean, where centring matters, and alpha = 2.
        let xs = [1.0f32, 2.0, 3.0, 6.0];
        let x = Tensor::from_vec(xs.to_vec(), (1, 4), &CpuDevice).unwrap();
        let alpha = Tensor::from_vec(vec![2.0f32; 4], 4, &CpuDevice).unwrap();
        let run = |norm| {
            let e = TimestepEmbedder::<f32, CpuDevice> {
                linear1: Linear::new(Tensor::zeros((1, 1), &CpuDevice).unwrap()),
                linear2: Linear::new(Tensor::zeros((1, 1), &CpuDevice).unwrap()),
                alpha: alpha.clone(),
                norm,
                freqs: Tensor::zeros(1, &CpuDevice).unwrap(),
            };
            e.normalize(&x).unwrap().flatten_all().unwrap().to_vec1().unwrap()
        };
        let (n, eps) = (4.0f32, 1e-5f32);
        let mean = xs.iter().sum::<f32>() / n;
        let var = xs.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / (n - 1.0);
        let ms = xs.iter().map(|v| v * v).sum::<f32>() / n;
        let close = |got: Vec<f32>, want: Vec<f32>| {
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-5, "{got:?} vs {want:?}");
            }
        };
        close(run(TimeRmsNorm::Rms), xs.iter().map(|v| 2.0 * v / (ms + eps).sqrt()).collect());
        close(run(TimeRmsNorm::RmsVar), xs.iter().map(|v| 2.0 * v / (var + eps).sqrt()).collect());
    }

    #[test]
    fn the_config_names_the_time_norms_and_defaults_to_rms_var() {
        assert_eq!(serde_json::from_str::<TimeRmsNorm>("\"rms\"").unwrap(), TimeRmsNorm::Rms);
        assert_eq!(
            serde_json::from_str::<TimeRmsNorm>("\"rms_var\"").unwrap(),
            TimeRmsNorm::RmsVar
        );
        assert_eq!(TimeRmsNorm::default(), TimeRmsNorm::RmsVar);
    }
}
