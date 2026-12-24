//! The flow-matching language model. Conditioned on the voice and the text tokens, it emits one
//! Mimi latent per frame, and with it the logit that decides when speech ends.
//!
//! [`FlowLM`] is the model and [`FlowLMState`] its KV cache. The noise each step samples comes
//! from an [`Rng`]: [`NormalRng`] normally, or [`ReplayRng`] to replay a recorded sequence.

// Re-exported because `FlowLM::conditioner` is public and frontends tokenize through it.
pub use crate::conditioners::LUTConditioner;
use crate::mlp::SimpleMLPAdaLN;
pub use crate::mlp::TimeRmsNorm;
use crate::transformer::{Attention, DeviceStep, StreamingTransformer, StreamingTransformerState};
use crate::tts_model::TTSConfig;
use std::collections::HashMap;
use xn::nn::{Linear, var_builder::Path};
use xn::{Backend, BackendQ, Result, Tensor, WithDTypeF};

pub trait Rng {
    fn sample(&mut self) -> f32;
}

/// The [`Rng`] every frontend actually uses: seeded Gaussian noise for the flow-matching
/// sampler, with standard deviation `sqrt(temperature)`.
///
/// Named for the distribution rather than the generator, since it wraps `rand::rngs::StdRng`
/// and the two are easy to confuse.
pub struct NormalRng {
    inner: rand::rngs::StdRng,
    distr: rand_distr::Normal<f32>,
}

impl NormalRng {
    pub fn new(temperature: f32, seed: u64) -> Result<Self> {
        use rand::SeedableRng;
        let distr = rand_distr::Normal::new(0f32, temperature.sqrt()).map_err(xn::Error::wrap)?;
        Ok(Self { inner: rand::rngs::StdRng::seed_from_u64(seed), distr })
    }
}

impl Rng for NormalRng {
    fn sample(&mut self) -> f32 {
        use rand::Rng as _;
        self.inner.sample(self.distr)
    }
}

/// Lets a boxed noise source be passed where an `impl Rng` is expected, so a
/// caller can choose one at runtime.
impl Rng for Box<dyn Rng + Send> {
    fn sample(&mut self) -> f32 {
        (**self).sample()
    }
}

/// Replays a fixed sequence of values, cycling when exhausted.
///
/// The sampler's only source of randomness is [`Rng`], so feeding it a recorded
/// sequence makes a generation reproducible across implementations — which is
/// how this crate is compared against the reference one step for step.
pub struct ReplayRng {
    values: Vec<f32>,
    index: usize,
}

impl ReplayRng {
    pub fn new(values: Vec<f32>) -> Result<Self> {
        if values.is_empty() {
            xn::bail!("ReplayRng needs at least one value")
        }
        Ok(Self { values, index: 0 })
    }
}

impl Rng for ReplayRng {
    fn sample(&mut self) -> f32 {
        let value = self.values[self.index % self.values.len()];
        self.index += 1;
        value
    }
}

/// The flow net's time conditioning for each of `num_steps` solver steps, `[1, flow_dim]` each.
fn lsd_time_embeddings<T: WithDTypeF, B: Backend>(
    flow_net: &SimpleMLPAdaLN<T, B>,
    num_steps: usize,
    dev: &B,
) -> Result<Vec<Tensor<T, B>>> {
    (0..num_steps)
        .map(|i| {
            let s = Tensor::full(T::from_f32(i as f32 / num_steps as f32), (1, 1), dev)?;
            let t = Tensor::full(T::from_f32((i + 1) as f32 / num_steps as f32), (1, 1), dev)?;
            flow_net.time_embedding(&[&s, &t])
        })
        .collect()
}

/// Lagrangian Self Distillation decode.
/// Rebuilds the data sample from starting point x_0, one solver step per time embedding.
fn lsd_decode<T: WithDTypeF, B: Backend>(
    flow_net: &SimpleMLPAdaLN<T, B>,
    transformer_out: &Tensor<T, B>,
    x_0: &Tensor<T, B>,
    time_embeddings: &[Tensor<T, B>],
) -> Result<Tensor<T, B>> {
    let mut current = x_0.clone();
    let step_scale = T::from_f32(1.0 / time_embeddings.len() as f32);
    for t_emb in time_embeddings {
        let flow_dir = flow_net.forward(transformer_out, Some(t_emb), &current)?;
        current = current.add(&flow_dir.scale(step_scale)?)?;
    }
    Ok(current)
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FlowLMConfig {
    pub d_model: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub dim_feedforward: usize,
    pub max_period: f32,
    pub n_bins: usize,
    pub lut_dim: usize,
    pub flow_dim: usize,
    pub flow_depth: usize,
    pub ldim: usize,
    /// FFN activation; when absent, [`TTSConfig::default_gelu`] decides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gelu: Option<crate::transformer::Gelu>,
    /// The flow net's time-embedding RMS norm, see [`TimeRmsNorm`]: `rms_var` (the default) for
    /// pocket-tts checkpoints, `rms` for audiocraft (phonon) ones.
    #[serde(default)]
    pub time_rms_norm: TimeRmsNorm,
    /// How the flow net turns noise into a latent, see [`FlowType`].
    #[serde(default)]
    pub flow_type: FlowType,
    /// Width of the backbone output the flow net and the EOS head read: a bias-free `z_proj`
    /// from `d_model` when set, the transformer output itself when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub z_dim: Option<usize>,
    /// Width of the attention's queries and output, `d_model` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attn_dim: Option<usize>,
    /// Key/value heads, each shared by `num_heads / num_kv_heads` query heads (grouped-query
    /// attention), `num_heads` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_kv_heads: Option<usize>,
}

impl FlowLMConfig {
    pub(crate) fn attention(&self) -> Result<Attention> {
        crate::transformer::Kind::FlowLm {
            attn_dim: self.attn_dim.unwrap_or(self.d_model),
            num_kv_heads: self.num_kv_heads.unwrap_or(self.num_heads),
        }
        .validate(self.d_model, self.num_heads)
    }
}

/// The flow net's sampler.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlowType {
    /// Lagrangian self-distillation: `lsd_decode_steps` steps, each conditioned on two times.
    #[default]
    Lsd,
    /// One evaluation without time conditions, whose output is the latent.
    Drifting,
    /// One evaluation without time conditions, whose output is added to the noise.
    Pointwise,
}

/// Transformer-based flow language model.
pub struct FlowLM<Q: BackendQ> {
    pub conditioner: LUTConditioner<Q::T, Q::B>,
    pub condition_providers: Option<Tensor<Q::T, Q::B>>,
    flow_net: SimpleMLPAdaLN<Q::T, Q::B>,
    pub transformer: StreamingTransformer<Q>,
    pub emb_std: Tensor<Q::T, Q::B>,
    pub emb_mean: Tensor<Q::T, Q::B>,
    /// On the device: reading it back at load would deadlock in a browser.
    bos_emb: Tensor<Q::T, Q::B>,
    pub input_linear: Linear<Q::T, Q::B>,
    out_norm_weight: Tensor<Q::T, Q::B>,
    out_norm_bias: Tensor<Q::T, Q::B>,
    out_eos: Linear<Q::T, Q::B>,
    z_proj: Option<Linear<Q::T, Q::B>>,
    flow_type: FlowType,
    /// [`lsd_time_embeddings`] for the checkpoint's own number of solver steps.
    lsd_time_embeddings: Vec<Tensor<Q::T, Q::B>>,
    /// Width of the backbone output the flow net and the EOS head read.
    pub dim: usize,
    pub ldim: usize,
}

/// What a sampling step is conditioned on.
///
/// Saying "first step" in the type, rather than with a sentinel the model would
/// have to read back to notice, is what keeps the step on the device. A NaN in
/// `Latent` carries no meaning and reaches the model as it is.
pub enum StepInput<'a, Q: BackendQ> {
    /// Start the sequence; every row of the batch starts from `bos_emb`.
    Bos {
        batch: usize,
    },
    Latent(&'a Tensor<Q::T, Q::B>),
}

#[derive(Clone, Debug)]
pub struct FlowLMState<Q: BackendQ> {
    pub transformer_state: StreamingTransformerState<Q::T, Q::B>,
    pub conditions: Option<Tensor<Q::T, Q::B>>,
    /// Backbone output `[b, dim]` for the first (`StepInput::Bos`) frame, precomputed in the
    /// text prompt's batched prefill when [`FlowLM::prompt_text_and_bos`] was used.
    pub(crate) pending_bos_out: Option<Tensor<Q::T, Q::B>>,
}

impl<Q: BackendQ> FlowLMState<Q> {
    pub fn new(
        transformer_state: StreamingTransformerState<Q::T, Q::B>,
        conditions: Option<Tensor<Q::T, Q::B>>,
    ) -> Self {
        Self { transformer_state, conditions, pending_bos_out: None }
    }
}

impl<Q: BackendQ> FlowLM<Q> {
    pub fn load(
        vb: &Path<Q::B>,
        tokenizer: Box<dyn crate::Tokenizer + Send + Sync>,
        config: &TTSConfig,
        conditions: &HashMap<String, String>,
    ) -> Result<Self> {
        Self::load_validated(vb, tokenizer, config, conditions, config.flow_lm.attention()?)
    }

    pub(crate) fn load_validated(
        vb: &Path<Q::B>,
        tokenizer: Box<dyn crate::Tokenizer + Send + Sync>,
        config: &TTSConfig,
        conditions: &HashMap<String, String>,
        attention: Attention,
    ) -> Result<Self> {
        let cfg = &config.flow_lm;
        let conditioner = LUTConditioner::load(
            &vb.pp("conditioner"),
            cfg.n_bins,
            Some(tokenizer),
            cfg.lut_dim,
            cfg.d_model,
        )?;
        let condition_providers = crate::conditioners::load_summed_conditions(
            &vb.pp("condition_provider.conditioners"),
            config,
            conditions,
        )?;

        let dim = cfg.z_dim.unwrap_or(cfg.d_model);
        let num_time_conds = match cfg.flow_type {
            FlowType::Lsd => 2,
            FlowType::Drifting | FlowType::Pointwise => 0,
        };
        let flow_net = SimpleMLPAdaLN::load(
            &vb.pp("flow_net"),
            cfg.ldim,       // in_channels
            cfg.flow_dim,   // model_channels
            cfg.ldim,       // out_channels
            dim,            // cond_channels
            cfg.flow_depth, // num_res_blocks
            num_time_conds,
            cfg.time_rms_norm,
        )?;
        let z_proj =
            cfg.z_dim.map(|z| Linear::load(vb.pp("z_proj"), cfg.d_model, z)).transpose()?;

        let mut transformer = StreamingTransformer::load_validated(
            &vb.pp("transformer"),
            attention,
            cfg.num_layers,
            None,
            cfg.dim_feedforward,
            None,
            cfg.max_period,
        )?;
        transformer.set_gelu(cfg.gelu.unwrap_or_else(|| config.default_gelu()));

        let emb_std = vb.tensor("emb_std", (cfg.ldim,))?;
        let emb_mean = vb.tensor("emb_mean", (cfg.ldim,))?;
        let bos_emb = vb.tensor("bos_emb", (cfg.ldim,))?;
        let input_linear = Linear::load(vb.pp("input_linear"), cfg.ldim, cfg.d_model)?;
        let out_norm_weight = vb.pp("out_norm").tensor("weight", (cfg.d_model,))?;
        let out_norm_bias = vb.pp("out_norm").tensor("bias", (cfg.d_model,))?;
        let out_eos = Linear::load_b(vb.pp("out_eos"), dim, 1)?;
        let lsd_time_embeddings = match cfg.flow_type {
            FlowType::Lsd => lsd_time_embeddings(&flow_net, config.lsd_decode_steps, vb.device())?,
            FlowType::Drifting | FlowType::Pointwise => vec![],
        };

        Ok(Self {
            conditioner,
            condition_providers,
            flow_net,
            transformer,
            emb_std,
            emb_mean,
            bos_emb,
            input_linear,
            out_norm_weight,
            out_norm_bias,
            out_eos,
            z_proj,
            flow_type: cfg.flow_type,
            lsd_time_embeddings,
            dim,
            ldim: cfg.ldim,
        })
    }

    pub fn init_state(&self, batch_size: usize, sequence_length: usize) -> Result<FlowLMState<Q>> {
        let transformer_state = self.transformer.init_state(batch_size, sequence_length)?;
        Ok(FlowLMState { transformer_state, conditions: None, pending_bos_out: None })
    }

    /// Run the backbone: concat text_embeddings + input, run transformer, strip prefix.
    fn backbone(
        &self,
        input: &Tensor<Q::T, Q::B>,
        text_embeddings: &Tensor<Q::T, Q::B>,
        seq_len: usize,
        state: &mut FlowLMState<Q>,
        step: Option<&DeviceStep<Q::T, Q::B>>,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let input = match state.conditions.as_ref().or(self.condition_providers.as_ref()) {
            Some(ns) => input.broadcast_add(ns)?,
            None => input.clone(),
        };
        let input = if text_embeddings.dim(1usize)? == 0 {
            input
        } else {
            Tensor::cat(&[text_embeddings, &input], 1)?
        };
        let out = match step {
            Some(step) => {
                self.transformer.forward_step(&input, &mut state.transformer_state, step)?
            }
            None => self.transformer.forward(&input, &mut state.transformer_state)?,
        };
        // Remove prefix first so `layer_norm` only normalizes the kept `seq_len` positions.
        let total = out.dim(1usize)?;
        let start = total - seq_len;
        let out = if start == 0 { out } else { out.narrow(1, start..total)?.contiguous()? };
        let out = out.layer_norm(&self.out_norm_weight, &self.out_norm_bias, 1e-5)?;
        match &self.z_proj {
            Some(z_proj) => z_proj.forward(&out),
            None => Ok(out),
        }
    }

    /// Run `text_embeddings` and the first frame's BOS position together in one batched backbone
    /// pass, stashing the BOS output in `state.pending_bos_out` for the first `StepInput::Bos`
    /// step. Because attention is causal, the KV entries and BOS output match running the two
    /// separately while saving a full single-row pass over the transformer weights on frame 0.
    pub(crate) fn prompt_text_and_bos(
        &self,
        text_embeddings: &Tensor<Q::T, Q::B>,
        state: &mut FlowLMState<Q>,
    ) -> Result<()> {
        let b = text_embeddings.dim(0usize)?;
        let bos = self.step_embedding(StepInput::Bos { batch: b })?;
        let bos_in = self.input_linear.forward(&bos)?;
        let t_out = self.backbone(&bos_in, text_embeddings, 1, state, None)?;
        state.pending_bos_out = Some(t_out.reshape((b, self.dim))?);
        Ok(())
    }

    /// The first step's input, `[batch, 1, ldim]`.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn bos(&self, batch: usize) -> Result<Tensor<Q::T, Q::B>> {
        self.step_embedding(StepInput::Bos { batch })
    }

    fn step_embedding(&self, input: StepInput<'_, Q>) -> Result<Tensor<Q::T, Q::B>> {
        match input {
            StepInput::Latent(t) => Ok(t.clone()),
            StepInput::Bos { batch } => self
                .bos_emb
                .reshape((1, 1, self.ldim))?
                .broadcast_as((batch, 1, self.ldim))?
                .contiguous(),
        }
    }

    /// The tail both samplers share. `t_out` is the backbone's last position, `[b, dim]`.
    #[allow(clippy::type_complexity)]
    fn sample_from(
        &self,
        t_out: &Tensor<Q::T, Q::B>,
        b: usize,
        lsd_decode_steps: usize,
        rng: &mut impl Rng,
    ) -> Result<(Tensor<Q::T, Q::B>, Tensor<Q::T, Q::B>)> {
        let noise = Tensor::from_vec(self.sample_noise(b, rng), (b, self.ldim), t_out.device())?;
        self.sample_from_noise(t_out, &noise, lsd_decode_steps)
    }

    /// The solver's starting point for `b` rows, drawn from `rng` in the order every sampler
    /// uses.
    pub(crate) fn sample_noise(&self, b: usize, rng: &mut impl Rng) -> Vec<Q::T> {
        (0..b * self.ldim).map(|_| Q::T::from_f32(rng.sample())).collect()
    }

    #[allow(clippy::type_complexity)]
    fn sample_from_noise(
        &self,
        t_out: &Tensor<Q::T, Q::B>,
        noise: &Tensor<Q::T, Q::B>,
        lsd_decode_steps: usize,
    ) -> Result<(Tensor<Q::T, Q::B>, Tensor<Q::T, Q::B>)> {
        let b = t_out.dim(0usize)?;
        let eos_logit = self.out_eos.forward(t_out)?;
        let latent = match self.flow_type {
            FlowType::Lsd if lsd_decode_steps == self.lsd_time_embeddings.len() => {
                lsd_decode(&self.flow_net, t_out, noise, &self.lsd_time_embeddings)?
            }
            FlowType::Lsd => {
                let time_embeddings =
                    lsd_time_embeddings(&self.flow_net, lsd_decode_steps, t_out.device())?;
                lsd_decode(&self.flow_net, t_out, noise, &time_embeddings)?
            }
            FlowType::Drifting => self.flow_net.forward(t_out, None, noise)?,
            FlowType::Pointwise => noise.add(&self.flow_net.forward(t_out, None, noise)?)?,
        };
        Ok((latent.reshape((b, 1, self.ldim))?, eos_logit))
    }

    /// A step at the position `step` holds on the device, see [`DeviceStep`], from the previous
    /// latent `[b, 1, ldim]` and the solver's starting point `noise`, `[b, ldim]`: every
    /// operand is a tensor, so the step can be recorded once and replayed. Leaves the host-side
    /// position for the caller to advance.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn sample_next_latent_step(
        &self,
        latent: &Tensor<Q::T, Q::B>,
        text_embeddings: &Tensor<Q::T, Q::B>,
        state: &mut FlowLMState<Q>,
        step: &DeviceStep<Q::T, Q::B>,
        noise: &Tensor<Q::T, Q::B>,
        lsd_decode_steps: usize,
    ) -> Result<(Tensor<Q::T, Q::B>, Tensor<Q::T, Q::B>)> {
        let (b, s, _) = latent.dims3()?;
        let input = self.input_linear.forward(latent)?;
        let t_out = self.backbone(&input, text_embeddings, s, state, Some(step))?;
        let t_len = t_out.dim(1usize)?;
        let t_out = t_out.narrow(1, t_len - 1..t_len)?.contiguous()?.reshape((b, self.dim))?;
        self.sample_from_noise(&t_out, noise, lsd_decode_steps)
    }

    /// Records a sampling step, returning the latent and the *raw* eos logit.
    ///
    /// Thresholding the logit here would mean reading it back, which a browser
    /// cannot block on. Every other op only records into the backend's batch, so
    /// leaving it a tensor is what makes the whole step callable from one.
    #[allow(clippy::type_complexity)]
    pub fn sample_next_latent_parts(
        &self,
        input: StepInput<'_, Q>,
        text_embeddings: &Tensor<Q::T, Q::B>,
        state: &mut FlowLMState<Q>,
        lsd_decode_steps: usize,
        rng: &mut impl Rng,
    ) -> Result<(Tensor<Q::T, Q::B>, Tensor<Q::T, Q::B>)> {
        if let StepInput::Bos { batch } = input
            && text_embeddings.dim(1usize)? == 0
            && let Some(t_out) = state.pending_bos_out.take()
            && t_out.dim(0usize)? == batch
        {
            return self.sample_from(&t_out, batch, lsd_decode_steps, rng);
        }
        state.pending_bos_out = None;
        let sequence = self.step_embedding(input)?;
        let (b, s, _) = sequence.dims3()?;

        let input = self.input_linear.forward(&sequence)?;
        let t_out = self.backbone(&input, text_embeddings, s, state, None)?;
        let t_len = t_out.dim(1usize)?;
        let t_out = if t_len == 1 {
            t_out.reshape((b, self.dim))?
        } else {
            t_out.narrow(1, t_len - 1..t_len)?.contiguous()?.reshape((b, self.dim))?
        };

        self.sample_from(&t_out, b, lsd_decode_steps, rng)
    }

    /// Threshold an eos logit already on the host. Only row 0 decides; an empty
    /// slice is never eos.
    pub fn eos_from_logit(eos_val: &[Q::T], eos_threshold: f32) -> bool {
        eos_val.first().is_some_and(|v| v.to_f32() > eos_threshold)
    }

    /// Resolves eos itself, so unlike [`Self::sample_next_latent_parts`] it reads
    /// back once per step and a browser cannot drive it. Nothing needs that yet.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn sample_next_latent_cfg(
        &self,
        input: StepInput<'_, Q>,
        text_embeddings: &Tensor<Q::T, Q::B>,
        state: &mut FlowLMState<Q>,
        null_state: &mut FlowLMState<Q>,
        cfg_coef: f32,
        lsd_decode_steps: usize,
        rng: &mut impl Rng,
        eos_threshold: f32,
    ) -> Result<(Tensor<Q::T, Q::B>, bool)> {
        let (b, t_out, null_out) = if let StepInput::Bos { batch } = input
            && text_embeddings.dim(1usize)? == 0
            && let (Some(t_out), Some(null_out)) =
                (state.pending_bos_out.take(), null_state.pending_bos_out.take())
            && t_out.dim(0usize)? == batch
            && null_out.dim(0usize)? == batch
        {
            (batch, t_out, null_out)
        } else {
            state.pending_bos_out = None;
            null_state.pending_bos_out = None;
            let sequence = self.step_embedding(input)?;
            let (b, s, _) = sequence.dims3()?;

            let x = self.input_linear.forward(&sequence)?;
            let t_out = self.backbone(&x, text_embeddings, s, state, None)?;
            let t_len = t_out.dim(1usize)?;
            let t_out = if t_len == 1 {
                t_out.reshape((b, self.dim))?
            } else {
                t_out.narrow(1, t_len - 1..t_len)?.contiguous()?.reshape((b, self.dim))?
            };
            let null_out = self.backbone(&x, text_embeddings, s, null_state, None)?;
            let null_out = if t_len == 1 {
                null_out.reshape((b, self.dim))?
            } else {
                null_out.narrow(1, t_len - 1..t_len)?.contiguous()?.reshape((b, self.dim))?
            };
            (b, t_out, null_out)
        };
        let t_out = t_out.sub(&null_out)?.scale(Q::T::from_f32(cfg_coef))?.add(&null_out)?;

        let (latent, eos_logit) = self.sample_from(&t_out, b, lsd_decode_steps, rng)?;
        Ok((latent, Self::eos_from_logit(&eos_logit.to_vec()?, eos_threshold)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_rng_is_reproducible_from_its_seed() {
        let mut a = NormalRng::new(0.7, 42).unwrap();
        let mut b = NormalRng::new(0.7, 42).unwrap();
        for _ in 0..16 {
            assert_eq!(a.sample(), b.sample());
        }
    }

    #[test]
    fn normal_rng_differs_between_seeds() {
        let mut a = NormalRng::new(0.7, 1).unwrap();
        let mut b = NormalRng::new(0.7, 2).unwrap();
        let xs: Vec<f32> = (0..8).map(|_| a.sample()).collect();
        let ys: Vec<f32> = (0..8).map(|_| b.sample()).collect();
        assert_ne!(xs, ys);
    }

    #[test]
    fn zero_temperature_removes_the_noise() {
        // std = sqrt(0) = 0, so the sampler becomes deterministic rather than erroring.
        let mut rng = NormalRng::new(0.0, 7).unwrap();
        for _ in 0..8 {
            assert_eq!(rng.sample(), 0.0);
        }
    }

    #[test]
    fn replay_rng_cycles_and_rejects_empty() {
        let mut rng = ReplayRng::new(vec![1.0, 2.0]).unwrap();
        assert_eq!([rng.sample(), rng.sample(), rng.sample()], [1.0, 2.0, 1.0]);
        assert!(ReplayRng::new(vec![]).is_err());
    }

    #[test]
    fn a_boxed_rng_forwards_to_its_inner_source() {
        let mut boxed: Box<dyn Rng + Send> = Box::new(ReplayRng::new(vec![3.0, 4.0]).unwrap());
        assert_eq!([boxed.sample(), boxed.sample()], [3.0, 4.0]);
    }
}
