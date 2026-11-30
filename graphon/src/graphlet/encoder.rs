//! The Conformer encoder: each block is a feed-forward, local attention with a relative position
//! term, a light convolution and a second feed-forward. A few blocks run many times, joined by
//! static hyper-connections.

use std::collections::VecDeque;

use super::frontend::{Frontend, FrontendState};
use super::{EncoderConfig, FrontendConfig, Hyper, device, host};
use xn::nn::{Linear, RmsNorm, var_builder::Path};
use xn::{BackendQ, ModuleT, Result, Tensor, WithDTypeF};

struct FeedForward<Q: BackendQ> {
    pre: RmsNorm<Q::T, Q::B>,
    l1: Q::LinearQ,
    l2: Q::LinearQ,
    post: RmsNorm<Q::T, Q::B>,
}

impl<Q: BackendQ> FeedForward<Q> {
    fn load(vb: &Path<Q::B>, d: usize, hidden: usize, eps: f32) -> Result<Self> {
        Ok(Self {
            pre: RmsNorm::load(vb.pp("pre_layer_norm"), d, eps)?,
            l1: Q::linear_load(vb.pp("ffw_layer_1").pp("linear"), d, hidden)?,
            l2: Q::linear_load(vb.pp("ffw_layer_2").pp("linear"), hidden, d)?,
            post: RmsNorm::load(vb.pp("post_layer_norm"), d, eps)?,
        })
    }

    fn forward(&self, x: &Tensor<Q::T, Q::B>, weight: f32) -> Result<Tensor<Q::T, Q::B>> {
        let y = self.l2.forward(&self.l1.forward(&self.pre.forward(x)?)?.silu()?)?;
        self.post.forward(&y)?.scale(Q::T::from_f32(weight))?.add(x)
    }
}

struct Block<Q: BackendQ> {
    ff1: FeedForward<Q>,
    ff2: FeedForward<Q>,
    norm_pre_attn: RmsNorm<Q::T, Q::B>,
    norm_post_attn: RmsNorm<Q::T, Q::B>,
    norm_out: RmsNorm<Q::T, Q::B>,
    q_proj: Q::LinearQ,
    k_proj: Q::LinearQ,
    v_proj: Q::LinearQ,
    post: Q::LinearQ,
    /// Per head dimension: `head_dim^-0.5 / ln 2 * softplus(per_dim_scale)`.
    q_scale: Vec<f32>,
    /// The relative position term's keys, `[offset][hidden]`, offset 0 (the frame itself) first.
    rel_k: Vec<Vec<f32>>,
    conv_pre: RmsNorm<Q::T, Q::B>,
    linear_start: Q::LinearQ,
    /// Depthwise kernel, `[hidden][kernel]`.
    dw: Vec<f32>,
    conv_norm: RmsNorm<Q::T, Q::B>,
    linear_end: Q::LinearQ,
}

/// One run's caches.
#[derive(Debug, Clone, Default)]
struct RunState {
    /// The keys and values of the frames before, the newest last.
    keys: VecDeque<Vec<f32>>,
    values: VecDeque<Vec<f32>>,
    /// The depthwise convolution's input frames before, the newest last.
    conv: VecDeque<Vec<f32>>,
}

impl<Q: BackendQ> Block<Q> {
    fn load(vb: &Path<Q::B>, cfg: &EncoderConfig) -> Result<Self> {
        let (d, h, eps) = (cfg.hidden, cfg.num_heads, cfg.eps);
        let hd = d / h;
        let attn = vb.pp("self_attn");
        let lin = |name: &str, i: usize, o: usize| Q::linear_load(attn.pp(name).pp("linear"), i, o);
        let pds = host(&attn.tensor::<Q::T>("per_dim_scale", (hd,))?)?;
        let base = (hd as f32).powf(-0.5) / std::f32::consts::LN_2;
        let q_scale = pds.iter().map(|&s| base * (1.0 + s.exp()).ln()).collect();
        // Sinusoidal embeddings of offsets `context_left - 1` down to 0, `[sin, cos]` halves,
        // through `relative_k_proj`; stored offset 0 first.
        let offsets = cfg.context_left;
        let half = d / 2;
        let log_inc = (10000f64).ln() / (half.max(2) - 1) as f64;
        let mut pos = Vec::with_capacity(offsets * d);
        for p in (0..offsets).rev() {
            let scaled: Vec<f64> =
                (0..half).map(|i| p as f64 * (-(i as f64) * log_inc).exp()).collect();
            pos.extend(scaled.iter().map(|s| s.sin() as f32));
            pos.extend(scaled.iter().map(|s| s.cos() as f32));
        }
        let rel = Linear::<Q::T, Q::B>::load(attn.pp("relative_k_proj"), d, d)?;
        let rel = host(&rel.forward(&device(pos, (1, offsets, d), vb.device())?)?)?;
        let mut rel_k: Vec<Vec<f32>> = rel.chunks(d).map(|c| c.to_vec()).collect();
        rel_k.reverse();
        let conv = vb.pp("lconv1d");
        let dw =
            host(&conv.pp("depthwise_conv1d").tensor::<Q::T>("weight", (d, 1, cfg.conv_kernel))?)?;
        Ok(Self {
            ff1: FeedForward::load(&vb.pp("feed_forward1"), d, cfg.ffw_hidden, eps)?,
            ff2: FeedForward::load(&vb.pp("feed_forward2"), d, cfg.ffw_hidden, eps)?,
            norm_pre_attn: RmsNorm::load(vb.pp("norm_pre_attn"), d, eps)?,
            norm_post_attn: RmsNorm::load(vb.pp("norm_post_attn"), d, eps)?,
            norm_out: RmsNorm::load(vb.pp("norm_out"), d, eps)?,
            q_proj: lin("q_proj", d, d)?,
            k_proj: lin("k_proj", d, d)?,
            v_proj: lin("v_proj", d, d)?,
            post: lin("post", d, d)?,
            q_scale,
            rel_k,
            conv_pre: RmsNorm::load(conv.pp("pre_layer_norm"), d, eps)?,
            linear_start: Q::linear_load(conv.pp("linear_start").pp("linear"), d, 2 * d)?,
            dw,
            conv_norm: RmsNorm::load(conv.pp("conv_norm"), d, eps)?,
            linear_end: Q::linear_load(conv.pp("linear_end").pp("linear"), d, d)?,
        })
    }

    /// Chunked local attention, one query frame at a time: each frame attends to itself and
    /// the `context_left - 2` frames before it, with a relative position term and a soft cap.
    fn attention(
        &self,
        x: &Tensor<Q::T, Q::B>,
        state: &mut RunState,
        cfg: &EncoderConfig,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let (d, h) = (cfg.hidden, cfg.num_heads);
        let hd = d / h;
        let k_scale = (1.0 + std::f32::consts::E).ln() / std::f32::consts::LN_2;
        let past = cfg.context_left - 2;
        let q = host(&self.q_proj.forward(x)?)?;
        let k = host(&self.k_proj.forward(x)?)?;
        let v = host(&self.v_proj.forward(x)?)?;
        let t = q.len() / d;
        let cap = cfg.logit_cap;
        let mut out = vec![0f32; t * d];
        let mut logits = Vec::with_capacity(past + 1);
        for i in 0..t {
            let qi: Vec<f32> = q[i * d..(i + 1) * d]
                .iter()
                .enumerate()
                .map(|(j, &v)| v * self.q_scale[j % hd])
                .collect();
            state.keys.push_back(k[i * d..(i + 1) * d].iter().map(|&v| v * k_scale).collect());
            state.values.push_back(v[i * d..(i + 1) * d].to_vec());
            if state.keys.len() > past + 1 {
                state.keys.pop_front();
                state.values.pop_front();
            }
            let n = state.keys.len();
            for head in 0..h {
                let r = head * hd..(head + 1) * hd;
                let qh = &qi[r.clone()];
                logits.clear();
                for (j, key) in state.keys.iter().enumerate() {
                    let rel = &self.rel_k[n - 1 - j][r.clone()];
                    let kh = &key[r.clone()];
                    let s: f32 = qh.iter().zip(kh).zip(rel).map(|((q, k), p)| q * (k + p)).sum();
                    logits.push((s / cap).tanh() * cap);
                }
                let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for l in logits.iter_mut() {
                    *l = (*l - max).exp();
                    sum += *l;
                }
                let o = &mut out[i * d + r.start..i * d + r.end];
                for (w, value) in logits.iter().zip(state.values.iter()) {
                    let w = w / sum;
                    for (o, v) in o.iter_mut().zip(&value[r.clone()]) {
                        *o += w * v;
                    }
                }
            }
        }
        self.post.forward(&device(out, (1, t, d), x.device())?)
    }

    /// The light convolution: GLU, causal depthwise convolution, norm, SiLU, projection.
    fn lconv(
        &self,
        x: &Tensor<Q::T, Q::B>,
        state: &mut RunState,
        cfg: &EncoderConfig,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let (d, kernel) = (cfg.hidden, cfg.conv_kernel);
        let y = self.linear_start.forward(&self.conv_pre.forward(x)?)?;
        let a = y.narrow(2, 0..d)?.contiguous()?;
        let g = y.narrow(2, d..2 * d)?.contiguous()?.sigmoid()?;
        let y = host(&a.mul(&g)?)?;
        let t = y.len() / d;
        let mut out = vec![0f32; t * d];
        for i in 0..t {
            state.conv.push_back(y[i * d..(i + 1) * d].to_vec());
            while state.conv.len() > kernel {
                state.conv.pop_front();
            }
            // The newest frame takes the last tap; missing older frames are the zero padding.
            let missing = kernel - state.conv.len();
            let o = &mut out[i * d..(i + 1) * d];
            for (j, frame) in state.conv.iter().enumerate() {
                let tap = missing + j;
                for c in 0..d {
                    o[c] += self.dw[c * kernel + tap] * frame[c];
                }
            }
        }
        let y = device(out, (1, t, d), x.device())?;
        let y = self.linear_end.forward(&self.conv_norm.forward(&y)?.silu()?)?;
        y.add(x)
    }

    fn forward(
        &self,
        x: &Tensor<Q::T, Q::B>,
        state: &mut RunState,
        cfg: &EncoderConfig,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let x = self.ff1.forward(x, cfg.residual_weight)?;
        let y = self.attention(&self.norm_pre_attn.forward(&x)?, state, cfg)?;
        let x = self.norm_post_attn.forward(&y)?.add(&x)?;
        let x = self.lconv(&x, state, cfg)?;
        let x = self.ff2.forward(&x, cfg.residual_weight)?;
        self.norm_out.forward(&x)
    }
}

/// The front end and the Conformer.
pub(super) struct Encoder<Q: BackendQ> {
    pub(super) frontend: Frontend<Q::T, Q::B>,
    blocks: Vec<Block<Q>>,
    hyper: Hyper<Q::T, Q::B>,
    output_proj: Q::LinearQ,
    output_bias: Tensor<Q::T, Q::B>,
    pub(super) cfg: EncoderConfig,
}

#[derive(Debug, Clone)]
pub(super) struct EncoderState {
    pub(super) frontend: FrontendState,
    runs: Vec<RunState>,
}

impl<Q: BackendQ> Encoder<Q> {
    pub(super) fn load(
        vb: &Path<Q::B>,
        cfg: &EncoderConfig,
        fcfg: &FrontendConfig,
    ) -> Result<Self> {
        let enc = vb.pp("encoder");
        let frontend = Frontend::load(&vb.pp("frontend"), &enc, fcfg, cfg)?;
        let blocks = super::blocks(&cfg.schedule)
            .map(|b| Block::load(&enc.pp("layers").pp(b), cfg))
            .collect::<Result<_>>()?;
        let runs = cfg.schedule.len();
        let hyper = Hyper::load(&enc.pp("hyper"), ["am", "ar", "b"], runs, cfg.hyper_streams)?;
        let output_proj = Q::linear_load(enc.pp("output_proj"), cfg.hidden, cfg.output_dims)?;
        let output_bias = enc.pp("output_proj").tensor("bias", (cfg.output_dims,))?;
        Ok(Self { frontend, blocks, hyper, output_proj, output_bias, cfg: cfg.clone() })
    }

    pub(super) fn init_state(&self) -> EncoderState {
        EncoderState {
            frontend: self.frontend.init_state(),
            runs: vec![RunState::default(); self.cfg.schedule.len()],
        }
    }

    /// The Conformer over `[1, t, hidden]` input frames, to `[1, t, output_dims]`.
    pub(super) fn layers(
        &self,
        x: &Tensor<Q::T, Q::B>,
        state: &mut EncoderState,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let (_, t, d) = x.dims3()?;
        let mut streams = self.hyper.start(x)?;
        for (r, (&b, run)) in self.cfg.schedule.iter().zip(state.runs.iter_mut()).enumerate() {
            let h = self.hyper.read(r, &streams)?.reshape((1, t, d))?;
            let y = self.blocks[b].forward(&h, run, &self.cfg)?;
            streams = self.hyper.write(r, &streams, &y)?;
        }
        let x = self.hyper.read(self.cfg.schedule.len(), &streams)?.reshape((1, t, d))?;
        self.output_proj.forward(&x)?.broadcast_add(&self.output_bias)
    }
}
