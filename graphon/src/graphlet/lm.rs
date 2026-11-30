//! The text decoder (the LM): a moshi-style transformer whose few blocks run many times, joined by
//! static hyper-connections, one step per latent frame.

use super::{Hyper, LmConfig, rms_norm};
use crate::attention::{RingKv, rope_tables};
use xn::nn::{Embedding, LayerNorm, Linear, RmsNorm, var_builder::Path};
use xn::{Backend, BackendQ, ModuleT, Result, Tensor, WithDTypeF};

struct Block<Q: BackendQ> {
    norm1: RmsNorm<Q::T, Q::B>,
    in_proj: Q::LinearQ,
    q_norm: RmsNorm<Q::T, Q::B>,
    k_norm: RmsNorm<Q::T, Q::B>,
    out_proj: Q::LinearQ,
    norm2: RmsNorm<Q::T, Q::B>,
    gate_in: Q::LinearQ,
    gate_out: Q::LinearQ,
    /// The FFN width, padded with zero units to a whole number of quantization blocks.
    ffn: usize,
}

/// FFN widths are padded to this: q8_0 and q4_0 quantize blocks of 32 along a linear's input.
const FFN_ALIGN: usize = 32;

impl<Q: BackendQ> Block<Q> {
    fn load(vb: &Path<Q::B>, cfg: &LmConfig) -> Result<Self> {
        let (d, h, hd) = (cfg.dim, cfg.num_heads, cfg.head_dim);
        let attn = vb.pp("self_attn");
        // Zero units added to the FFN change nothing: silu(0) * 0 = 0, through zero columns.
        let (f, ffn) = (cfg.ffn_hidden, cfg.ffn_hidden.next_multiple_of(FFN_ALIGN));
        let gating = vb.pp("gating");
        let w_in = gating.pp("linear_in").tensor::<Q::T>("weight", (2 * f, d))?;
        let w_in = w_in.reshape((2, f, d))?.pad_with_zeros(1, 0, ffn - f)?.reshape((2 * ffn, d))?;
        let w_out = gating.pp("linear_out").tensor::<Q::T>("weight", (d, f))?;
        let w_out = w_out.pad_with_zeros(1, 0, ffn - f)?;
        Ok(Self {
            norm1: rms_norm(&vb.pp("norm1"), d, cfg.norm_eps)?,
            in_proj: Q::linear_load(attn.pp("in_proj"), d, 3 * h * hd)?,
            q_norm: rms_norm(&attn.pp("q_norm"), hd, cfg.qk_norm_eps)?,
            k_norm: rms_norm(&attn.pp("k_norm"), hd, cfg.qk_norm_eps)?,
            out_proj: Q::linear_load(attn.pp("out_proj"), h * hd, d)?,
            norm2: rms_norm(&vb.pp("norm2"), d, cfg.norm_eps)?,
            gate_in: Q::from_linear(Linear::new(w_in))?,
            gate_out: Q::from_linear(Linear::new(w_out))?,
            ffn,
        })
    }

    fn forward(
        &self,
        x: &Tensor<Q::T, Q::B>,
        kv: &mut RingKv<Q::T, Q::B>,
        cos: &Tensor<Q::T, Q::B>,
        sin: &Tensor<Q::T, Q::B>,
        cfg: &LmConfig,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let (h, hd) = (cfg.num_heads, cfg.head_dim);
        let qkv = self.in_proj.forward(&self.norm1.forward(x)?)?;
        let part = |i: usize| qkv.narrow(2, i * h * hd..(i + 1) * h * hd)?.contiguous();
        let q = self.q_norm.forward(&part(0)?.reshape((1, h, 1, hd))?)?.rope(cos, sin, 0)?;
        let k = self.k_norm.forward(&part(1)?.reshape((1, h, 1, hd))?)?.rope(cos, sin, 0)?;
        let v = part(2)?.reshape((1, 1, h, hd))?;
        let attn = kv.attend(&q.reshape((1, 1, h, hd))?, &k.reshape((1, 1, h, hd))?, &v)?;
        let x = x.add(&self.out_proj.forward(&attn)?)?;
        let g = self.gate_in.forward(&self.norm2.forward(&x)?)?;
        let f = self.ffn;
        let gate = g.narrow(2, 0..f)?.contiguous()?.silu()?;
        let up = g.narrow(2, f..2 * f)?.contiguous()?;
        x.add(&self.gate_out.forward(&gate.mul(&up)?)?)
    }
}

pub(super) struct Lm<Q: BackendQ> {
    text_emb: Embedding<Q::T, Q::B>,
    cond_proj: Q::LinearQ,
    cond_norm: LayerNorm<Q::T, Q::B>,
    initial_audio: Tensor<Q::T, Q::B>,
    condition_sum: Tensor<Q::T, Q::B>,
    blocks: Vec<Block<Q>>,
    hyper: Hyper<Q::T, Q::B>,
    out_norm: RmsNorm<Q::T, Q::B>,
    text_linear: Q::LinearQ,
    cfg: LmConfig,
}

#[derive(Debug, Clone)]
pub(super) struct LmState<T: WithDTypeF, B: Backend> {
    /// One cache per run.
    kv: Vec<RingKv<T, B>>,
    step: usize,
    pub(super) prev_token: u32,
}

impl<Q: BackendQ> Lm<Q> {
    pub(super) fn load(
        vb: &Path<Q::B>,
        cfg: &LmConfig,
        card: usize,
        latent: usize,
    ) -> Result<Self> {
        let d = cfg.dim;
        let t = vb.pp("transformer");
        let blocks = super::blocks(&cfg.schedule)
            .map(|b| Block::load(&t.pp("layers").pp(b), cfg))
            .collect::<Result<_>>()?;
        let names = ["hyper_am", "hyper_ar", "hyper_b"];
        let hyper = Hyper::load(&t, names, cfg.schedule.len(), cfg.hyper_streams)?;
        let sw = vb.pp("self_wav");
        Ok(Self {
            text_emb: Embedding::load(vb.pp("text_emb"), card + 1, d)?,
            cond_proj: Q::linear_load(sw.pp("output_proj"), latent, d)?,
            cond_norm: LayerNorm::load(sw.pp("output_norm"), d, 1e-5)?,
            initial_audio: vb.tensor("initial_audio_embedding", (d,))?.reshape((1, 1, d))?,
            condition_sum: vb.tensor("condition_sum", (d,))?.reshape((1, 1, d))?,
            blocks,
            hyper,
            out_norm: rms_norm(&vb.pp("out_norm"), d, cfg.norm_eps)?,
            text_linear: Q::linear_load(vb.pp("text_linear"), d, card)?,
            cfg: cfg.clone(),
        })
    }

    /// The state before the first step; its previous token is the initial token, `card`.
    pub(super) fn init_state(&self, card: usize, dev: &Q::B) -> Result<LmState<Q::T, Q::B>> {
        let cfg = &self.cfg;
        let kv = (0..cfg.schedule.len())
            .map(|_| RingKv::new(cfg.context, cfg.num_heads, cfg.head_dim, dev))
            .collect::<Result<_>>()?;
        Ok(LmState { kv, step: 0, prev_token: card as u32 })
    }

    /// The input of a step: the previous token, the conditions and the latent frame
    /// `[1, 1, latent]`.
    pub(super) fn input(
        &self,
        latent: &Tensor<Q::T, Q::B>,
        state: &LmState<Q::T, Q::B>,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let dev = latent.device();
        let token = Tensor::from_vec(vec![state.prev_token as i64], (1, 1), dev)?;
        let mut x = self.text_emb.forward(&token)?;
        if state.step == 0 {
            x = x.add(&self.initial_audio)?;
        }
        x = x.add(&self.condition_sum)?;
        x.add(&self.cond_norm.forward(&self.cond_proj.forward(latent)?)?)
    }

    /// The transformer's runs, `[1, 1, dim]` to `[1, 1, dim]`; advances the state's step.
    pub(super) fn runs(
        &self,
        x: &Tensor<Q::T, Q::B>,
        state: &mut LmState<Q::T, Q::B>,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let d = self.cfg.dim;
        let (cos, sin) =
            rope_tables(self.cfg.head_dim, self.cfg.max_period, state.step, x.device())?;
        let mut streams = self.hyper.start(x)?;
        for (r, (&b, kv)) in self.cfg.schedule.iter().zip(state.kv.iter_mut()).enumerate() {
            let h = self.hyper.read(r, &streams)?.reshape((1, 1, d))?;
            let y = self.blocks[b].forward(&h, kv, &cos, &sin, &self.cfg)?;
            streams = self.hyper.write(r, &streams, &y)?;
        }
        state.step += 1;
        self.hyper.read(self.cfg.schedule.len(), &streams)?.reshape((1, 1, d))
    }

    /// The text head: logits `[1, 1, card]`.
    pub(super) fn head(&self, x: &Tensor<Q::T, Q::B>) -> Result<Tensor<Q::T, Q::B>> {
        self.text_linear.forward(&self.out_norm.forward(x)?)
    }
}
