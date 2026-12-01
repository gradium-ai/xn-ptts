//! What Graphon's trunk and Graphlet's LM share: the decoder layer, the step's input and the text
//! head. They differ in how they run the layers: the trunk once each, in order, the LM a few
//! layers many times, with hyper-connections between the runs.

use crate::attention::RingKv;
use crate::config::LayerConfig;
use xn::nn::{Embedding, LayerNorm, Linear, RmsNorm, var_builder::Path};
use xn::{Backend, BackendQ, ModuleT, Result, Tensor, WithDTypeF};

/// An RMS norm stored as moshi's `alpha`, shaped to broadcast against the activations.
pub(crate) fn rms_norm<T: WithDTypeF, B: Backend>(
    vb: &Path<B>,
    dim: usize,
    eps: f32,
) -> Result<RmsNorm<T, B>> {
    let alpha = vb.tensor::<T>("alpha", vb.shape("alpha").cloned().unwrap_or((dim,).into()))?;
    Ok(RmsNorm::new(alpha.reshape((dim,))?, eps))
}

pub(crate) fn argmax(xs: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in xs.iter().enumerate() {
        if x > xs[best] {
            best = i;
        }
    }
    best
}

/// FFN widths are padded to this: q8_0 and q4_0 quantize blocks of 32 along a linear's input.
pub(crate) const FFN_ALIGN: usize = 32;

/// The gated FFN's weights, `linear_in` `[2 * f, dim]` and `linear_out` `[dim, f]`, padded with
/// zero units to a width of a whole number of quantization blocks. Zero units change nothing:
/// silu(0) * 0 = 0, through zero columns.
pub(crate) fn pad_ffn<T: WithDTypeF, B: Backend>(
    w_in: &Tensor<T, B>,
    w_out: &Tensor<T, B>,
) -> Result<(Tensor<T, B>, Tensor<T, B>)> {
    let (d, f) = w_out.dims2()?;
    let pad = f.next_multiple_of(FFN_ALIGN) - f;
    let w_in = w_in.reshape((2, f, d))?.pad_with_zeros(1, 0, pad)?.reshape((2 * (f + pad), d))?;
    Ok((w_in, w_out.pad_with_zeros(1, 0, pad)?))
}

/// A pre-norm decoder layer with Qwen3's attention (RMSNorm on queries and keys before rope, rope
/// rotating halves rather than pairs) and a SiLU-gated FFN. Keys and values have as many heads as
/// queries: grouped-query attention is not supported.
pub(crate) struct Layer<Q: BackendQ> {
    norm1: RmsNorm<Q::T, Q::B>,
    in_proj: Q::LinearQ,
    q_norm: RmsNorm<Q::T, Q::B>,
    k_norm: RmsNorm<Q::T, Q::B>,
    out_proj: Q::LinearQ,
    norm2: RmsNorm<Q::T, Q::B>,
    gate_in: Q::LinearQ,
    gate_out: Q::LinearQ,
    num_heads: usize,
    head_dim: usize,
    /// The FFN width, padded with zero units to a whole number of quantization blocks.
    ffn: usize,
}

impl<Q: BackendQ> Layer<Q> {
    pub(crate) fn load(vb: &Path<Q::B>, cfg: &LayerConfig) -> Result<Self> {
        let (d, h, hd) = (cfg.dim, cfg.num_heads, cfg.head_dim);
        let attn = vb.pp("self_attn");
        let (f, ffn) = (cfg.ffn_hidden, cfg.ffn_hidden.next_multiple_of(FFN_ALIGN));
        let (vb_in, vb_out) = (vb.pp("gating").pp("linear_in"), vb.pp("gating").pp("linear_out"));
        // A width already whole loads as any linear: quantized as stored in a GGUF, which keeps
        // the FFN padded (see `crate::quantize`).
        let (gate_in, gate_out) = if vb_out.shape("weight").map(|s| s.dims()) == Some(&[d, ffn][..])
        {
            (Q::linear_load(&vb_in, d, 2 * ffn)?, Q::linear_load(&vb_out, ffn, d)?)
        } else {
            let w_in = vb_in.tensor::<Q::T>("weight", (2 * f, d))?;
            let (w_in, w_out) = pad_ffn(&w_in, &vb_out.tensor::<Q::T>("weight", (d, f))?)?;
            (Q::from_linear(Linear::new(w_in))?, Q::from_linear(Linear::new(w_out))?)
        };
        Ok(Self {
            norm1: rms_norm(&vb.pp("norm1"), d, cfg.norm_eps)?,
            in_proj: Q::linear_load(attn.pp("in_proj"), d, 3 * h * hd)?,
            q_norm: rms_norm(&attn.pp("q_norm"), hd, cfg.qk_norm_eps)?,
            k_norm: rms_norm(&attn.pp("k_norm"), hd, cfg.qk_norm_eps)?,
            out_proj: Q::linear_load(attn.pp("out_proj"), h * hd, d)?,
            norm2: rms_norm(&vb.pp("norm2"), d, cfg.norm_eps)?,
            gate_in,
            gate_out,
            num_heads: h,
            head_dim: hd,
            ffn,
        })
    }

    /// One position, `[1, 1, dim]` in and out, with rope's `cos` and `sin` at that position.
    pub(crate) fn forward(
        &self,
        x: &Tensor<Q::T, Q::B>,
        kv: &mut RingKv<Q::T, Q::B>,
        cos: &Tensor<Q::T, Q::B>,
        sin: &Tensor<Q::T, Q::B>,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let (h, hd) = (self.num_heads, self.head_dim);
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

/// A step's input, from the previous text token and one latent frame, and the text head.
///
/// The audio-token input of the training model is masked: it is zero on every step but the
/// first, which carries the initial token's embeddings (`initial_audio_embedding`). The summed
/// conditioners are a per-stream constant (`condition_sum`), precomputed at export.
pub(crate) struct TextIo<Q: BackendQ> {
    text_emb: Embedding<Q::T, Q::B>,
    /// Projects a low-rank text table up to the model's width.
    text_emb_proj: Option<Q::LinearQ>,
    cond_proj: Q::LinearQ,
    cond_norm: LayerNorm<Q::T, Q::B>,
    initial_audio: Tensor<Q::T, Q::B>,
    condition_sum: Tensor<Q::T, Q::B>,
    out_norm: RmsNorm<Q::T, Q::B>,
    text_linear: Q::LinearQ,
}

impl<Q: BackendQ> TextIo<Q> {
    /// `card` text tokens (the input table has one more row, the initial token), `latent`-wide
    /// frames, and a text table `low_rank` wide when it has one.
    pub(crate) fn load(
        vb: &Path<Q::B>,
        cfg: &LayerConfig,
        card: usize,
        latent: usize,
        low_rank: Option<usize>,
    ) -> Result<Self> {
        let dim = cfg.dim;
        let text_emb = Embedding::load(vb.pp("text_emb"), card + 1, low_rank.unwrap_or(dim))?;
        let text_emb_proj = match low_rank {
            Some(rank) => Some(Q::linear_load(vb.pp("text_emb").pp("low_rank"), rank, dim)?),
            None => None,
        };
        let cond = vb.pp("self_wav");
        Ok(Self {
            text_emb,
            text_emb_proj,
            cond_proj: Q::linear_load(cond.pp("output_proj"), latent, dim)?,
            cond_norm: LayerNorm::load(cond.pp("output_norm"), dim, 1e-5)?,
            initial_audio: vb.tensor("initial_audio_embedding", (dim,))?.reshape((1, 1, dim))?,
            condition_sum: vb.tensor("condition_sum", (dim,))?.reshape((1, 1, dim))?,
            out_norm: rms_norm(&vb.pp("out_norm"), dim, cfg.norm_eps)?,
            text_linear: Q::linear_load(vb.pp("text_linear"), dim, card)?,
        })
    }

    /// The input of step `step`, `[1, 1, dim]`, from the token before it and the step's latent
    /// frame `[1, 1, latent]`.
    pub(crate) fn input(
        &self,
        prev_token: u32,
        step: usize,
        latent: &Tensor<Q::T, Q::B>,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let token = Tensor::from_vec(vec![prev_token as i64], (1, 1), latent.device())?;
        let mut x = self.text_emb.forward(&token)?;
        if let Some(proj) = &self.text_emb_proj {
            x = proj.forward(&x)?;
        }
        if step == 0 {
            x = x.add(&self.initial_audio)?;
        }
        x = x.add(&self.condition_sum)?;
        x.add(&self.cond_norm.forward(&self.cond_proj.forward(latent)?)?)
    }

    /// The text logits `[1, 1, card]` of the last layer's output.
    pub(crate) fn head(&self, x: &Tensor<Q::T, Q::B>) -> Result<Tensor<Q::T, Q::B>> {
        self.text_linear.forward(&self.out_norm.forward(x)?)
    }
}
