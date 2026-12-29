//! Run Graphon, streaming speech-to-text, through Core ML with both its halves on the Neural
//! Engine.
//!
//! Two fp16 graphs, exported once per checkpoint ([`write_bundle`]) and run in turn for every
//! 80 ms step:
//! - [`encoder`]: a step's samples to the vector the decoder adds to its input. It is Gemimi (the
//!   SEANet convolutions, the encoder transformer and the latent head) and the decoder's
//!   conditioner behind it.
//! - [`trunk`]: that vector plus the previous text token's embedding to the text logits, and the
//!   voice activity probabilities when the export has those heads.
//!
//! They keep to what `phonon::flow_lm` found the Neural Engine needs: static shapes, no Core ML
//! state, rank 4 at most. The host keeps the state ([`stream`]): the convolutions' left contexts,
//! which each call returns for the next one, and a ring of keys and values per transformer, of
//! which a call returns only its new rows. [`driver`] is the Core ML side of it.

pub mod activation;
pub mod encoder;
pub mod stream;
pub mod trunk;

#[cfg(target_vendor = "apple")]
pub mod driver;

use crate::mil::{Builder, DType, Var};
use crate::package::write_mlpackage_with_weights;
use crate::phonon::flow_lm::{ring_attention, rope_half};
use crate::weights::Weights;
use ::graphon::config::Config;
use safetensors::tensor::{Dtype, TensorView};
use std::path::Path;

/// `model` in a Graphon bundle's `bundle.json`.
pub const MODEL: &str = "graphon";
pub const ENCODER: &str = "encoder";
pub const TRUNK: &str = "trunk";
/// The host's tensors: the text table at the decoder's width and the two constants of its input.
pub const HOST: &str = "host.safetensors";

const FP: DType = DType::Fp16;

/// A weight of the shape the config implies; one of any other shape is an error.
fn w(b: &mut Builder, wt: &Weights, name: &str, shape: &[usize]) -> Result<Var, String> {
    Ok(b.weight(checked(wt, name, shape)?, shape))
}

fn checked<'a>(wt: &'a Weights, name: &str, shape: &[usize]) -> Result<&'a [f32], String> {
    let (got, data) = wt.get(name)?;
    // moshi stores some vectors with leading axes of one.
    let vector = shape.len() == 1 && data.len() == shape[0];
    if got != shape && !vector {
        return Err(format!("{name} is {got:?}, the config wants {shape:?}"));
    }
    Ok(data)
}

/// What the factors of small products are scaled up by, and the results back down.
///
/// Inside a matrix product or a convolution the Neural Engine drops the products below about
/// 2^-15, which fp16 itself still holds. A small input times a small weight is then lost however
/// many of them there are to add up: up to 3% of a layer's output on speech, and most of what the
/// voice activity probabilities were off by. 32 clears that, and leaves results up to 2047 in
/// range; the largest seen on speech is near 110.
const UP: f32 = 32.0;

fn times(b: &mut Builder, x: &Var, by: f32) -> Var {
    let by = b.scalar_f32(by);
    b.mul(x, &by, &x.shape)
}

/// A linear without bias, its weights stored [`UP`] times larger.
fn linear(b: &mut Builder, x: &Var, weight: &[f32], shape: [usize; 2], out: &[usize]) -> Var {
    let weight: Vec<f32> = weight.iter().map(|v| v * UP).collect();
    let weight = b.weight(&weight, &shape);
    let y = b.linear(x, &weight, None, out);
    times(b, &y, 1.0 / UP)
}

/// `x * alpha / sqrt(mean(x^2) + eps)` over the last axis.
///
/// The decoder's activations pass 256, whose square is past fp16's range, so `x` is scaled to at
/// most 1 first, and `eps` with it. The scale has a floor, which keeps `eps` in range too.
fn rms_norm(b: &mut Builder, x: &Var, alpha: &Var, eps: f32) -> Var {
    let sh = x.shape.clone();
    let mut one = sh.clone();
    *one.last_mut().expect("rms_norm of a scalar") = 1;
    let abs = b.unary("abs", x);
    let max = b.reduce("reduce_max", &abs, &[-1], true, &one);
    let floor = b.scalar_f32(1.0 / 16.0);
    let max = b.maximum(&max, &floor, &one);
    let y = b.div(x, &max, &sh);
    let sq = b.mul(&y, &y, &sh);
    let ms = b.reduce("reduce_mean", &sq, &[-1], true, &one);
    let e = b.scalar_f32(eps.sqrt());
    let e = b.div(&e, &max, &one);
    let e = b.mul(&e, &e, &one);
    let ms = b.add(&ms, &e, &one);
    let rms = b.unary("sqrt", &ms);
    let y = b.div(&y, &rms, &sh);
    b.mul(&y, alpha, &sh)
}

/// A layer norm for activations of any size, through [`rms_norm`]: Core ML's own squares its
/// input as it is, which only suits those that stay small, as Gemimi's do.
fn layer_norm(b: &mut Builder, x: &Var, gamma: &Var, beta: &Var) -> Var {
    let sh = x.shape.clone();
    let mut one = sh.clone();
    *one.last_mut().expect("layer_norm of a scalar") = 1;
    let mean = b.reduce("reduce_mean", x, &[-1], true, &one);
    let x = b.sub(x, &mean, &sh);
    let x = rms_norm(b, &x, gamma, 1e-5);
    b.add(&x, beta, &sh)
}

/// The attention of one graph's transformer over its ring: the inputs every layer shares, and
/// the rows each adds.
struct Attention {
    layers: usize,
    heads: usize,
    hd: usize,
    ctx: usize,
    t: usize,
    cos: Var,
    sin: Var,
    mask: Var,
    scale: Var,
    k_all: Var,
    v_all: Var,
    rows: [Vec<Var>; 2],
}

impl Attention {
    /// Declares the inputs, for `t` new positions against `ctx` past ones.
    fn new(
        b: &mut Builder,
        (layers, heads, hd): (usize, usize, usize),
        ctx: usize,
        t: usize,
    ) -> Self {
        let ring = [layers, heads, ctx, hd];
        Self {
            layers,
            heads,
            hd,
            ctx,
            t,
            cos: b.input("cos", FP, &[1, 1, t, hd / 2]),
            sin: b.input("sin", FP, &[1, 1, t, hd / 2]),
            mask: b.input("mask", FP, &[1, 1, t, ctx + t]),
            scale: b.scalar_f32((hd as f32).powf(-0.5)),
            k_all: b.input("k_all_in", FP, &ring),
            v_all: b.input("v_all_in", FP, &ring),
            rows: [Vec::new(), Vec::new()],
        }
    }

    /// Layer `i`, `[1, t, 3 * heads * hd]` projections in and `[1, t, heads * hd]` out, which is
    /// [`UP`] times too large for the output projection's sake, as the ring's values are. `norms`
    /// are the RMS norms of the queries and keys, when it has them. rope rotates the first half
    /// of a head's channels against the second.
    fn layer(
        &mut self,
        b: &mut Builder,
        i: usize,
        qkv: &Var,
        norms: Option<(&Var, &Var, f32)>,
    ) -> Var {
        let (heads, hd, t) = (self.heads, self.hd, self.t);
        let d = heads * hd;
        let sh = [1, heads, t, hd];
        let part = |b: &mut Builder, k: usize| {
            let (from, to) = ((k * d) as i32, ((k + 1) * d) as i32);
            let s = b.slice(qkv, &[0, 0, from], &[1, t as i32, to], &[1, t, d]);
            let r = b.reshape(&s, &[1, t, heads, hd]);
            b.transpose(&r, &[0, 2, 1, 3], &sh)
        };
        let (mut q, mut k, v) = (part(b, 0), part(b, 1), part(b, 2));
        let v = times(b, &v, UP);
        if let Some((q_alpha, k_alpha, eps)) = norms {
            q = rms_norm(b, &q, q_alpha, eps);
            k = rms_norm(b, &k, k_alpha, eps);
        }
        let q = rope_half(b, &q, &self.cos, &self.sin, heads, t, hd);
        let k = rope_half(b, &k, &self.cos, &self.sin, heads, t, hd);
        let o = ring_attention(
            b,
            (heads, self.ctx, t, hd),
            i,
            (&q, &k, &v),
            (&self.mask, &self.scale),
            (&self.k_all, &self.v_all),
        );
        self.rows[0].push(k);
        self.rows[1].push(v);
        let o = b.transpose(&o, &[0, 2, 1, 3], &[1, t, heads, hd]);
        b.reshape(&o, &[1, t, d])
    }

    /// Every layer's new keys and values, as the outputs `k_new` and `v_new`.
    fn finish(self, b: &mut Builder) -> [Var; 2] {
        let sh = [self.layers, self.heads, self.t, self.hd];
        let [k, v] = self.rows;
        [(k, "k_new"), (v, "v_new")].map(|(rows, name)| {
            let all = b.concat(&rows.iter().collect::<Vec<_>>(), 0, &sh);
            b.alias(&all, name)
        })
    }
}

/// What the graphs need of the config beyond what the weights' shapes check.
pub fn check(cfg: &Config) -> Result<(), String> {
    let (g, t) = (&cfg.gemimi, &cfg.trunk);
    let hop: usize = g.ratios.iter().product();
    if hop * g.latent_stack != cfg.frame_size() || cfg.frame_size() == 0 {
        return Err("the encoder's frame is not the config's frame_rate".into());
    }
    let (d, heads) = (g.transformer_d_model, g.transformer_num_heads);
    if heads == 0 || !d.is_multiple_of(heads) || !(d / heads).is_multiple_of(2) {
        return Err("gemimi's width does not split into even attention heads".into());
    }
    if t.num_kv_heads != t.layer.num_heads || !t.layer.head_dim.is_multiple_of(2) {
        return Err("the trunk needs as many key as query heads, of an even width".into());
    }
    if g.transformer_context == 0 || t.layer.context == 0 {
        return Err("both transformers need a positive context".into());
    }
    if g.transformer_num_layers == 0 || t.num_layers == 0 {
        return Err("both transformers need at least one layer".into());
    }
    if g.channels != 1 || g.compress == 0 {
        return Err("the encoder must take mono audio and compress by at least 1".into());
    }
    Ok(())
}

/// Write the graphs and the host's tensors into `out`, from the weights of an export's `model`
/// and `gemimi` files. The caller adds the export's `config.json` and `tokenizer.json`, which
/// the runtime reads as they are, and a `bundle.json`.
pub fn write_bundle(
    out: &Path,
    cfg: &Config,
    model: &Weights,
    gemimi: &Weights,
) -> Result<(), String> {
    check(cfg)?;
    let write = |name: &str, (spec, blob): crate::mil::Built| {
        write_mlpackage_with_weights(&out.join(format!("{name}.mlpackage")), &spec, blob)
            .map_err(|e| format!("writing {name}: {e}"))
    };
    write(ENCODER, encoder::build(cfg, model, gemimi)?)?;
    write(TRUNK, trunk::build(cfg, model)?)?;

    let dim = cfg.trunk.layer.dim;
    let rows = cfg.text.card + 1;
    let table = match cfg.trunk.text_emb_low_rank {
        None => checked(model, "text_emb.weight", &[rows, dim])?.to_vec(),
        Some(rank) => {
            let table = checked(model, "text_emb.weight", &[rows, rank])?;
            let proj = checked(model, "text_emb.low_rank.weight", &[dim, rank])?;
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
            table.chunks(rank).flat_map(|r| proj.chunks(rank).map(move |p| dot(r, p))).collect()
        }
    };
    // The table is by far the largest, and its rows end up in fp16 anyway.
    let table: Vec<u8> = table.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
    let f32s = |name: &str| -> Result<Vec<u8>, String> {
        Ok(checked(model, name, &[dim])?.iter().flat_map(|v| v.to_le_bytes()).collect())
    };
    let (initial, sum) = (f32s("initial_audio_embedding")?, f32s("condition_sum")?);
    let view = |dt, shape: &[usize], bytes| {
        TensorView::new(dt, shape.to_vec(), bytes).map_err(|e| e.to_string())
    };
    let views = [
        ("text_emb", view(Dtype::F16, &[rows, dim], &table)?),
        ("initial_audio_embedding", view(Dtype::F32, &[dim], &initial)?),
        ("condition_sum", view(Dtype::F32, &[dim], &sum)?),
    ];
    safetensors::serialize_to_file(views, None, &out.join(HOST)).map_err(|e| format!("{HOST}: {e}"))
}
