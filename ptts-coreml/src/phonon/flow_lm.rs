//! Build the flow LM graph: one call of `t` positions against a host-managed ring KV cache.
//!
//! `emb -> transformer layers -> out_norm -> (eos logit, flow_net sample)`, plus each layer's
//! new K and V rows. At `t = 1` (`step`), it uses split attention (computing the current token's
//! attention contribution separately so the 15-22 MB KV cache is never concatenated/copied on the
//! ANE) and runs the EOS and flow heads. Prefill functions (`prefill` at `prefill_len`, plus
//! shorter buckets like `prefill_32` and `prefill_64` for fast TTFA on short/medium prompts) omit
//! the unused heads and share one deduplicated copy of the weights.
//!
//! Three things keep it on the Neural Engine, and each one fails silently when broken, by
//! planning the whole graph back onto the CPU:
//! - Every shape is static. One symbolic dimension anywhere disqualifies the graph.
//! - No CoreML `state`: a graph containing one does not compile for the ANE at all. The cache is
//!   ordinary I/O instead, held by the host in IOSurface buffers the ANE reads in place.
//! - Nothing above rank 4 in the attention path, which is why rope is half-split (see `rope`)
//!   and QKV is sliced in 3D before reshaping to 4D.
//!
//! It is fp16 throughout, which the ANE requires. rope cos/sin and the attention mask arrive
//! ready-made from the host.

use crate::blob::BlobWriter;
use crate::mil::{Builder, DType, Gelu, Var, program_with_blob};
use crate::weights::Weights;

/// The flow LM's sizes, from the checkpoint's config (`ptts::flow_lm::FlowLMConfig`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub d: usize,
    pub heads: usize,
    /// Width of the attention's queries and output (`attn_dim`, else `d`).
    pub attn: usize,
    /// Key/value heads, each shared by `heads / kv_heads` query heads (`num_kv_heads`, else
    /// `heads`). The graph repeats them, so the cache holds `heads` of them.
    pub kv_heads: usize,
    pub layers: usize,
    pub ff: usize,
    pub ldim: usize,
    /// Width the EOS head and the flow net read, through a `z_proj` from `d` (`z_dim`).
    pub z: Option<usize>,
    pub flow_d: usize,
    pub flow_blocks: usize,
}

impl Dims {
    pub fn hd(&self) -> usize {
        self.attn / self.heads
    }
}

/// How the flow net turns noise into a latent (`ptts::flow_lm::FlowType`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FlowType {
    /// One step from noise to the latent, conditioned on the times 0 and 1.
    #[default]
    Lsd,
    /// One evaluation without time conditions, whose output is the latent.
    Drifting,
    /// One evaluation without time conditions, whose output is added to the noise.
    Pointwise,
}

const FP: DType = DType::Fp16;

pub use crate::mil::Built;

/// Package name of the flow LM against a `ctx`-slot ring, shared by the exporter and the driver.
pub fn package_name(ctx: usize) -> String {
    format!("flow-c{ctx}")
}

/// Package name of the graph for `t` rows, from bundles exported before the two graphs became
/// functions of one package. The driver still loads them.
pub fn legacy_package_name(ctx: usize, t: usize) -> String {
    format!("flow-c{ctx}-t{t}")
}

/// The function that takes one row, the decode step, and the program's default.
pub const STEP: &str = "step";
/// The function that takes `prefill_len` rows, the full batched text prefill.
pub const PREFILL: &str = "prefill";
/// Shorter prefill bucket row counts exported alongside `PREFILL` when smaller than `prefill_len`,
/// so short and medium prompts avoid paying for 200 padded rows on TTFA.
pub const PREFILL_BUCKETS: &[usize] = &[32, 64];

/// Function name for a shorter prefill bucket of `t` rows.
pub fn prefill_bucket_name(t: usize) -> String {
    format!("prefill_{t}")
}

/// Rows of a transformer weight that share a table of 256 values.
const PALETTE_ROWS: usize = 16;

fn w(b: &mut Builder, wt: &Weights, name: &str) -> Result<Var, String> {
    let (shape, data) = wt.get(name)?;
    Ok(b.weight(data, shape))
}

/// The weight of a transformer linear, one of those a q8_0 GGUF quantizes: 8 bits per value here
/// too, as indices into tables of fp16 values. The Neural Engine runs these faster than fp16
/// weights, and gains nothing from q8_0's own blocks and scales.
fn w8(b: &mut Builder, data: &[f32], shape: &[usize]) -> Var {
    match shape[0].is_multiple_of(PALETTE_ROWS) {
        true => b.const_lut8(data, shape, PALETTE_ROWS),
        false => b.weight(data, shape),
    }
}

/// Rope on a half-split layout: the first `hd/2` channels rotate against the second half.
///
/// The checkpoint stores rope in the interleaved convention -- adjacent pairs -- which needs a
/// rank-5 reshape to express, and the Neural Engine tops out at rank 4. `permute_rope_rows_raw`
/// reorders the q and k projection rows once at build time so the projection lands in half-split
/// order instead. Attention is unchanged: the same permutation applied to q and k cancels in
/// `q . k^T`, and v is left alone, so `out_proj` still sees v-space.
///
/// `cos`/`sin` are `[1, 1, t, hd/2]`, one entry per rotating pair.
pub(crate) fn rope_half(
    b: &mut Builder,
    x: &Var,
    cos: &Var,
    sin: &Var,
    heads: usize,
    t: usize,
    hd: usize,
) -> Var {
    let (p, hi_, ti) = (hd / 2, heads as i32, t as i32);
    let lo = b.slice_masked(
        x,
        &[0, 0, 0, 0],
        &[1, hi_, ti, p as i32],
        &[true, true, true, false],
        &[true, true, true, false],
        &[1, heads, t, p],
    );
    let hi = b.slice_masked(
        x,
        &[0, 0, 0, p as i32],
        &[1, hi_, ti, hd as i32],
        &[true, true, true, false],
        &[true, true, true, false],
        &[1, heads, t, p],
    );
    let lc = b.mul(&lo, cos, &[1, heads, t, p]);
    let hs = b.mul(&hi, sin, &[1, heads, t, p]);
    let out_lo = b.sub(&lc, &hs, &[1, heads, t, p]);
    let ls = b.mul(&lo, sin, &[1, heads, t, p]);
    let hc = b.mul(&hi, cos, &[1, heads, t, p]);
    let out_hi = b.add(&ls, &hc, &[1, heads, t, p]);
    b.concat(&[&out_lo, &out_hi], 3, &[1, heads, t, hd])
}

fn rope(dm: &Dims, b: &mut Builder, x: &Var, cos: &Var, sin: &Var, t: usize) -> Var {
    rope_half(b, x, cos, sin, dm.heads, t, dm.hd())
}

/// Reorder the q and k rows of a fused `in_proj` from interleaved to half-split rope order.
///
/// Row `h*HD + 2i` moves to `h*HD + i`, and `h*HD + 2i+1` to `h*HD + HD/2 + i`, per head. The v
/// third is untouched.
pub(crate) fn permute_rope_rows_raw(heads: usize, attn: usize, w: &[f32], cols: usize) -> Vec<f32> {
    let hd = attn / heads;
    let half = hd / 2;
    let mut out = w.to_vec();
    for part in 0..2 {
        // q occupies rows [0, A), k occupies [A, 2A); v stays as it is.
        let base = part * attn;
        for h in 0..heads {
            for i in 0..half {
                let src_lo = (base + h * hd + 2 * i) * cols;
                let src_hi = (base + h * hd + 2 * i + 1) * cols;
                let dst_lo = (base + h * hd + i) * cols;
                let dst_hi = (base + h * hd + half + i) * cols;
                out[dst_lo..dst_lo + cols].copy_from_slice(&w[src_lo..src_lo + cols]);
                out[dst_hi..dst_hi + cols].copy_from_slice(&w[src_hi..src_hi + cols]);
            }
        }
    }
    out
}

fn permute_rope_rows(dm: &Dims, w: &[f32], cols: usize) -> Vec<f32> {
    permute_rope_rows_raw(dm.heads, dm.attn, w, cols)
}

/// Repeat the k and v rows of a fused `in_proj` once for each query head sharing them, in
/// `repeat_interleave` order, so the graph and the cache see one k/v head per query head, as
/// ptts caches them. With as many k/v heads as query heads, the rows are unchanged.
fn repeat_kv_rows(dm: &Dims, w: &[f32], cols: usize) -> Vec<f32> {
    let (hd, group) = (dm.hd(), dm.heads / dm.kv_heads);
    let mut out = w[..dm.attn * cols].to_vec();
    for part in 0..2 {
        let base = dm.attn + part * dm.kv_heads * hd;
        for h in 0..dm.heads {
            let src = (base + h / group * hd) * cols;
            out.extend_from_slice(&w[src..src + hd * cols]);
        }
    }
    out
}

/// Attention of `t` new rows, `[1, H, t, HD]` queries, keys and values, over layer `i` of the
/// stacked `[L, H, ctx, HD]` ring buffers and over each other. `mask` is `[1, 1, t, ctx + t]`,
/// the ring's slots first, and `sc` scales the queries.
pub(crate) fn ring_attention(
    b: &mut Builder,
    (heads, ctx, t, hd): (usize, usize, usize, usize),
    i: usize,
    (q, k, v): (&Var, &Var, &Var),
    (mask, sc): (&Var, &Var),
    (k_all, v_all): (&Var, &Var),
) -> Var {
    let (hi_, ctxi) = (heads as i32, ctx as i32);
    // One stacked buffer for all layers rather than one per layer: binding 48 buffers a call
    // cost 0.31 ms on the M5 ANE against 4, and the phone showed the same ratio.
    let (i0, i1) = (i as i32, i as i32 + 1);
    let sl = |b: &mut Builder, arr: &Var| {
        b.slice_masked(
            arr,
            &[i0, 0, 0, 0],
            &[i1, 0, 0, 0],
            &[false, true, true, true],
            &[false, true, true, true],
            &[1, heads, ctx, hd],
        )
    };
    let (kc, vc) = (sl(b, k_all), sl(b, v_all));

    let aw = ctx + t;
    let qs = b.mul(q, sc, &[1, heads, t, hd]);
    if t == 1 {
        // Split attention for decode (`t = 1`): attend over the ring slice directly and compute
        // the current token's self-attention via elementwise ops (`mul` + `reduce_sum`), avoiding
        // concatenating the 15-22 MB KV cache on every layer.
        let att_past = b.matmul(&qs, &kc, true, &[1, heads, 1, ctx]);
        let prod = b.mul(&qs, k, &[1, heads, 1, hd]);
        let att_cur = b.reduce_sum(&prod, &[-1], true, &[1, heads, 1, 1]);
        let att = b.concat(&[&att_past, &att_cur], 3, &[1, heads, 1, aw]);
        let att = b.add(&att, mask, &[1, heads, 1, aw]);
        let probs = b.softmax(&att, -1);
        let p_past = b.slice_masked(
            &probs,
            &[0, 0, 0, 0],
            &[1, hi_, 1, ctxi],
            &[true, true, true, false],
            &[true, true, true, false],
            &[1, heads, 1, ctx],
        );
        let p_cur = b.slice_masked(
            &probs,
            &[0, 0, 0, ctxi],
            &[1, hi_, 1, aw as i32],
            &[true, true, true, false],
            &[true, true, true, false],
            &[1, heads, 1, 1],
        );
        let o_past = b.matmul(&p_past, &vc, false, &[1, heads, 1, hd]);
        let o_cur = b.mul(&p_cur, v, &[1, heads, 1, hd]);
        b.add(&o_past, &o_cur, &[1, heads, 1, hd])
    } else {
        // For batched prefill (`t > 1`), concatenating K/V is cheaper than concatenating and
        // slicing the `[1, H, t, ctx + t]` attention matrix.
        let katt = b.concat(&[&kc, k], 2, &[1, heads, aw, hd]);
        let vatt = b.concat(&[&vc, v], 2, &[1, heads, aw, hd]);
        let att = b.matmul(&qs, &katt, true, &[1, heads, t, aw]);
        let att = b.add(&att, mask, &[1, heads, t, aw]);
        let att = b.softmax(&att, -1);
        b.matmul(&att, &vatt, false, &[1, heads, t, hd])
    }
}

/// One transformer layer. `k_all`/`v_all` are the stacked `[L, H, ctx, HD]` ring buffers; this
/// layer's new K and V rows are pushed onto `rows` for the graph's outputs.
#[allow(clippy::too_many_arguments)]
fn layer(
    dm: &Dims,
    b: &mut Builder,
    wt: &Weights,
    i: usize,
    x: &Var,
    (cos, sin, mask, sc): (&Var, &Var, &Var, &Var),
    (k_all, v_all): (&Var, &Var),
    rows: &mut Vec<Var>,
    ctx: usize,
    t: usize,
    gelu: Gelu,
) -> Result<Var, String> {
    let p = format!("flow_lm.transformer.layers.{i}");
    let (ai, ti) = (dm.attn as i32, t as i32);

    let n1w = w(b, wt, &format!("{p}.norm1.weight"))?;
    let n1b = w(b, wt, &format!("{p}.norm1.bias"))?;
    let h = b.layer_norm(x, &n1w, &n1b, 1e-5);
    let inw = {
        let (shape, data) = wt.get(&format!("{p}.self_attn.in_proj.weight"))?;
        let rows = repeat_kv_rows(dm, data, shape[1]);
        w8(b, &permute_rope_rows(dm, &rows, shape[1]), &[3 * dm.attn, shape[1]])
    };
    let qkv = b.linear(&h, &inw, None, &[1, t, 3 * dm.attn]);
    // Split Q, K, V in 3D then reshape/transpose to 4D, keeping every op strictly <= rank 4.
    let part = |b: &mut Builder, k: i32| {
        let s = b.slice_masked(
            &qkv,
            &[0, 0, k * ai],
            &[1, ti, (k + 1) * ai],
            &[true, true, false],
            &[true, true, false],
            &[1, t, dm.attn],
        );
        let r = b.reshape(&s, &[1, t, dm.heads, dm.hd()]);
        b.transpose(&r, &[0, 2, 1, 3], &[1, dm.heads, t, dm.hd()])
    };
    let q0 = part(b, 0);
    let k0 = part(b, 1);
    let v = part(b, 2);
    let q = rope(dm, b, &q0, cos, sin, t);
    let k = rope(dm, b, &k0, cos, sin, t);

    rows.push(k.clone());
    rows.push(v.clone());
    let sizes = (dm.heads, ctx, t, dm.hd());
    let o = ring_attention(b, sizes, i, (&q, &k, &v), (mask, sc), (k_all, v_all));
    let o = b.transpose(&o, &[0, 2, 1, 3], &[1, t, dm.heads, dm.hd()]);
    let o = b.reshape(&o, &[1, t, dm.attn]);
    let (shape, data) = wt.get(&format!("{p}.self_attn.out_proj.weight"))?;
    let ow = w8(b, data, shape);
    let o = b.linear(&o, &ow, None, &[1, t, dm.d]);
    let x = b.add(x, &o, &[1, t, dm.d]);

    let n2w = w(b, wt, &format!("{p}.norm2.weight"))?;
    let n2b = w(b, wt, &format!("{p}.norm2.bias"))?;
    let h = b.layer_norm(&x, &n2w, &n2b, 1e-5);
    let (shape, data) = wt.get(&format!("{p}.linear1.weight"))?;
    let l1 = w8(b, data, shape);
    let (shape, data) = wt.get(&format!("{p}.linear2.weight"))?;
    let l2 = w8(b, data, shape);
    let h = b.linear(&h, &l1, None, &[1, t, dm.ff]);
    let h = b.gelu(&h, gelu);
    let h = b.linear(&h, &l2, None, &[1, t, dm.d]);
    Ok(b.add(&x, &h, &[1, t, dm.d]))
}

/// The norm closing each time embedder, as the checkpoint was trained with
/// (`ptts::flow_lm::TimeRmsNorm`, `flow_lm.time_rms_norm` in its config).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TimeNorm {
    /// `h * a / sqrt(mean(h^2) + eps)`, uncentred, as audiocraft computes it.
    Rms,
    /// `h * a / sqrt(var(h) + eps)`, the variance centred and unbiased, as pocket-tts computes
    /// it. The mean is still not subtracted from `h`.
    #[default]
    RmsVar,
}

/// `TimestepEmbedder` at a fixed time, in f32 on the host: the step always goes from s = 0 to
/// t = 1, so the embedding is a constant of the checkpoint and the graph only needs its value.
/// It ends in `norm`, which has to be the one the checkpoint was trained with: the two only
/// agree when the mean is near zero, true enough for one checkpoint to look exact and wrong for
/// another.
fn time_embed(wt: &Weights, idx: usize, t: f32, norm: TimeNorm) -> Result<Vec<f32>, String> {
    let p = format!("flow_lm.flow_net.time_embed.{idx}");
    let freqs = wt.data(&format!("{p}.freqs"))?;
    let mut x: Vec<f32> = freqs.iter().map(|f| (t * f).cos()).collect();
    x.extend(freqs.iter().map(|f| (t * f).sin()));
    let linear = |x: &[f32], name: &str| -> Result<Vec<f32>, String> {
        let (shape, w) = wt.get(&format!("{p}.{name}.weight"))?;
        let b = wt.data(&format!("{p}.{name}.bias"))?;
        let cols = shape[1];
        Ok((0..shape[0])
            .map(|o| {
                b[o] + w[o * cols..(o + 1) * cols].iter().zip(x).map(|(a, b)| a * b).sum::<f32>()
            })
            .collect())
    };
    let h: Vec<f32> = linear(&x, "mlp.0")?.iter().map(|v| v / (1.0 + (-v).exp())).collect();
    let h = linear(&h, "mlp.2")?;
    let n = h.len() as f32;
    let ms = match norm {
        TimeNorm::Rms => h.iter().map(|v| v * v).sum::<f32>() / n,
        TimeNorm::RmsVar => {
            let mean = h.iter().sum::<f32>() / n;
            h.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (n - 1.0)
        }
    };
    let inv = 1.0 / (ms + 1e-5).sqrt();
    let alpha = wt.data(&format!("{p}.mlp.3.alpha"))?;
    Ok(h.iter().zip(alpha).map(|(v, a)| v * inv * a).collect())
}

fn modulate(b: &mut Builder, x: &Var, shift: &Var, scale: &Var, n: usize) -> Var {
    let one = b.scalar_f32(1.0);
    let s = b.add(scale, &one, &[1, n]);
    let x = b.mul(x, &s, &[1, n]);
    b.add(&x, shift, &[1, n])
}

fn flow_net(
    dm: &Dims,
    b: &mut Builder,
    wt: &Weights,
    cond: &Var,
    noise: &Var,
    time_norm: TimeNorm,
    flow: FlowType,
) -> Result<Var, String> {
    let p = "flow_lm.flow_net";
    let iw = w(b, wt, &format!("{p}.input_proj.weight"))?;
    let ib = w(b, wt, &format!("{p}.input_proj.bias"))?;
    let mut x = b.linear(noise, &iw, Some(&ib), &[1, dm.flow_d]);
    // The two time conditions averaged, as `SimpleMLPAdaLN::time_embedding` does. The
    // one-evaluation heads have none.
    let ts = match flow {
        FlowType::Lsd => {
            let (t0, t1) = (time_embed(wt, 0, 0.0, time_norm)?, time_embed(wt, 1, 1.0, time_norm)?);
            let ts: Vec<f32> = t0.iter().zip(&t1).map(|(a, b)| (a + b) * 0.5).collect();
            Some(b.const_f32(&ts, &[1, dm.flow_d]))
        }
        FlowType::Drifting | FlowType::Pointwise => None,
    };
    let cw = w(b, wt, &format!("{p}.cond_embed.weight"))?;
    let cb = w(b, wt, &format!("{p}.cond_embed.bias"))?;
    let c = b.linear(cond, &cw, Some(&cb), &[1, dm.flow_d]);
    let y = match ts {
        Some(ts) => b.add(&ts, &c, &[1, dm.flow_d]),
        None => c,
    };
    // Every block and the final layer modulate from `silu(y)`; compute it once.
    let ys = b.silu(&y);
    let fd = dm.flow_d as i32;

    for i in 0..dm.flow_blocks {
        let q = format!("{p}.res_blocks.{i}");
        let aw = w(b, wt, &format!("{q}.adaLN_modulation.1.weight"))?;
        let ab = w(b, wt, &format!("{q}.adaLN_modulation.1.bias"))?;
        let ada = b.linear(&ys, &aw, Some(&ab), &[1, 3 * dm.flow_d]);
        let shift = b.slice(&ada, &[0, 0], &[1, fd], &[1, dm.flow_d]);
        let scale = b.slice(&ada, &[0, fd], &[1, 2 * fd], &[1, dm.flow_d]);
        let gate = b.slice(&ada, &[0, 2 * fd], &[1, 3 * fd], &[1, dm.flow_d]);
        let lw = w(b, wt, &format!("{q}.in_ln.weight"))?;
        let lb = w(b, wt, &format!("{q}.in_ln.bias"))?;
        let h = b.layer_norm(&x, &lw, &lb, 1e-6);
        let h = modulate(b, &h, &shift, &scale, dm.flow_d);
        let m0 = w(b, wt, &format!("{q}.mlp.0.weight"))?;
        let m0b = w(b, wt, &format!("{q}.mlp.0.bias"))?;
        let h = b.linear(&h, &m0, Some(&m0b), &[1, dm.flow_d]);
        let h = b.silu(&h);
        let m2 = w(b, wt, &format!("{q}.mlp.2.weight"))?;
        let m2b = w(b, wt, &format!("{q}.mlp.2.bias"))?;
        let h = b.linear(&h, &m2, Some(&m2b), &[1, dm.flow_d]);
        let h = b.mul(&gate, &h, &[1, dm.flow_d]);
        x = b.add(&x, &h, &[1, dm.flow_d]);
    }

    let q = format!("{p}.final_layer");
    let aw = w(b, wt, &format!("{q}.adaLN_modulation.1.weight"))?;
    let ab = w(b, wt, &format!("{q}.adaLN_modulation.1.bias"))?;
    let ada = b.linear(&ys, &aw, Some(&ab), &[1, 2 * dm.flow_d]);
    let shift = b.slice(&ada, &[0, 0], &[1, fd], &[1, dm.flow_d]);
    let scale = b.slice(&ada, &[0, fd], &[1, 2 * fd], &[1, dm.flow_d]);
    let ones = b.const_f32(&vec![1f32; dm.flow_d], &[dm.flow_d]);
    let zeros = b.const_f32(&vec![0f32; dm.flow_d], &[dm.flow_d]);
    let h = b.layer_norm(&x, &ones, &zeros, 1e-6);
    let h = modulate(b, &h, &shift, &scale, dm.flow_d);
    let fw = w(b, wt, &format!("{q}.linear.weight"))?;
    let fb = w(b, wt, &format!("{q}.linear.bias"))?;
    Ok(b.linear(&h, &fw, Some(&fb), &[1, dm.ldim]))
}

/// The flow LM program: `STEP` (1 row, with EOS + flow head), `PREFILL` (`prefill_len` rows,
/// transformer-only), and shorter prefill buckets (`prefill_32`, `prefill_64`) where smaller than
/// `prefill_len`, all sharing one deduplicated `weight.bin`.
pub fn build(
    wt: &Weights,
    dm: &Dims,
    ctx: usize,
    prefill_len: usize,
    time_norm: TimeNorm,
    gelu: Gelu,
    flow: FlowType,
) -> Result<Built, String> {
    let mut blob = BlobWriter::new();
    let mut funcs = Vec::new();
    let (desc, func, next_blob) =
        build_fn(STEP, blob, wt, dm, ctx, 1, time_norm, gelu, flow, true)?;
    funcs.push((desc, func));
    blob = next_blob;

    for &bt in PREFILL_BUCKETS {
        if bt < prefill_len {
            let name = prefill_bucket_name(bt);
            let (desc, func, next_blob) =
                build_fn(&name, blob, wt, dm, ctx, bt, time_norm, gelu, flow, false)?;
            funcs.push((desc, func));
            blob = next_blob;
        }
    }

    let (desc, func, next_blob) =
        build_fn(PREFILL, blob, wt, dm, ctx, prefill_len, time_norm, gelu, flow, false)?;
    funcs.push((desc, func));
    blob = next_blob;

    program_with_blob(funcs, blob)
}

/// The step graph alone, as a single-function package, for a checkpoint with no text to
/// prefill.
pub fn build_step(
    wt: &Weights,
    dm: &Dims,
    ctx: usize,
    time_norm: TimeNorm,
    gelu: Gelu,
    flow: FlowType,
) -> Result<Built, String> {
    let b = build_graph(BlobWriter::new(), wt, dm, ctx, 1, time_norm, gelu, flow, true)?;
    let (b, outs) = b;
    let out_refs: Vec<&Var> = outs.iter().collect();
    Ok(b.finish_with_weights(&out_refs))
}

#[allow(clippy::too_many_arguments)]
fn build_fn(
    name: &str,
    blob: BlobWriter,
    wt: &Weights,
    dm: &Dims,
    ctx: usize,
    t: usize,
    time_norm: TimeNorm,
    gelu: Gelu,
    flow: FlowType,
    include_heads: bool,
) -> Result<
    (
        crate::proto::core_ml::specification::FunctionDescription,
        crate::proto::core_ml::specification::mil_spec::Function,
        BlobWriter,
    ),
    String,
> {
    let (b, outs) = build_graph(blob, wt, dm, ctx, t, time_norm, gelu, flow, include_heads)?;
    let out_refs: Vec<&Var> = outs.iter().collect();
    Ok(b.finish_function(name, &out_refs))
}

/// The flow LM for `t` positions against a `ctx`-slot ring cache.
///
/// When `include_heads` is true (decode step), runs `out_norm`, `out_eos`, and `flow_net` on the
/// final position and emits `(next_latent, eos, k_new, v_new)`. When false (batched text prefill),
/// omits the unused heads and emits only `(k_new, v_new)`.
#[allow(clippy::too_many_arguments)]
fn build_graph(
    blob: BlobWriter,
    wt: &Weights,
    dm: &Dims,
    ctx: usize,
    t: usize,
    time_norm: TimeNorm,
    gelu: Gelu,
    flow: FlowType,
    include_heads: bool,
) -> Result<(Builder, Vec<Var>), String> {
    let mut b = Builder::with_blob(blob).with_float(FP);
    let emb = b.input("emb", FP, &[1, t, dm.d]);
    let cos = b.input("cos", FP, &[1, 1, t, dm.hd() / 2]);
    let sin = b.input("sin", FP, &[1, 1, t, dm.hd() / 2]);
    let mask = b.input("mask", FP, &[1, 1, t, ctx + t]);
    let noise = include_heads.then(|| b.input("noise", FP, &[1, dm.ldim]));
    let k_all = b.input("k_all_in", FP, &[dm.layers, dm.heads, ctx, dm.hd()]);
    let v_all = b.input("v_all_in", FP, &[dm.layers, dm.heads, ctx, dm.hd()]);

    let mut x = emb;
    let mut rows: Vec<Var> = Vec::new();
    let sc = b.scalar_f32((dm.hd() as f32).powf(-0.5));
    for i in 0..dm.layers {
        let (rope, kv) = ((&cos, &sin, &mask, &sc), (&k_all, &v_all));
        x = layer(dm, &mut b, wt, i, &x, rope, kv, &mut rows, ctx, t, gelu)?;
    }

    // Only this call's rows, for every layer: [L, H, t, HD], 18 KB at t = 1.
    let ks: Vec<&Var> = rows.iter().step_by(2).collect();
    let vs: Vec<&Var> = rows.iter().skip(1).step_by(2).collect();
    let k = b.concat(&ks, 0, &[dm.layers, dm.heads, t, dm.hd()]);
    let v = b.concat(&vs, 0, &[dm.layers, dm.heads, t, dm.hd()]);
    let k_new = b.alias(&k, "k_new");
    let v_new = b.alias(&v, "v_new");

    if !include_heads {
        return Ok((b, vec![k_new, v_new]));
    }

    let noise = noise.expect("noise input present when include_heads is true");
    let onw = w(&mut b, wt, "flow_lm.out_norm.weight")?;
    let onb = w(&mut b, wt, "flow_lm.out_norm.bias")?;
    // Only the final position feeds the heads.
    let last = b.slice_tail(&x, 1, 1, &[1, 1, dm.d]);
    let h = b.layer_norm(&last, &onw, &onb, 1e-5);
    let t_out = b.reshape(&h, &[1, dm.d]);
    let t_out = match dm.z {
        Some(z) => {
            let zw = w(&mut b, wt, "flow_lm.z_proj.weight")?;
            b.linear(&t_out, &zw, None, &[1, z])
        }
        None => t_out,
    };

    let ew = w(&mut b, wt, "flow_lm.out_eos.weight")?;
    let eb = w(&mut b, wt, "flow_lm.out_eos.bias")?;
    let eos = b.linear(&t_out, &ew, Some(&eb), &[1, 1]);
    let dir = flow_net(dm, &mut b, wt, &t_out, &noise, time_norm, flow)?;
    // A drifting head's output is the latent; the others' is added to the noise.
    let next = match flow {
        FlowType::Drifting => dir,
        FlowType::Lsd | FlowType::Pointwise => b.add(&noise, &dir, &[1, dm.ldim]),
    };
    let next = b.alias(&next, "next_latent");
    let eos = b.alias(&eos, "eos");
    Ok((b, vec![next, eos, k_new, v_new]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_rows_repeat_for_the_query_heads_sharing_them() {
        // Four query heads of two channels, two k/v heads, one column: each row holds its index.
        let dm = Dims {
            d: 8,
            heads: 4,
            attn: 8,
            kv_heads: 2,
            layers: 1,
            ff: 8,
            ldim: 2,
            z: None,
            flow_d: 4,
            flow_blocks: 1,
        };
        let rows: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let q: Vec<f32> = (0..8).map(|i| i as f32).collect();
        // k is rows 8..12 and v rows 12..16; heads 0 and 1 share the first k/v head.
        let k = [8., 9., 8., 9., 10., 11., 10., 11.];
        let v = [12., 13., 12., 13., 14., 15., 14., 15.];
        assert_eq!(repeat_kv_rows(&dm, &rows, 1), [q, k.to_vec(), v.to_vec()].concat());

        let full = Dims { kv_heads: 4, ..dm };
        let rows: Vec<f32> = (0..24).map(|i| i as f32).collect();
        assert_eq!(repeat_kv_rows(&full, &rows, 1), rows);
    }

    #[test]
    fn both_time_norms_follow_their_formulas() {
        // Zero weights leave `mlp.2`'s bias as the row reaching the norm: one with a clear mean,
        // where centring matters, and alpha = 2.
        let xs = [1.0f32, 2.0, 3.0, 6.0];
        let p = "flow_lm.flow_net.time_embed.0";
        let t = |name: &str, shape: &[usize], data: Vec<f32>| {
            (format!("{p}.{name}"), (shape.to_vec(), data))
        };
        let wt = Weights::from_tensors(
            [
                t("freqs", &[1], vec![0.0]),
                t("mlp.0.weight", &[4, 2], vec![0.0; 8]),
                t("mlp.0.bias", &[4], vec![0.0; 4]),
                t("mlp.2.weight", &[4, 4], vec![0.0; 16]),
                t("mlp.2.bias", &[4], xs.to_vec()),
                t("mlp.3.alpha", &[4], vec![2.0; 4]),
            ]
            .into(),
        );
        let (n, eps) = (4.0f32, 1e-5f32);
        let mean = xs.iter().sum::<f32>() / n;
        let var = xs.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / (n - 1.0);
        let ms = xs.iter().map(|v| v * v).sum::<f32>() / n;
        for (norm, den) in [(TimeNorm::Rms, ms), (TimeNorm::RmsVar, var)] {
            let got = time_embed(&wt, 0, 1.0, norm).unwrap();
            for (g, v) in got.iter().zip(xs) {
                assert!((g - 2.0 * v / (den + eps).sqrt()).abs() < 1e-5, "{norm:?}: {got:?}");
            }
        }
    }
}
