//! The trunk graph: one step of the text decoder, as `graphon::trunk` and `graphon::vad` compute
//! it. The host makes its input from the previous token, so the graph takes no integers.

use super::{Attention, FP, UP, activation, checked, layer_norm, linear, rms_norm, times, w};
use crate::mil::{Builder, Built, Gelu, Var};
use crate::weights::Weights;
use ::graphon::config::{Config, VadConfig};

/// The Neural Engine's largest axis. The text head is wider, so it is cut into outputs
/// `logits_0`, `logits_1`, ... of at most this many tokens each.
pub const MAX_AXIS: usize = 16384;

pub fn build(cfg: &Config, wt: &Weights) -> Result<Built, String> {
    let layer = &cfg.trunk.layer;
    let (d, heads, hd) = (layer.dim, layer.num_heads, layer.head_dim);
    let sh = [1, 1, d];
    let mut b = Builder::new().with_float(FP);
    let b = &mut b;
    let mut x = b.input("emb", FP, &sh);
    let mut attention = Attention::new(b, (cfg.trunk.num_layers, heads, hd), layer.context, 1);
    let mut taps = Vec::new();
    for i in 0..cfg.trunk.num_layers {
        let p = format!("transformer.layers.{i}");
        let alpha = w(b, wt, &format!("{p}.norm1.alpha"), &[d])?;
        let h = rms_norm(b, &x, &alpha, layer.norm_eps);
        let qkv = 3 * heads * hd;
        let in_proj = checked(wt, &format!("{p}.self_attn.in_proj.weight"), &[qkv, d])?;
        let h = linear(b, &h, in_proj, [qkv, d], &[1, 1, qkv]);
        let q_alpha = w(b, wt, &format!("{p}.self_attn.q_norm.alpha"), &[hd])?;
        let k_alpha = w(b, wt, &format!("{p}.self_attn.k_norm.alpha"), &[hd])?;
        let h = attention.layer(b, i, &h, Some((&q_alpha, &k_alpha, layer.qk_norm_eps)));
        let out_proj = w(b, wt, &format!("{p}.self_attn.out_proj.weight"), &[d, heads * hd])?;
        let h = b.linear(&h, &out_proj, None, &sh);
        let h = times(b, &h, 1.0 / UP);
        x = b.add(&x, &h, &sh);

        // A q8_0 file keeps the FFN padded to whole quantization blocks: the width it has.
        let ff = wt.get(&format!("{p}.gating.linear_out.weight"))?.0.last().copied().unwrap_or(0);
        if ff < layer.ffn_hidden {
            return Err(format!("{p}: the FFN is {ff} wide, not {}", layer.ffn_hidden));
        }
        let alpha = w(b, wt, &format!("{p}.norm2.alpha"), &[d])?;
        let h = rms_norm(b, &x, &alpha, layer.norm_eps);
        let gate_in = w(b, wt, &format!("{p}.gating.linear_in.weight"), &[2 * ff, d])?;
        let g = b.linear(&h, &gate_in, None, &[1, 1, 2 * ff]);
        let f = ff as i32;
        let gate = b.slice(&g, &[0, 0, 0], &[1, 1, f], &[1, 1, ff]);
        let up = b.slice(&g, &[0, 0, f], &[1, 1, 2 * f], &[1, 1, ff]);
        let gate = activation::silu(b, &gate);
        let gate = times(b, &gate, UP);
        let h = b.mul(&gate, &up, &[1, 1, ff]);
        let gate_out = w(b, wt, &format!("{p}.gating.linear_out.weight"), &[d, ff])?;
        let h = b.linear(&h, &gate_out, None, &sh);
        let h = times(b, &h, 1.0 / UP);
        x = b.add(&x, &h, &sh);
        if cfg.vad.as_ref().is_some_and(|v| v.layers.contains(&i)) {
            taps.push(x.clone());
        }
    }

    let alpha = w(b, wt, "out_norm.alpha", &[d])?;
    let h = rms_norm(b, &x, &alpha, layer.norm_eps);
    let head = checked(wt, "text_linear.weight", &[cfg.text.card, d])?;
    let mut outs = Vec::new();
    for (i, rows) in head.chunks(MAX_AXIS * d).enumerate() {
        let n = rows.len() / d;
        let weight = b.weight(rows, &[n, d]);
        let logits = b.linear(&h, &weight, None, &[1, 1, n]);
        outs.push(b.alias(&logits, &format!("logits_{i}")));
    }
    if let Some(vad) = &cfg.vad {
        outs.push(inactivity(b, wt, vad, &taps, d)?);
    }
    outs.extend(attention.finish(b));
    let outs: Vec<&Var> = outs.iter().collect();
    Ok(std::mem::take(b).finish_with_weights(&outs))
}

/// The voice activity heads on the tapped layers' outputs: the output `inactivity`, a
/// probability per window.
fn inactivity(
    b: &mut Builder,
    wt: &Weights,
    cfg: &VadConfig,
    taps: &[Var],
    d: usize,
) -> Result<Var, String> {
    let n = cfg.layers.len();
    // The taps come in the layers' order, which is the mixer's only when the config lists them
    // increasing.
    if taps.len() != n || n == 0 || !cfg.layers.is_sorted() || cfg.windows.is_empty() {
        return Err("the voice activity heads need windows, and layers in increasing order".into());
    }
    let sh = [1, 1, d];
    let p = "extra_heads_mixer";
    let hidden = usize::max(d / 32, 32);
    let in_w = w(b, wt, &format!("{p}.scorer.0.weight"), &[hidden, d])?;
    let in_b = w(b, wt, &format!("{p}.scorer.0.bias"), &[hidden])?;
    let out_w = w(b, wt, &format!("{p}.scorer.2.weight"), &[1, hidden])?;
    let (mut normed, mut scores) = (Vec::new(), Vec::new());
    for (i, x) in taps.iter().enumerate() {
        let (gamma, beta) = match cfg.mixer_affine {
            true => (
                w(b, wt, &format!("{p}.norms.{i}.weight"), &[d])?,
                w(b, wt, &format!("{p}.norms.{i}.bias"), &[d])?,
            ),
            false => (b.const_f32(&vec![1.0; d], &[d]), b.const_f32(&vec![0.0; d], &[d])),
        };
        let x = layer_norm(b, x, &gamma, &beta);
        let s = b.linear(&x, &in_w, Some(&in_b), &[1, 1, hidden]);
        let s = b.unary("tanh", &s);
        scores.push(b.linear(&s, &out_w, None, &[1, 1, 1]));
        normed.push(x);
    }
    let scores = b.concat(&scores.iter().collect::<Vec<_>>(), 2, &[1, 1, n]);
    let bias = w(b, wt, &format!("{p}.weights"), &[n])?;
    let scores = b.add(&scores, &bias, &[1, 1, n]);
    let weights = b.softmax(&scores, -1);
    let normed = b.concat(&normed.iter().collect::<Vec<_>>(), 1, &[1, n, d]);
    let mixed = b.matmul(&weights, &normed, false, &sh);

    let mut probs = Vec::new();
    for i in 0..cfg.windows.len() {
        let mut y = mixed.clone();
        for j in 0..cfg.residual_blocks {
            let p = format!("extra_heads.{i}.{j}");
            let gamma = w(b, wt, &format!("{p}.norm.weight"), &[d])?;
            let beta = w(b, wt, &format!("{p}.norm.bias"), &[d])?;
            let l1 = w(b, wt, &format!("{p}.mlp.0.weight"), &[cfg.hidden_dim, d])?;
            let l2 = w(b, wt, &format!("{p}.mlp.2.weight"), &[d, cfg.hidden_dim])?;
            let h = layer_norm(b, &y, &gamma, &beta);
            let h = b.linear(&h, &l1, None, &[1, 1, cfg.hidden_dim]);
            let h = b.gelu(&h, Gelu::Erf);
            let h = b.linear(&h, &l2, None, &sh);
            y = b.add(&y, &h, &sh);
        }
        let name = format!("extra_heads.{i}.{}.weight", cfg.residual_blocks);
        let weight = w(b, wt, &name, &[2, d])?;
        let y = b.linear(&y, &weight, None, &[1, 1, 2]);
        let y = b.softmax(&y, -1);
        // Class 0 is "no speech in the window".
        probs.push(b.slice(&y, &[0, 0, 0], &[1, 1, 1], &[1, 1, 1]));
    }
    let probs = b.concat(&probs.iter().collect::<Vec<_>>(), 2, &[1, 1, cfg.windows.len()]);
    Ok(b.alias(&probs, "inactivity"))
}
