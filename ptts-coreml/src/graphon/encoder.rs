//! The encoder graph: one step of 24 kHz samples to the vector the trunk adds to its input.
//!
//! `pcm -> SEANet -> encoder transformer -> latent head -> the trunk's conditioner`, as
//! `graphon::gemimi` computes it, `latent_stack` transformer positions at a time.

use super::{Attention, FP, UP, activation::elu, checked, linear, times, w};
use crate::mil::{Builder, Built, Gelu, Var};
use crate::phonon::flow_lm::permute_rope_rows_raw;
use crate::weights::Weights;
use ::graphon::config::Config;

/// The SEANet convolutions as the graph is built: each carries the end of its input to the next
/// step, in a state input `{name}` that comes back as the output `{name}_out`.
struct Convs<'a> {
    wt: &'a Weights,
    states: Vec<Var>,
}

impl Convs<'_> {
    /// The convolution at `encoder.model.{path}`, from `cin` channels to `cout`, of kernel `k`.
    fn conv(
        &mut self,
        b: &mut Builder,
        path: &str,
        x: &Var,
        cout: usize,
        (k, stride, dilation): (usize, usize, usize),
    ) -> Result<Var, String> {
        let (cin, t) = (x.shape[1], x.shape[2]);
        let span = (k - 1) * dilation + 1;
        let Some(past) = span.checked_sub(stride).filter(|_| t.is_multiple_of(stride)) else {
            return Err(format!("conv {path}: kernel {k} does not stream at stride {stride}"));
        };
        let p = format!("encoder.model.{path}.conv");
        // See [`UP`].
        let up = |b: &mut Builder, name: &str, shape: &[usize]| -> Result<Var, String> {
            let values = checked(self.wt, &format!("{p}.{name}"), shape)?;
            Ok(b.weight(&values.iter().map(|v| v * UP).collect::<Vec<_>>(), shape))
        };
        let weight = up(b, "weight", &[cout, cin, k])?;
        let bias = up(b, "bias", &[cout])?;
        let x = if past == 0 {
            x.clone()
        } else {
            let name = format!("c{}", path.replace('.', "_"));
            let prev = b.input(&name, FP, &[1, cin, past]);
            let full = b.concat(&[&prev, x], 2, &[1, cin, past + t]);
            let tail = b.slice_tail(&full, 2, past, &[1, cin, past]);
            self.states.push(b.alias(&tail, &format!("{name}_out")));
            full
        };
        let sh = [1, cout, t / stride];
        let y = b.conv1d_with(&x, &weight, Some(&bias), (stride, dilation, 1), &sh);
        Ok(times(b, &y, 1.0 / UP))
    }
}

pub fn build(cfg: &Config, model: &Weights, gemimi: &Weights) -> Result<Built, String> {
    let g = &cfg.gemimi;
    let mut b = Builder::new().with_float(FP);
    let b = &mut b;
    let pcm = b.input("pcm", FP, &[1, 1, cfg.frame_size()]);

    // SEANet: a conv, then per ratio its residual blocks and a strided conv, then a last conv.
    let mut convs = Convs { wt: gemimi, states: Vec::new() };
    let mut ch = g.n_filters;
    let mut x = convs.conv(b, "0", &pcm, ch, (g.kernel_size, 1, 1))?;
    let mut idx = 1;
    for &ratio in g.ratios.iter().rev() {
        for j in 0..g.n_residual_layers {
            let (k, dilation) = (g.residual_kernel_size, g.dilation_base.pow(j as u32));
            let h = elu(b, &x);
            let mid = ch / g.compress;
            let h = convs.conv(b, &format!("{idx}.block.1"), &h, mid, (k, 1, dilation))?;
            let h = elu(b, &h);
            let h = convs.conv(b, &format!("{idx}.block.3"), &h, ch, (1, 1, 1))?;
            let sh = x.shape.clone();
            x = b.add(&x, &h, &sh);
            idx += 1;
        }
        let h = elu(b, &x);
        ch *= 2;
        x = convs.conv(b, &format!("{}", idx + 1), &h, ch, (2 * ratio, ratio, 1))?;
        idx += 2;
    }
    let h = elu(b, &x);
    let last = (g.last_kernel_size, 1, 1);
    let x = convs.conv(b, &format!("{}", idx + 1), &h, g.dimension, last)?;

    // The encoder transformer over the step's positions.
    let (d, t, heads) = (g.transformer_d_model, g.latent_stack, g.transformer_num_heads);
    let sh = [1, t, d];
    let p = "encoder_transformer";
    let x = b.transpose(&x, &[0, 2, 1], &[1, t, g.dimension]);
    let proj = checked(gemimi, &format!("{p}.input_proj.weight"), &[d, g.dimension])?;
    let mut x = linear(b, &x, proj, [d, g.dimension], &sh);
    let sizes = (g.transformer_num_layers, heads, d / heads);
    let mut attention = Attention::new(b, sizes, g.transformer_context, t);
    for i in 0..g.transformer_num_layers {
        let p = format!("{p}.transformer.layers.{i}");
        let h = layer_norm(b, gemimi, &format!("{p}.norm1"), &x)?;
        // The checkpoint's rope rotates adjacent channels; see `permute_rope_rows_raw`.
        let in_proj = checked(gemimi, &format!("{p}.self_attn.in_proj.weight"), &[3 * d, d])?;
        let in_proj = permute_rope_rows_raw(heads, d, in_proj, d);
        let qkv = linear(b, &h, &in_proj, [3 * d, d], &[1, t, 3 * d]);
        let h = attention.layer(b, i, &qkv, None);
        let out_proj = w(b, gemimi, &format!("{p}.self_attn.out_proj.weight"), &[d, d])?;
        let h = b.linear(&h, &out_proj, None, &sh);
        let h = times(b, &h, 1.0 / UP);
        let scale = w(b, gemimi, &format!("{p}.layer_scale_1.scale"), &[d])?;
        let h = b.mul(&h, &scale, &sh);
        x = b.add(&x, &h, &sh);

        let ff = g.transformer_dim_feedforward;
        let h = layer_norm(b, gemimi, &format!("{p}.norm2"), &x)?;
        let l1 = w(b, gemimi, &format!("{p}.linear1.weight"), &[ff, d])?;
        let l2 = w(b, gemimi, &format!("{p}.linear2.weight"), &[d, ff])?;
        let h = b.linear(&h, &l1, None, &[1, t, ff]);
        let h = b.gelu(&h, Gelu::Erf);
        let h = times(b, &h, UP);
        let h = b.linear(&h, &l2, None, &sh);
        let h = times(b, &h, 1.0 / UP);
        let scale = w(b, gemimi, &format!("{p}.layer_scale_2.scale"), &[d])?;
        let h = b.mul(&h, &scale, &sh);
        x = b.add(&x, &h, &sh);
    }

    // The latent head, on the step's positions side by side, then the trunk's conditioner.
    let dim = cfg.trunk.layer.dim;
    let x = b.reshape(&x, &[1, 1, t * d]);
    let x = layer_norm(b, gemimi, "downsample.norm", &x)?;
    let proj = w(b, gemimi, "downsample.proj.weight", &[g.latent_dim, t * d])?;
    let x = b.linear(&x, &proj, None, &[1, 1, g.latent_dim]);
    let proj = w(b, model, "self_wav.output_proj.weight", &[dim, g.latent_dim])?;
    let x = b.linear(&x, &proj, None, &[1, 1, dim]);
    let gamma = w(b, model, "self_wav.output_norm.weight", &[dim])?;
    let beta = w(b, model, "self_wav.output_norm.bias", &[dim])?;
    let x = super::layer_norm(b, &x, &gamma, &beta);
    let frame = b.alias(&x, "frame");

    let rows = attention.finish(b);
    let mut outs = vec![&frame];
    outs.extend(&rows);
    outs.extend(&convs.states);
    Ok(std::mem::take(b).finish_with_weights(&outs))
}

fn layer_norm(b: &mut Builder, wt: &Weights, path: &str, x: &Var) -> Result<Var, String> {
    let d = *x.shape.last().ok_or("a layer norm of a scalar")?;
    let weight = w(b, wt, &format!("{path}.weight"), &[d])?;
    let bias = w(b, wt, &format!("{path}.bias"), &[d])?;
    Ok(b.layer_norm(x, &weight, &bias, 1e-5))
}
