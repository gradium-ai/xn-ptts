//! Gemimi's encoder transformer against ptts's Mimi transformer, which it reimplements with a
//! ring-buffer cache. Set `GRAPHON_MODEL` to run on an export instead of the tiny test encoder.

#[path = "../src/test_weights.rs"]
mod test_weights;

use graphon::config::Config;
use graphon::gemimi::Gemimi;
use ptts::transformer::ProjectedTransformer;
use xn::Tensor;
use xn::nn::VB;

type F32 = xn::Unquantized<f32, xn::CpuDevice>;

#[test]
fn encoder_transformer_matches_ptts() -> xn::Result<()> {
    let (cfg, vb) = if let Some(dir) = std::env::var_os("GRAPHON_MODEL") {
        let dir = std::path::Path::new(&dir);
        let cfg = Config::load(&dir.join("config.json"))?.gemimi;
        (cfg, VB::load(&[dir.join("gemimi.safetensors")], xn::CPU)?)
    } else {
        (tiny_config(), VB::from_bytes(vec![tiny_weights()], xn::CPU)?)
    };
    let vb = vb.root();
    let gemimi = Gemimi::<F32>::load(&vb, &cfg)?;
    let d = cfg.transformer_d_model;
    let reference = ProjectedTransformer::<F32>::load(
        &vb.pp("encoder_transformer"),
        cfg.dimension,
        &[d],
        d,
        cfg.transformer_num_heads,
        cfg.transformer_num_layers,
        Some(0.01),
        cfg.transformer_context,
        cfg.transformer_max_period,
        cfg.transformer_dim_feedforward,
    )?;
    let mut state = gemimi.init_state(1)?;
    let mut ref_state = reference.init_state(1, 0)?;
    let frame = gemimi.frame_size();
    // Run past the attention window twice, so the ring buffer wraps.
    let steps = 2 * cfg.transformer_context.div_ceil(cfg.latent_stack);
    let mut worst = 0f32;
    for step in 0..steps {
        let pcm = (0..frame)
            .map(|i| {
                let n = step * frame + i;
                0.1 * (n as f32 * 0.031).sin() + 0.05 * ((n * 7919 % 1000) as f32 / 500.0 - 1.0)
            })
            .collect();
        let pcm = Tensor::from_vec(pcm, (1, 1, frame), &xn::CPU)?;
        let emb = gemimi.seanet(&pcm, &mut state)?;
        let ours = gemimi.transformer(&emb, &mut state)?.to_vec()?;
        let theirs = reference.forward(&emb, &mut ref_state)?.swap_remove(0);
        let theirs = theirs.transpose(1, 2)?.contiguous()?.to_vec()?;
        assert_eq!(ours.len(), theirs.len());
        assert!(ours.iter().chain(&theirs).all(|v| v.is_finite()));
        let diff = ours.iter().zip(&theirs).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let scale = theirs.iter().map(|b| b.abs()).fold(0f32, f32::max);
        assert!(scale > 0.0);
        worst = worst.max(diff / scale);
    }
    eprintln!("worst relative difference {worst:.2e}");
    assert!(worst < 1e-4, "worst relative difference {worst}");
    Ok(())
}

fn tiny_config() -> graphon::config::GemimiConfig {
    graphon::config::GemimiConfig {
        channels: 1,
        dimension: 4,
        n_filters: 2,
        n_residual_layers: 0,
        ratios: vec![4],
        kernel_size: 3,
        last_kernel_size: 3,
        residual_kernel_size: 3,
        dilation_base: 2,
        compress: 2,
        transformer_d_model: 8,
        transformer_num_heads: 2,
        transformer_num_layers: 1,
        transformer_context: 8,
        transformer_max_period: 10000.0,
        transformer_dim_feedforward: 16,
        latent_stack: 2,
        latent_dim: 8,
    }
}

fn tiny_weights() -> Vec<u8> {
    test_weights::weights(&[
        ("encoder.model.0.conv.weight", &[2, 1, 3]),
        ("encoder.model.0.conv.bias", &[2]),
        ("encoder.model.2.conv.weight", &[4, 2, 8]),
        ("encoder.model.2.conv.bias", &[4]),
        ("encoder.model.4.conv.weight", &[4, 4, 3]),
        ("encoder.model.4.conv.bias", &[4]),
        ("encoder_transformer.input_proj.weight", &[8, 4]),
        ("encoder_transformer.transformer.layers.0.norm1.weight", &[8]),
        ("encoder_transformer.transformer.layers.0.norm1.bias", &[8]),
        ("encoder_transformer.transformer.layers.0.self_attn.in_proj.weight", &[24, 8]),
        ("encoder_transformer.transformer.layers.0.self_attn.out_proj.weight", &[8, 8]),
        ("encoder_transformer.transformer.layers.0.layer_scale_1.scale", &[8]),
        ("encoder_transformer.transformer.layers.0.norm2.weight", &[8]),
        ("encoder_transformer.transformer.layers.0.norm2.bias", &[8]),
        ("encoder_transformer.transformer.layers.0.linear1.weight", &[16, 8]),
        ("encoder_transformer.transformer.layers.0.linear2.weight", &[8, 16]),
        ("encoder_transformer.transformer.layers.0.layer_scale_2.scale", &[8]),
        ("downsample.norm.weight", &[16]),
        ("downsample.norm.bias", &[16]),
        ("downsample.proj.weight", &[8, 16]),
    ])
}
