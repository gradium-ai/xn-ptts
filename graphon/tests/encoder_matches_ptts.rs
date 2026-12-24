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

#[test]
fn invalid_graphon_configs_fail_before_loading_weights() {
    use graphon::Graphon;
    let base: Config = serde_json::from_value(serde_json::json!({
        "sample_rate": 100, "frame_rate": 12.5, "delay_steps": 1,
        "text": {"card": 8, "padding_id": 3, "end_of_padding_id": 0},
        "gemimi": tiny_config(),
        "trunk": {
            "dim": 12, "num_heads": 2, "num_kv_heads": 2, "head_dim": 4,
            "num_layers": 1, "ffn_hidden": 16, "context": 8, "max_period": 10000.0,
            "norm_eps": 1e-5, "qk_norm_eps": 1e-5
        }
    }))
    .unwrap();
    let check = |change: fn(&mut Config), field: &str| {
        let mut cfg = base.clone();
        change(&mut cfg);
        let missing = std::path::Path::new("missing");
        let file = Graphon::<F32>::load_files(cfg.clone(), missing, missing, xn::CPU);
        let bytes = Graphon::<F32>::load_bytes(cfg, vec![], vec![], xn::CPU);
        for result in [file, bytes] {
            let err = result.err().unwrap().to_string();
            assert!(err.contains(field), "{err}");
        }
    };
    check(|c| c.trunk.layer.context = 0, "trunk.context");
    check(|c| c.trunk.layer.head_dim = 3, "trunk.head_dim");
    check(|c| c.gemimi.transformer_num_heads = 0, "attention heads");
    check(|c| c.gemimi.transformer_context = 0, "transformer_context");
    check(|c| c.gemimi.ratios = vec![usize::MAX, 2], "overflow");
    check(|c| c.gemimi.latent_stack = 0, "latent_stack");
    check(|c| c.frame_rate = 25.0, "frame");
    check(|c| c.delay_steps = usize::MAX, "delay_steps");

    // Loading either component directly still checks its own config.
    let vb = VB::from_bytes(vec![tiny_weights()], xn::CPU).unwrap().root();
    let mut cfg = base;
    cfg.gemimi.transformer_num_heads = 0;
    cfg.trunk.layer.context = 0;
    let encoder = Gemimi::<F32>::load(&vb, &cfg.gemimi);
    let trunk = graphon::trunk::Trunk::<F32>::load(&vb, &cfg.trunk, 8, 8);
    assert!(encoder.err().unwrap().to_string().contains("attention heads"));
    assert!(trunk.err().unwrap().to_string().contains("trunk.context"));
}
