//! The streaming encoder against itself: the same audio pushed in one piece, a step at a time and
//! in pieces of odd sizes gives the same latent frames. Set `GRAPHLET_MODEL` to use an export.

use super::{Graphlet, host};

type F32 = xn::Unquantized<f32, xn::CpuDevice>;

/// The latent frames of `pcm` pushed `piece` samples at a time.
fn latents(
    model: &std::sync::Arc<Graphlet<F32>>,
    pcm: &[f32],
    piece: usize,
) -> xn::Result<Vec<Vec<f32>>> {
    let mut stream = model.stream()?;
    for chunk in pcm.chunks(piece) {
        stream.encode(chunk)?;
    }
    stream.latents.iter().map(host).collect()
}

#[test]
fn latents_do_not_depend_on_how_the_audio_is_cut() -> xn::Result<()> {
    let model = std::sync::Arc::new(if let Some(dir) = std::env::var_os("GRAPHLET_MODEL") {
        let checkpoint = crate::checkpoint::Checkpoint::open(&dir, Default::default())?;
        Graphlet::<F32>::load(&checkpoint, xn::CPU)?
    } else {
        Graphlet::<F32>::load_bytes(tiny_config(), tiny_weights(), xn::CPU)?
    });
    let rate = model.config.sample_rate();
    // Four seconds, well past the encoder's attention window: a sweep and some noise.
    let pcm: Vec<f32> = (0..4 * rate)
        .map(|n| {
            let t = n as f32 / rate as f32;
            0.2 * (2.0 * std::f32::consts::PI * (200.0 + 300.0 * t) * t).sin()
                + 0.05 * ((n * 7919 % 1000) as f32 / 500.0 - 1.0)
        })
        .collect();
    let whole = latents(&model, &pcm, pcm.len())?;
    assert!(whole.len() > 40, "only {} latent frames", whole.len());
    assert!(whole.iter().flatten().all(|v| v.is_finite()));
    let scale = whole.iter().flatten().map(|v| v.abs()).fold(0f32, f32::max);
    assert!(scale > 0.0);
    for piece in [model.config.frame_size(), 1000, 4097] {
        let cut = latents(&model, &pcm, piece)?;
        assert_eq!(cut.len(), whole.len(), "pieces of {piece}");
        assert!(cut.iter().flatten().all(|v| v.is_finite()));
        let diff = cut
            .iter()
            .flatten()
            .zip(whole.iter().flatten())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("pieces of {piece}: worst relative difference {:.2e}", diff / scale);
        assert!(
            diff / scale < 1e-4,
            "pieces of {piece}: worst relative difference {}",
            diff / scale
        );
    }
    Ok(())
}

// A 10 ms hop, two stride-2 convolutions and a stack of two give an 80 ms step.
// Run one block twice so the two runs have to keep their streaming state apart.
fn tiny_config() -> super::Config {
    serde_json::from_value(serde_json::json!({
        "frame_rate": 12.5, "delay_steps": 1,
        "text": {"card": 8, "padding_id": 3, "end_of_padding_id": 0},
        "frontend": {
            "sampling_rate": 1600, "frame_length": 32, "hop_length": 16,
            "fft_length": 32, "feature_size": 8, "mel_floor": 1e-5
        },
        "encoder": {
            "hidden": 8, "num_heads": 2, "ffw_hidden": 16, "conv_kernel": 3,
            "residual_weight": 0.5, "context_left": 8, "logit_cap": 50.0, "eps": 1e-5,
            "output_dims": 4, "subsampling_channels": [2, 4], "schedule": [0, 0],
            "hyper_streams": 2, "stack": 2
        },
        "lm": {
            "dim": 8, "num_heads": 2, "head_dim": 4, "ffn_hidden": 16, "context": 8,
            "max_period": 10000.0, "norm_eps": 1e-5, "qk_norm_eps": 1e-5,
            "schedule": [0], "hyper_streams": 1
        }
    }))
    .unwrap()
}

fn tiny_weights() -> Vec<u8> {
    crate::test_weights::weights(&[
        ("frontend.window", &[32]),
        ("frontend.mel_filters", &[17, 8]),
        ("encoder.subsample_conv_projection.layer0.conv.weight", &[2, 1, 3, 3]),
        ("encoder.subsample_conv_projection.layer0.norm.weight", &[2]),
        ("encoder.subsample_conv_projection.layer1.conv.weight", &[4, 2, 3, 3]),
        ("encoder.subsample_conv_projection.layer1.norm.weight", &[4]),
        ("encoder.subsample_conv_projection.input_proj_linear.weight", &[8, 8]),
        ("encoder.layers.0.feed_forward1.pre_layer_norm.weight", &[8]),
        ("encoder.layers.0.feed_forward1.ffw_layer_1.linear.weight", &[16, 8]),
        ("encoder.layers.0.feed_forward1.ffw_layer_2.linear.weight", &[8, 16]),
        ("encoder.layers.0.feed_forward1.post_layer_norm.weight", &[8]),
        ("encoder.layers.0.feed_forward2.pre_layer_norm.weight", &[8]),
        ("encoder.layers.0.feed_forward2.ffw_layer_1.linear.weight", &[16, 8]),
        ("encoder.layers.0.feed_forward2.ffw_layer_2.linear.weight", &[8, 16]),
        ("encoder.layers.0.feed_forward2.post_layer_norm.weight", &[8]),
        ("encoder.layers.0.norm_pre_attn.weight", &[8]),
        ("encoder.layers.0.norm_post_attn.weight", &[8]),
        ("encoder.layers.0.norm_out.weight", &[8]),
        ("encoder.layers.0.self_attn.per_dim_scale", &[4]),
        ("encoder.layers.0.self_attn.relative_k_proj.weight", &[8, 8]),
        ("encoder.layers.0.self_attn.q_proj.linear.weight", &[8, 8]),
        ("encoder.layers.0.self_attn.k_proj.linear.weight", &[8, 8]),
        ("encoder.layers.0.self_attn.v_proj.linear.weight", &[8, 8]),
        ("encoder.layers.0.self_attn.post.linear.weight", &[8, 8]),
        ("encoder.layers.0.lconv1d.pre_layer_norm.weight", &[8]),
        ("encoder.layers.0.lconv1d.linear_start.linear.weight", &[16, 8]),
        ("encoder.layers.0.lconv1d.depthwise_conv1d.weight", &[8, 1, 3]),
        ("encoder.layers.0.lconv1d.conv_norm.weight", &[8]),
        ("encoder.layers.0.lconv1d.linear_end.linear.weight", &[8, 8]),
        ("encoder.hyper.am", &[3, 2]),
        ("encoder.hyper.ar", &[2, 2, 2]),
        ("encoder.hyper.b", &[2, 2]),
        ("encoder.output_proj.weight", &[4, 8]),
        ("encoder.output_proj.bias", &[4]),
        ("transformer.layers.0.norm1.alpha", &[8]),
        ("transformer.layers.0.norm2.alpha", &[8]),
        ("transformer.layers.0.self_attn.in_proj.weight", &[24, 8]),
        ("transformer.layers.0.self_attn.q_norm.alpha", &[4]),
        ("transformer.layers.0.self_attn.k_norm.alpha", &[4]),
        ("transformer.layers.0.self_attn.out_proj.weight", &[8, 8]),
        ("transformer.layers.0.gating.linear_in.weight", &[32, 8]),
        ("transformer.layers.0.gating.linear_out.weight", &[8, 16]),
        ("transformer.hyper_am", &[2, 1]),
        ("transformer.hyper_ar", &[1, 1, 1]),
        ("transformer.hyper_b", &[1, 1]),
        ("text_emb.weight", &[9, 8]),
        ("self_wav.output_proj.weight", &[8, 8]),
        ("self_wav.output_norm.weight", &[8]),
        ("self_wav.output_norm.bias", &[8]),
        ("initial_audio_embedding", &[8]),
        ("condition_sum", &[8]),
        ("out_norm.alpha", &[8]),
        ("text_linear.weight", &[8, 8]),
    ])
}

#[test]
fn rejects_invalid_config_before_opening_weights() {
    let check = |change: fn(&mut super::Config), field: &str| {
        let mut cfg = tiny_config();
        change(&mut cfg);
        let file = Graphlet::<F32>::load_files(cfg.clone(), "missing".as_ref(), xn::CPU);
        let bytes = Graphlet::<F32>::load_bytes(cfg, vec![], xn::CPU);
        for result in [file, bytes] {
            let err = result.err().unwrap().to_string();
            assert!(err.contains(field), "{err}");
        }
    };
    check(|c| c.frontend.hop_length = 0, "hop_length");
    check(|c| c.frontend.hop_length = 33, "hop_length");
    check(|c| c.frame_rate = 0.0, "frame_rate");
    check(|c| c.frame_rate = f64::NAN, "frame_rate");
    check(|c| c.frame_rate = 5000.0, "frame");
    check(|c| c.frontend.sampling_rate = 0, "sample rate");
    check(|c| c.encoder.stack = 3, "frame");
    check(|c| c.encoder.output_dims = 0, "output_dims");
    check(|c| c.lm.layer.context = 0, "lm.context");
    check(|c| c.lm.layer.head_dim = 3, "lm.head_dim");
}
