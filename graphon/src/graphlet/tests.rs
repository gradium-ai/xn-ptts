//! The streaming encoder against itself: the same audio pushed in one piece, a step at a time and
//! in pieces of odd sizes gives the same latent frames. Needs an export:
//! `GRAPHLET_MODEL=<export dir> cargo test -r -p graphon`.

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
    let Ok(dir) = std::env::var("GRAPHLET_MODEL") else {
        eprintln!("GRAPHLET_MODEL is not set, skipping");
        return Ok(());
    };
    let checkpoint = crate::checkpoint::Checkpoint::open(&dir, Default::default())?;
    let model = std::sync::Arc::new(Graphlet::<F32>::load(&checkpoint, xn::CPU)?);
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
    let scale = whole.iter().flatten().map(|v| v.abs()).fold(0f32, f32::max);
    for piece in [model.config.frame_size(), 1000, 4097] {
        let cut = latents(&model, &pcm, piece)?;
        assert_eq!(cut.len(), whole.len(), "pieces of {piece}");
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
