//! Graphon on Metal and Vulkan against the CPU, on a tiny export written to disk: the encoder's
//! latent frames, the trunk's layer outputs and tokens, the voice activity heads, and whole
//! sessions through `Transcriber`. Set `GRAPHON_MODEL` to run on an export instead.
#![cfg(any(feature = "metal", feature = "vulkan"))]

#[path = "../src/test_weights.rs"]
mod test_weights;

use graphon::Graphon;
use graphon::checkpoint::{Checkpoint, Weights};
use graphon::transcriber::{Event, Transcriber};
use ptts::synth::DeviceKind;
use std::path::PathBuf;
use std::sync::Arc;
use xn::{Backend, Result, Tensor, Unquantized};

#[cfg(feature = "metal")]
#[test]
fn metal_matches_the_cpu() -> Result<()> {
    stages_match(xn::metal_backend::Device::new(0)?, "metal")?;
    sessions_match(DeviceKind::Metal, "metal")
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_matches_the_cpu() -> Result<()> {
    stages_match(xn::vulkan_backend::Device::new(0)?, "vulkan")?;
    sessions_match(DeviceKind::Vulkan, "vulkan")
}

/// What one step computes: the latent frame, the tapped layers' outputs, the voice activity.
type Step = (u32, [Vec<f32>; 3]);

fn steps<B: Backend>(export: &Checkpoint, device: B) -> Result<Vec<Step>> {
    let model = Arc::new(Graphon::<Unquantized<f32, B>>::load(export, device.clone())?);
    let mut stream = model.stream()?;
    let frame = model.config.frame_size();
    // Past both attention windows, so that both ring buffers wrap.
    let windows = (model.config.gemimi.transformer_context / model.config.gemimi.latent_stack)
        .max(model.config.trunk.layer.context);
    let pcm = pcm((windows + windows / 2).min(400) * frame);
    pcm.chunks(frame)
        .map(|pcm| {
            let pcm = Tensor::from_vec(pcm.to_vec(), (1, 1, frame), &device)?;
            let latent = model.gemimi.step(&pcm, &mut stream.gemimi)?;
            let token = model.trunk.step(&latent, &mut stream.trunk)?;
            let taps = stream.trunk.taps();
            let mut layers = vec![];
            for tap in taps {
                layers.extend(tap.to_vec()?);
            }
            let vad = model.vad.as_ref().map_or(Ok(vec![]), |vad| vad.inactivity(taps))?;
            Ok((token, [latent.to_vec()?, layers, vad]))
        })
        .collect()
}

fn stages_match<B: Backend>(device: B, name: &str) -> Result<()> {
    let export = Export::new(name);
    let cpu = steps(&export.checkpoint, xn::CPU)?;
    let gpu = steps(&export.checkpoint, device)?;
    let tokens = |steps: &[Step]| steps.iter().map(|s| s.0).collect::<Vec<_>>();
    assert_eq!(tokens(&cpu), tokens(&gpu));
    for (i, stage) in ["latent", "trunk layers", "voice activity"].iter().enumerate() {
        let mut worst = 0f32;
        for ((_, cpu), (_, gpu)) in cpu.iter().zip(&gpu) {
            let (cpu, gpu) = (&cpu[i], &gpu[i]);
            assert_eq!(cpu.len(), gpu.len());
            assert!(cpu.iter().chain(gpu).all(|x| x.is_finite()));
            let scale = cpu.iter().fold(0f32, |m, x| m.max(x.abs()));
            let diff = cpu.iter().zip(gpu).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(cpu.is_empty() || scale > 0.0);
            worst = worst.max(diff / scale.max(f32::MIN_POSITIVE));
        }
        eprintln!("{name}, {stage}: worst relative difference {worst:.2e}");
        assert!(worst < export.tolerance, "{name}, {stage}: worst relative difference {worst}");
    }
    if export.tiny {
        let mut distinct = tokens(&cpu);
        distinct.sort_unstable();
        distinct.dedup();
        assert!(distinct.len() > 3, "the tokens hardly change: {distinct:?}");
    }
    Ok(())
}

fn transcribe(transcriber: &Transcriber, pcm: &[f32]) -> Result<Vec<Event>> {
    let mut session = transcriber.session(&Default::default())?;
    let mut events = vec![];
    // Pieces that do not line up with the frames.
    for pcm in pcm.chunks(session.info().frame_size * 3 / 4) {
        session.push(pcm, &mut |e| events.push(e))?;
    }
    session.flush(&mut |e| events.push(e))?;
    Ok(events)
}

fn assert_same(cpu: &[Event], gpu: &[Event], tolerance: f32) {
    assert_eq!(cpu.len(), gpu.len());
    for (cpu, gpu) in cpu.iter().zip(gpu) {
        match (cpu, gpu) {
            (
                Event::Step { index, end_s, inactivity },
                Event::Step { index: i, end_s: e, inactivity: p },
            ) => {
                assert_eq!((index, end_s, inactivity.len()), (i, e, p.len()));
                for ((window, a), (w, b)) in inactivity.iter().zip(p) {
                    assert!(window == w && (a - b).abs() < tolerance, "{cpu:?} {gpu:?}");
                }
            }
            _ => assert_eq!(cpu, gpu),
        }
    }
}

/// The path every frontend takes, with two sessions sharing the device from two threads.
fn sessions_match(device: DeviceKind, name: &str) -> Result<()> {
    let export = Export::new(&format!("{name}-sessions"));
    let cpu = Transcriber::load(&export.checkpoint, Weights::Float, DeviceKind::Cpu)?;
    let gpu = Transcriber::load(&export.checkpoint, Weights::Float, device)?;
    assert_eq!((cpu.device_name(), gpu.device_name()), ("cpu", name));
    let pcm = pcm(40 * cpu.info().frame_size);
    let (first, second) = (&pcm[..], &pcm[pcm.len() / 3..]);
    let (a, b) = std::thread::scope(|s| {
        let a = s.spawn(|| transcribe(&gpu, first));
        let b = s.spawn(|| transcribe(&gpu, second));
        (a.join().unwrap(), b.join().unwrap())
    });
    let want = transcribe(&cpu, first)?;
    if export.tiny {
        assert!(want.iter().any(|e| matches!(e, Event::Word { .. })), "no words to compare");
    }
    assert_same(&want, &a?, export.tolerance);
    assert_same(&transcribe(&cpu, second)?, &b?, export.tolerance);
    Ok(())
}

/// Noise under a tone that jumps to another pitch every 40 samples, so that the encoder's output
/// keeps moving: its norms would hide a change of loudness alone.
fn pcm(len: usize) -> Vec<f32> {
    let noise = |n: usize| (n * 7919 % 1000) as f32 / 500.0 - 1.0;
    let pitch = |n: usize| 0.02 + 0.13 * (n / 40 * 7 % 23) as f32;
    (0..len).map(|n| 0.4 * (n as f32 * pitch(n)).sin() + 0.1 * noise(n)).collect()
}

struct Export {
    checkpoint: Checkpoint,
    tiny: bool,
    /// Largest difference from the CPU, relative to the CPU's largest value. Rounding adds up
    /// over the layers of a real export.
    tolerance: f32,
    dir: Option<PathBuf>,
}

impl Export {
    fn new(name: &str) -> Self {
        if let Some(dir) = std::env::var_os("GRAPHON_MODEL") {
            let checkpoint = Checkpoint::open(dir, Weights::Float).unwrap();
            return Self { checkpoint, tiny: false, tolerance: 1e-3, dir: None };
        }
        let dir = std::env::temp_dir().join(format!("graphon-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pieces: Vec<_> = (0..CARD)
            .map(|i| serde_json::json!({"piece": format!("\u{2581}w{i}"), "kind": "normal"}))
            .collect();
        let tokenizer = serde_json::json!({ "pieces": pieces });
        std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
        std::fs::write(dir.join("config.json"), config().to_string()).unwrap();
        let (gemimi, model) = weights();
        std::fs::write(dir.join("gemimi.safetensors"), gemimi).unwrap();
        std::fs::write(dir.join("model.safetensors"), model).unwrap();
        let checkpoint = Checkpoint::open(&dir, Weights::Float).unwrap();
        Self { checkpoint, tiny: true, tolerance: 1e-4, dir: Some(dir) }
    }
}

impl Drop for Export {
    fn drop(&mut self) {
        if let Some(dir) = &self.dir {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

const CARD: usize = 12;

/// Every part a real export has: dilated residual blocks, two ratios, stacked latent frames,
/// attention narrower than the trunk, a low-rank text table and voice activity heads.
fn config() -> serde_json::Value {
    serde_json::json!({
        "sample_rate": 200, "frame_rate": 12.5, "delay_steps": 2,
        "text": {"card": CARD, "padding_id": 3, "end_of_padding_id": 0},
        "gemimi": {
            "channels": 1, "dimension": 16, "n_filters": 4, "n_residual_layers": 2,
            "ratios": [4, 2], "kernel_size": 7, "last_kernel_size": 3,
            "residual_kernel_size": 3, "dilation_base": 2, "compress": 2,
            "transformer_d_model": 16, "transformer_num_heads": 2, "transformer_num_layers": 2,
            "transformer_context": 10, "transformer_max_period": 10000.0,
            "transformer_dim_feedforward": 32, "latent_stack": 2, "latent_dim": 24
        },
        "trunk": {
            "dim": 32, "num_heads": 2, "num_kv_heads": 2, "head_dim": 8, "num_layers": 3,
            "ffn_hidden": 40, "context": 7, "max_period": 10000.0, "norm_eps": 1e-5,
            "qk_norm_eps": 1e-5, "text_emb_low_rank": 8
        },
        "vad": {
            "windows": [0.5, 2.0], "layers": [0, 2], "residual_blocks": 1, "hidden_dim": 24,
            "mixer_affine": true
        }
    })
}

/// The encoder's weights and the trunk's, in the shapes of [`config`].
fn weights() -> (Vec<u8>, Vec<u8>) {
    let serialize = |shapes: Vec<(String, Vec<usize>)>| {
        let shapes: Vec<_> = shapes.iter().map(|(n, s)| (n.as_str(), s.as_slice())).collect();
        test_weights::weights(&shapes)
    };
    let mut enc: Vec<(String, Vec<usize>)> = vec![];
    // The input and last convolutions, then for each ratio two residual blocks, an ELU and the
    // downsampling.
    let mut convs = vec![("0".to_string(), 4, 1, 7), ("10".to_string(), 16, 16, 3)];
    for (first, width, ratio) in [(1, 4, 2), (5, 8, 4)] {
        for block in [first, first + 1] {
            convs.push((format!("{block}.block.1"), width / 2, width, 3));
            convs.push((format!("{block}.block.3"), width, width / 2, 1));
        }
        convs.push(((first + 3).to_string(), 2 * width, width, 2 * ratio));
    }
    for (name, outputs, inputs, kernel) in convs {
        enc.push((format!("encoder.model.{name}.conv.weight"), vec![outputs, inputs, kernel]));
        enc.push((format!("encoder.model.{name}.conv.bias"), vec![outputs]));
    }
    enc.push(("encoder_transformer.input_proj.weight".into(), vec![16, 16]));
    for i in 0..2 {
        for (name, shape) in [
            ("norm1.weight", vec![16]),
            ("norm1.bias", vec![16]),
            ("self_attn.in_proj.weight", vec![48, 16]),
            ("self_attn.out_proj.weight", vec![16, 16]),
            ("layer_scale_1.scale", vec![16]),
            ("norm2.weight", vec![16]),
            ("norm2.bias", vec![16]),
            ("linear1.weight", vec![32, 16]),
            ("linear2.weight", vec![16, 32]),
            ("layer_scale_2.scale", vec![16]),
        ] {
            enc.push((format!("encoder_transformer.transformer.layers.{i}.{name}"), shape));
        }
    }
    enc.push(("downsample.norm.weight".into(), vec![32]));
    enc.push(("downsample.norm.bias".into(), vec![32]));
    enc.push(("downsample.proj.weight".into(), vec![24, 32]));

    let mut model: Vec<(String, Vec<usize>)> = vec![];
    for (name, shape) in [
        ("text_emb.weight", vec![CARD + 1, 8]),
        ("text_emb.low_rank.weight", vec![32, 8]),
        ("self_wav.output_proj.weight", vec![32, 24]),
        ("self_wav.output_norm.weight", vec![32]),
        ("self_wav.output_norm.bias", vec![32]),
        ("initial_audio_embedding", vec![32]),
        ("condition_sum", vec![32]),
        ("out_norm.alpha", vec![1, 1, 32]),
        ("text_linear.weight", vec![CARD, 32]),
        ("extra_heads_mixer.weights", vec![2]),
        ("extra_heads_mixer.scorer.0.weight", vec![32, 32]),
        ("extra_heads_mixer.scorer.0.bias", vec![32]),
        ("extra_heads_mixer.scorer.2.weight", vec![1, 32]),
    ] {
        model.push((name.into(), shape));
    }
    for i in 0..3 {
        for (name, shape) in [
            ("norm1.alpha", vec![1, 1, 32]),
            ("self_attn.in_proj.weight", vec![48, 32]),
            ("self_attn.q_norm.alpha", vec![1, 1, 8]),
            ("self_attn.k_norm.alpha", vec![1, 1, 8]),
            ("self_attn.out_proj.weight", vec![32, 16]),
            ("norm2.alpha", vec![1, 1, 32]),
            ("gating.linear_in.weight", vec![80, 32]),
            ("gating.linear_out.weight", vec![32, 40]),
        ] {
            model.push((format!("transformer.layers.{i}.{name}"), shape));
        }
    }
    for i in 0..2 {
        for (name, shape) in [
            (format!("extra_heads_mixer.norms.{i}.weight"), vec![32]),
            (format!("extra_heads_mixer.norms.{i}.bias"), vec![32]),
            (format!("extra_heads.{i}.0.norm.weight"), vec![32]),
            (format!("extra_heads.{i}.0.norm.bias"), vec![32]),
            (format!("extra_heads.{i}.0.mlp.0.weight"), vec![24, 32]),
            (format!("extra_heads.{i}.0.mlp.2.weight"), vec![32, 24]),
            (format!("extra_heads.{i}.1.weight"), vec![2, 32]),
        ] {
            model.push((name, shape));
        }
    }
    (serialize(enc), serialize(model))
}
