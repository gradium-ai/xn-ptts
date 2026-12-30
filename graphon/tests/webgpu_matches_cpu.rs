//! Graphon on WebGPU against the CPU, through sessions, on a small synthetic export with every
//! part a real one has. Ignored by default, since it needs a WebGPU adapter; Mesa's lavapipe does.
//! It leaves the export in cargo's `target/tmp/graphon-webgpu`, for trying in a browser.

#[path = "../src/test_weights.rs"]
mod test_weights;

use graphon::checkpoint::{Checkpoint, InMemory, Weights};
use graphon::transcriber::{Event, SessionOptions, Transcriber};
use std::path::{Path, PathBuf};
use test_weights::weights;
use xn::Result;

#[test]
#[ignore = "needs a WebGPU adapter"]
fn f32_and_q8_match_the_cpu() -> Result<()> {
    let dir = export()?;
    let device = xn::WebGpuDevice::new(0)?;
    for (kind, ext) in [(Weights::Float, "safetensors"), (Weights::Q8, "q8.gguf")] {
        // The CPU quantizes activations as well, the GPU does not: the reference for q8 is the
        // file's weights run as floats.
        let cpu = Transcriber::load_in_memory(files(&dir, ext), Weights::Float)?;
        let gpu = Transcriber::load_webgpu(files(&dir, ext), kind, device.clone())?;
        assert_eq!(gpu.device_name(), "webgpu");
        let (want, got) = (run(&cpu)?, run(&gpu)?);
        assert_eq!(want.len(), got.len());
        let (mut worst, mut words) = (0f32, 0);
        for (want, got) in want.iter().zip(&got) {
            match (want, got) {
                (Event::Step { inactivity: a, .. }, Event::Step { inactivity: b, .. }) => {
                    assert_eq!((a.len(), b.len()), (2, 2));
                    for (a, b) in a.iter().zip(b) {
                        worst = worst.max((a.1 - b.1).abs());
                    }
                }
                _ => {
                    assert_eq!(want, got);
                    words += 1;
                }
            }
        }
        eprintln!("{kind:?}: {words} words, worst probability difference {worst:.1e}");
        assert!(words > 0);
        assert!(worst < 1e-4, "{worst}");
    }
    Ok(())
}

#[test]
#[ignore = "needs a WebGPU adapter"]
fn what_webgpu_cannot_run_is_an_error() -> Result<()> {
    let dir = export()?;
    let device = xn::WebGpuDevice::new(0)?;
    let error = |files, kind| match Transcriber::load_webgpu(files, kind, device.clone()) {
        Ok(_) => panic!("loaded"),
        Err(e) => e.to_string(),
    };
    let e = error(files(&dir, "safetensors"), Weights::Q8);
    assert!(e.contains("q8 on WebGPU needs"), "{e}");
    let graphlet = InMemory { config: br#"{"lm": {}}"#.to_vec(), ..files(&dir, "safetensors") };
    let e = error(graphlet, Weights::Float);
    assert!(e.contains("only Graphon runs on WebGPU"), "{e}");
    Ok(())
}

/// Three seconds at another rate than the model's, in uneven pieces, flushed twice.
fn run(transcriber: &Transcriber) -> Result<Vec<Event>> {
    let rate = if cfg!(feature = "audio") { 16000 } else { 24000 };
    let options = SessionOptions { sample_rate: Some(rate), ..Default::default() };
    let mut session = transcriber.session(&options)?;
    let mut events = vec![];
    let pcm: Vec<f32> = (0..3 * rate)
        .map(|i| 0.3 * (i as f32 * 0.05).sin() + 0.2 * ((i * 7919 % 1000) as f32 / 500.0 - 1.0))
        .collect();
    for half in pcm.chunks(pcm.len() / 2) {
        for piece in half.chunks(1777) {
            session.push(piece, &mut |e| events.push(e))?;
        }
        session.flush(&mut |e| events.push(e))?;
    }
    Ok(events)
}

fn files(dir: &Path, ext: &str) -> InMemory {
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
    InMemory {
        config: read("config.json"),
        tokenizer: read("tokenizer.json"),
        weights: read(&format!("model.{ext}")),
        encoder: Some(read(&format!("gemimi.{ext}"))),
    }
}

/// Writes the export once, with its weights as floats and as q8_0.
fn export() -> Result<PathBuf> {
    static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    let dir = DIR.get_or_init(|| {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("graphon-webgpu");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), CONFIG).unwrap();
        let pieces: Vec<_> =
            (0..CARD).map(|i| format!(r#"{{"piece": "▁t{i}", "kind": "normal"}}"#)).collect();
        let tokenizer = format!(r#"{{"pieces": [{}]}}"#, pieces.join(","));
        std::fs::write(dir.join("tokenizer.json"), tokenizer).unwrap();
        std::fs::write(dir.join("gemimi.safetensors"), gemimi()).unwrap();
        std::fs::write(dir.join("model.safetensors"), model()).unwrap();
        let checkpoint = Checkpoint::open(&dir, Weights::Float).unwrap();
        graphon::quantize::write_q8(&checkpoint, &dir).unwrap();
        dir
    });
    Ok(dir.clone())
}

const CARD: usize = 48;

/// The windows are shorter than the audio, so the ring buffers wrap.
const CONFIG: &str = r#"{
  "sample_rate": 24000, "frame_rate": 12.5, "delay_steps": 4,
  "text": {"card": 48, "padding_id": 3, "end_of_padding_id": 0},
  "trunk": {"dim": 64, "num_heads": 4, "num_kv_heads": 4, "head_dim": 16, "ffn_hidden": 88,
    "context": 12, "max_period": 10000.0, "norm_eps": 1e-5, "qk_norm_eps": 1e-6, "num_layers": 3,
    "text_emb_low_rank": 32},
  "gemimi": {"channels": 1, "dimension": 32, "n_filters": 4, "n_residual_layers": 1,
    "ratios": [8, 6, 5, 4], "kernel_size": 7, "last_kernel_size": 3, "residual_kernel_size": 3,
    "dilation_base": 2, "compress": 2, "transformer_d_model": 32, "transformer_num_heads": 2,
    "transformer_num_layers": 2, "transformer_context": 20, "transformer_max_period": 10000.0,
    "transformer_dim_feedforward": 64, "latent_stack": 2, "latent_dim": 32},
  "vad": {"windows": [0.5, 1.5], "layers": [0, 2], "residual_blocks": 2, "hidden_dim": 96,
    "mixer_affine": true}
}"#;

/// Named shapes, as `weights` takes them.
#[derive(Default)]
struct Shapes(Vec<(String, Vec<usize>)>);

impl Shapes {
    fn add(&mut self, name: impl Into<String>, shape: &[usize]) {
        self.0.push((name.into(), shape.to_vec()));
    }

    /// A layer with a bias as long as its first dimension.
    fn biased(&mut self, name: &str, shape: &[usize]) {
        self.add(format!("{name}.weight"), shape);
        self.add(format!("{name}.bias"), &shape[..1]);
    }

    fn build(&self) -> Vec<u8> {
        weights(&self.0.iter().map(|(n, s)| (n.as_str(), s.as_slice())).collect::<Vec<_>>())
    }
}

fn gemimi() -> Vec<u8> {
    let mut s = Shapes::default();
    let mut width = 4;
    s.biased("encoder.model.0.conv", &[width, 1, 7]);
    for (i, ratio) in [4, 5, 6, 8].into_iter().enumerate() {
        let at = 1 + 3 * i;
        s.biased(&format!("encoder.model.{at}.block.1.conv"), &[width / 2, width, 3]);
        s.biased(&format!("encoder.model.{at}.block.3.conv"), &[width, width / 2, 1]);
        s.biased(&format!("encoder.model.{}.conv", at + 2), &[2 * width, width, 2 * ratio]);
        width *= 2;
    }
    s.biased("encoder.model.14.conv", &[32, width, 3]);
    s.add("encoder_transformer.input_proj.weight", &[32, 32]);
    for i in 0..2 {
        let layer = format!("encoder_transformer.transformer.layers.{i}");
        s.biased(&format!("{layer}.norm1"), &[32]);
        s.add(format!("{layer}.self_attn.in_proj.weight"), &[96, 32]);
        s.add(format!("{layer}.self_attn.out_proj.weight"), &[32, 32]);
        s.add(format!("{layer}.layer_scale_1.scale"), &[32]);
        s.biased(&format!("{layer}.norm2"), &[32]);
        s.add(format!("{layer}.linear1.weight"), &[64, 32]);
        s.add(format!("{layer}.linear2.weight"), &[32, 64]);
        s.add(format!("{layer}.layer_scale_2.scale"), &[32]);
    }
    s.biased("downsample.norm", &[64]);
    s.add("downsample.proj.weight", &[32, 64]);
    s.build()
}

fn model() -> Vec<u8> {
    let mut s = Shapes::default();
    s.add("text_emb.weight", &[CARD + 1, 32]);
    s.add("text_emb.low_rank.weight", &[64, 32]);
    s.add("self_wav.output_proj.weight", &[64, 32]);
    s.biased("self_wav.output_norm", &[64]);
    s.add("initial_audio_embedding", &[64]);
    s.add("condition_sum", &[64]);
    for i in 0..3 {
        let layer = format!("transformer.layers.{i}");
        s.add(format!("{layer}.norm1.alpha"), &[64]);
        s.add(format!("{layer}.self_attn.in_proj.weight"), &[192, 64]);
        s.add(format!("{layer}.self_attn.q_norm.alpha"), &[16]);
        s.add(format!("{layer}.self_attn.k_norm.alpha"), &[16]);
        s.add(format!("{layer}.self_attn.out_proj.weight"), &[64, 64]);
        s.add(format!("{layer}.norm2.alpha"), &[64]);
        s.add(format!("{layer}.gating.linear_in.weight"), &[176, 64]);
        s.add(format!("{layer}.gating.linear_out.weight"), &[64, 88]);
    }
    s.add("out_norm.alpha", &[64]);
    s.add("text_linear.weight", &[CARD, 64]);
    s.add("extra_heads_mixer.weights", &[2]);
    s.biased("extra_heads_mixer.norms.0", &[64]);
    s.biased("extra_heads_mixer.norms.1", &[64]);
    s.biased("extra_heads_mixer.scorer.0", &[32, 64]);
    s.add("extra_heads_mixer.scorer.2.weight", &[1, 32]);
    for head in 0..2 {
        for block in 0..2 {
            let block = format!("extra_heads.{head}.{block}");
            s.biased(&format!("{block}.norm"), &[64]);
            s.add(format!("{block}.mlp.0.weight"), &[96, 64]);
            s.add(format!("{block}.mlp.2.weight"), &[64, 96]);
        }
        s.add(format!("extra_heads.{head}.2.weight"), &[2, 64]);
    }
    s.build()
}
