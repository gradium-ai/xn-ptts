//! Graphon's graphs against `graphon` itself, on a small model with random weights: the bundle
//! is written as an export's is, then run with the host code apps run. The graphs go through an
//! evaluator that needs no Apple device, and on Apple through Core ML too.

mod eval;

use graphon::SpeechStream;
use graphon::config::Config;
use ptts_coreml::Weights;
use ptts_coreml::graphon::stream::{Graph, Host, Step, Stream};
use ptts_coreml::graphon::{ENCODER, TRUNK, write_bundle};
use safetensors::tensor::{Dtype, TensorView};
use std::path::PathBuf;
use std::sync::Arc;

type F32 = xn::Unquantized<f32, xn::CpuDevice>;

/// Two residual blocks, so one is dilated; a head wider than the Neural Engine's largest axis;
/// contexts short enough for both rings to wrap several times.
fn config(vad: bool) -> Config {
    let mut config = serde_json::json!({
        "sample_rate": 300, "frame_rate": 12.5, "delay_steps": 1,
        "text": {"card": 30000, "padding_id": 3, "end_of_padding_id": 0},
        "gemimi": {
            "channels": 1, "dimension": 6, "n_filters": 4, "n_residual_layers": 2,
            "ratios": [3, 4], "kernel_size": 5, "last_kernel_size": 3,
            "residual_kernel_size": 3, "dilation_base": 2, "compress": 2,
            "transformer_d_model": 16, "transformer_num_heads": 2, "transformer_num_layers": 2,
            "transformer_context": 7, "transformer_max_period": 10000.0,
            "transformer_dim_feedforward": 24, "latent_stack": 2, "latent_dim": 10
        },
        "trunk": {
            "dim": 24, "num_heads": 2, "num_kv_heads": 2, "head_dim": 8, "num_layers": 3,
            "ffn_hidden": 32, "context": 9, "max_period": 10000.0, "norm_eps": 1e-5,
            "qk_norm_eps": 1e-6
        }
    });
    if vad {
        config["vad"] = serde_json::json!({
            "windows": [0.5, 1.0, 2.0], "layers": [0, 2], "residual_blocks": 2,
            "hidden_dim": 20, "mixer_affine": false
        });
    }
    serde_json::from_value(config).unwrap()
}

type Shapes = Vec<(String, Vec<usize>)>;

fn gemimi_shapes(cfg: &Config) -> Shapes {
    let g = &cfg.gemimi;
    let mut out = Shapes::new();
    let mut conv = |i: String, cout: usize, cin: usize, k: usize| {
        out.push((format!("encoder.model.{i}.conv.weight"), vec![cout, cin, k]));
        out.push((format!("encoder.model.{i}.conv.bias"), vec![cout]));
    };
    let mut ch = g.n_filters;
    conv("0".into(), ch, 1, g.kernel_size);
    let mut i = 1;
    for &ratio in g.ratios.iter().rev() {
        for _ in 0..g.n_residual_layers {
            conv(format!("{i}.block.1"), ch / g.compress, ch, g.residual_kernel_size);
            conv(format!("{i}.block.3"), ch, ch / g.compress, 1);
            i += 1;
        }
        conv(format!("{}", i + 1), 2 * ch, ch, 2 * ratio);
        ch *= 2;
        i += 2;
    }
    conv(format!("{}", i + 1), g.dimension, ch, g.last_kernel_size);

    let (d, ff) = (g.transformer_d_model, g.transformer_dim_feedforward);
    let mut add = |name: String, shape: &[usize]| out.push((name, shape.to_vec()));
    add("encoder_transformer.input_proj.weight".into(), &[d, g.dimension]);
    for i in 0..g.transformer_num_layers {
        let p = format!("encoder_transformer.transformer.layers.{i}");
        for n in 1..3 {
            add(format!("{p}.norm{n}.weight"), &[d]);
            add(format!("{p}.norm{n}.bias"), &[d]);
            add(format!("{p}.layer_scale_{n}.scale"), &[d]);
        }
        add(format!("{p}.self_attn.in_proj.weight"), &[3 * d, d]);
        add(format!("{p}.self_attn.out_proj.weight"), &[d, d]);
        add(format!("{p}.linear1.weight"), &[ff, d]);
        add(format!("{p}.linear2.weight"), &[d, ff]);
    }
    add("downsample.norm.weight".into(), &[g.latent_stack * d]);
    add("downsample.norm.bias".into(), &[g.latent_stack * d]);
    add("downsample.proj.weight".into(), &[g.latent_dim, g.latent_stack * d]);
    out
}

fn model_shapes(cfg: &Config) -> Shapes {
    let t = &cfg.trunk.layer;
    let (d, wide) = (t.dim, t.num_heads * t.head_dim);
    let mut out = Shapes::new();
    let mut add = |name: String, shape: &[usize]| out.push((name, shape.to_vec()));
    add("text_emb.weight".into(), &[cfg.text.card + 1, d]);
    add("text_linear.weight".into(), &[cfg.text.card, d]);
    add("initial_audio_embedding".into(), &[d]);
    add("condition_sum".into(), &[d]);
    add("self_wav.output_proj.weight".into(), &[d, cfg.gemimi.latent_dim]);
    add("self_wav.output_norm.weight".into(), &[d]);
    add("self_wav.output_norm.bias".into(), &[d]);
    add("out_norm.alpha".into(), &[d]);
    for i in 0..cfg.trunk.num_layers {
        let p = format!("transformer.layers.{i}");
        add(format!("{p}.norm1.alpha"), &[d]);
        add(format!("{p}.norm2.alpha"), &[d]);
        add(format!("{p}.self_attn.in_proj.weight"), &[3 * wide, d]);
        add(format!("{p}.self_attn.out_proj.weight"), &[d, wide]);
        add(format!("{p}.self_attn.q_norm.alpha"), &[t.head_dim]);
        add(format!("{p}.self_attn.k_norm.alpha"), &[t.head_dim]);
        add(format!("{p}.gating.linear_in.weight"), &[2 * t.ffn_hidden, d]);
        add(format!("{p}.gating.linear_out.weight"), &[d, t.ffn_hidden]);
    }
    if let Some(vad) = &cfg.vad {
        add("extra_heads_mixer.weights".into(), &[vad.layers.len()]);
        add("extra_heads_mixer.scorer.0.weight".into(), &[32, d]);
        add("extra_heads_mixer.scorer.0.bias".into(), &[32]);
        add("extra_heads_mixer.scorer.2.weight".into(), &[1, 32]);
        for i in 0..vad.windows.len() {
            for j in 0..vad.residual_blocks {
                let p = format!("extra_heads.{i}.{j}");
                add(format!("{p}.norm.weight"), &[d]);
                add(format!("{p}.norm.bias"), &[d]);
                add(format!("{p}.mlp.0.weight"), &[vad.hidden_dim, d]);
                add(format!("{p}.mlp.2.weight"), &[d, vad.hidden_dim]);
            }
            add(format!("extra_heads.{i}.{}.weight", vad.residual_blocks), &[2, d]);
        }
    }
    out
}

/// Random weights scaled so that every matrix about keeps its input's size, and vectors, gains
/// and biases alike, that are random too, so that none can be left out unnoticed.
fn save(shapes: Shapes, path: &std::path::Path, quiet: bool) {
    let mut seed = 42u32;
    let mut bytes = Vec::new();
    for (name, shape) in &shapes {
        let fan_in: usize = shape[1..].iter().product();
        let random = (0..shape.iter().product()).flat_map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = 2.0 * seed as f32 / u32::MAX as f32 - 1.0;
            let v = match shape.len() {
                1 if quiet && name.ends_with("conv.bias") => 0.0,
                1 if name.ends_with("bias") => 0.2 * x,
                1 => 1.0 + 0.5 * x,
                _ => x * (3.0 / fan_in as f32).sqrt(),
            };
            v.to_le_bytes()
        });
        bytes.push(random.collect::<Vec<u8>>());
    }
    let views = shapes.into_iter().zip(&bytes);
    let views = views.map(|((n, s), b)| (n, TensorView::new(Dtype::F32, s, b).unwrap()));
    safetensors::serialize_to_file(views, None, path).unwrap();
}

struct Case {
    dir: PathBuf,
    pcm: Vec<Vec<f32>>,
    want: Vec<Step>,
}

impl Drop for Case {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A bundle, audio, and what `graphon` makes of it.
fn case(name: &str, vad: bool) -> Case {
    case_at(name, vad, false)
}

/// The same, or `quiet`: faint audio, and no biases in the convolutions to drown it.
fn case_at(name: &str, vad: bool, quiet: bool) -> Case {
    let dir = std::env::temp_dir().join(format!("ptts-coreml-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = config(vad);
    let (model, gemimi) = (dir.join("model.safetensors"), dir.join("gemimi.safetensors"));
    save(model_shapes(&cfg), &model, quiet);
    save(gemimi_shapes(&cfg), &gemimi, quiet);
    let level = if quiet { 3e-3 } else { 1.0 };
    let open = |path| Weights::open(path).unwrap();
    write_bundle(&dir, &cfg, &open(&model), &open(&gemimi)).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    let frame = cfg.frame_size();
    let sample = |n: usize| {
        level * (0.3 * (n as f32 * 0.31).sin() + 0.2 * ((n * 7919 % 1000) as f32 / 500.0 - 1.0))
    };
    let pcm: Vec<Vec<f32>> =
        (0..30).map(|s| (s * frame..(s + 1) * frame).map(sample).collect()).collect();
    let model = graphon::Graphon::<F32>::load_files(cfg, &model, &gemimi, xn::CPU).unwrap();
    let mut stream = Arc::new(model).stream().unwrap();
    let step = |x: &Vec<f32>| {
        let token = stream.step(x).unwrap();
        Step { token, inactivity: stream.inactivity().to_vec() }
    };
    let want: Vec<Step> = pcm.iter().map(step).collect();
    // A model stuck on one token would hide most mistakes.
    let distinct: std::collections::HashSet<u32> = want.iter().map(|s| s.token).collect();
    assert!(quiet || distinct.len() > 5, "only {distinct:?}");
    assert!(quiet || distinct.iter().any(|&t| t >= 16384), "no token of the head's second part");
    assert!(want.iter().all(|s| s.inactivity.len() == if vad { 3 } else { 0 }));
    Case { dir, pcm, want }
}

/// Runs `stream` over the case. Returns how many steps' tokens agree before the first that does
/// not, and the largest difference in the probabilities up to there.
fn agreement<G: Graph>(case: &Case, stream: &mut Stream<G>) -> (usize, f32) {
    let mut worst = 0f32;
    for (i, (pcm, want)) in case.pcm.iter().zip(&case.want).enumerate() {
        let got = stream.step(pcm).unwrap();
        assert_eq!(got.inactivity.len(), want.inactivity.len());
        for (a, b) in got.inactivity.iter().zip(&want.inactivity) {
            worst = worst.max((a - b).abs());
        }
        if got.token != want.token {
            return (i, worst);
        }
    }
    (case.pcm.len(), worst)
}

fn evaluated(case: &Case, round: bool) -> impl Fn() -> Stream<eval::Evaluated> {
    let host = Arc::new(Host::open(&case.dir).unwrap());
    let open = |name: &str| {
        Arc::new(eval::Program::open(&case.dir.join(format!("{name}.mlpackage")), round))
    };
    let (encoder, trunk) = (open(ENCODER), open(TRUNK));
    move || {
        let graph = eval::Evaluated::new;
        Stream::new(host.clone(), graph(&encoder), graph(&trunk))
    }
}

#[test]
fn the_graphs_compute_what_graphon_does() {
    for vad in [false, true] {
        let case = case(&format!("parity-{vad}"), vad);
        // In f32 only the weights, stored in fp16, differ.
        let (steps, worst) = agreement(&case, &mut evaluated(&case, false)());
        eprintln!("vad {vad}, f32: {steps} steps, probabilities within {worst:.1e}");
        assert_eq!(steps, case.pcm.len());
        assert!(worst < 2e-3, "{worst}");
        let (steps, worst) = agreement(&case, &mut evaluated(&case, true)());
        eprintln!("vad {vad}, fp16: {steps} steps, probabilities within {worst:.1e}");
        assert_eq!(steps, case.pcm.len());
        assert!(worst < 2e-2, "{worst}");
    }
}

/// Quiet audio makes products so small that the Neural Engine drops them, unless the graph scales
/// them up. `c4_out` is what the first convolutions make of it.
#[test]
fn quiet_audio_is_not_lost() {
    let case = case_at("quiet", false, true);
    let state = |round: bool| {
        let program = eval::Program::open(&case.dir.join("encoder.mlpackage"), round);
        let mut encoder = eval::Evaluated::new(&Arc::new(program));
        encoder.set("pcm", &case.pcm[0]).unwrap();
        encoder.run(0).unwrap();
        let mut state = Vec::new();
        encoder.get("c4_out", &mut state).unwrap();
        state
    };
    let error = relative(&state(true), &state(false));
    eprintln!("quiet audio: off by {error:.1e}");
    assert!(error < 2e-3, "{error}");
}

fn relative(got: &[f32], want: &[f32]) -> f32 {
    let square = |v: f32| v * v;
    let off: f32 = got.iter().zip(want).map(|(a, b)| square(a - b)).sum();
    (off / want.iter().map(|v| square(*v)).sum::<f32>()).sqrt()
}

/// Each activation in fp16 against its definition, at every size of input: also near zero, where
/// the Neural Engine's own go wrong.
#[test]
fn activations_hold_near_zero() {
    use ptts_coreml::graphon::activation;
    use ptts_coreml::mil::{Builder, DType, Var};
    type Case = (&'static str, fn(&mut Builder, &Var) -> Var, fn(f32) -> f32);
    let cases: [Case; 2] = [
        ("elu", activation::elu, |x| if x > 0.0 { x } else { x.exp_m1() }),
        ("silu", activation::silu, |x| x / (1.0 + (-x).exp())),
    ];
    for (name, build, exact) in cases {
        let dir = std::env::temp_dir().join(format!("ptts-coreml-{name}-{}", std::process::id()));
        let shape = [1, 64, 256];
        let mut b = Builder::new().with_float(DType::Fp16);
        let x = b.input("x", DType::Fp16, &shape);
        let y = build(&mut b, &x);
        let y = b.alias(&y, "y");
        let (spec, blob) = b.finish_with_weights(&[&y]);
        let package = dir.join("a.mlpackage");
        ptts_coreml::package::write_mlpackage_with_weights(&package, &spec, blob).unwrap();
        // A row per size, from 2^-10 to 64, of both signs.
        let size = |row: usize| 2f32.powf(row as f32 / 4.0 - 10.0);
        let xs: Vec<f32> = (0..64 * 256)
            .map(|i| size(i / 256) * ((i % 256) as f32 / 127.5 - 1.0))
            .map(|x| half::f16::from_f32(x).to_f32())
            .collect();
        let want: Vec<f32> = xs.iter().map(|&x| exact(x)).collect();
        let check = |engine: &str, got: &[f32]| {
            let rows = got.chunks(256).zip(want.chunks(256));
            let worst = rows.map(|(a, b)| relative(a, b)).fold(0.0, f32::max);
            eprintln!("{name} on {engine}: off by at most {worst:.1e}");
            assert!(worst < 5e-3, "{name} on {engine}: {worst}");
        };
        let mut graph = eval::Evaluated::new(&Arc::new(eval::Program::open(&package, true)));
        graph.set("x", &xs).unwrap();
        graph.run(0).unwrap();
        let mut got = Vec::new();
        graph.get("y", &mut got).unwrap();
        check("the evaluator", &got);
        #[cfg(target_vendor = "apple")]
        for unit in
            [ptts_coreml::run::Compute::CpuOnly, ptts_coreml::run::Compute::CpuAndNeuralEngine]
        {
            let compiled = package.with_extension("mlmodelc");
            let model = ptts_coreml::run::Model::load(&package, &compiled, unit, None).unwrap();
            let session = model.session(&[("x", &shape)], &[]).unwrap();
            let out = model.predict(&session, &[("x", &xs)]).unwrap();
            check(&format!("{unit:?}"), &out["y"]);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn streams_of_one_model_do_not_share_state() {
    let case = case("streams", true);
    let new = evaluated(&case, true);
    let (mut a, mut b) = (new(), new());
    for (i, pcm) in case.pcm.iter().enumerate() {
        let got = a.step(pcm).unwrap();
        assert_eq!(got.token, case.want[i].token);
        if i >= 5 {
            let got = b.step(&case.pcm[i - 5]).unwrap();
            assert_eq!(got.token, case.want[i - 5].token);
        }
    }
    assert!(a.step(&[0.0; 3]).unwrap_err().contains("is not a step"));
}

/// Weights of another shape than the config's are an error at export, not a broken graph.
#[test]
fn weights_must_match_the_config() {
    let case = case("shapes", false);
    let open = |name: &str| Weights::open(&case.dir.join(name)).unwrap();
    let (model, gemimi) = (open("model.safetensors"), open("gemimi.safetensors"));
    let error = |change: fn(&mut Config)| {
        let mut cfg = config(false);
        change(&mut cfg);
        write_bundle(&case.dir.join("other"), &cfg, &model, &gemimi).unwrap_err()
    };
    assert!(error(|c| c.trunk.layer.dim = 32).contains("the config wants"));
    assert!(error(|c| c.trunk.num_kv_heads = 1).contains("key as query heads"));
    assert!(error(|c| c.trunk.num_layers = 4).contains("layers.3"));
}

/// The same through Core ML, on the CPU and wherever it places the graphs with the Neural Engine
/// allowed (CI's machines may have none).
#[cfg(target_vendor = "apple")]
#[test]
fn core_ml_computes_what_graphon_does() {
    use ptts_coreml::graphon::driver::Graphon;
    use ptts_coreml::run::Compute;
    let case = case("coreml", true);
    for unit in [Compute::CpuOnly, Compute::CpuAndNeuralEngine] {
        let model = Graphon::load(&case.dir, unit).unwrap();
        for _ in 0..2 {
            let (steps, worst) = agreement(&case, &mut model.stream().unwrap());
            eprintln!("{steps} steps, probabilities within {worst:.1e}");
            assert_eq!(steps, case.pcm.len());
            assert!(worst < 2e-2, "{worst}");
        }
    }
}
