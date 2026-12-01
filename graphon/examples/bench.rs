//! Benchmark a Graphon or Graphlet export on the CPU: time per 80 ms step, split into stages,
//! against the step's real-time budget. For Graphon the stages are the Gemimi encoder's parts,
//! the trunk and, for a model that has them, the voice activity heads; for Graphlet the encoder
//! (front end included) and the LM (text head included).
//!
//! ```bash
//! cargo run -r -p graphon --features accelerate --example bench -- \
//!     --model graphon-export --audio speech.wav --threads 4
//! ```
//!
//! Each iteration runs a fresh stream over the whole file on this thread, one step at a time:
//! encoder, then text decoder. With Graphon, `--encoder-chunk N` encodes N steps of audio per
//! encoder call instead, as a caller with buffered audio could; the trunk still runs one step at
//! a time. `--quant` / `--encoder-quant` quantize the linears at load: all of the text decoder's
//! and the encoder transformer's. With q8_0 for both, the weights come from the export's q8_0
//! GGUF files when it has them, which load to the same weights.
//!
//! Steps run back to back by default; `--realtime` paces them like live audio, one per 80 ms,
//! which lets a phone's CPU clock down between steps as it would in an app.
//!
//! Model load and the first `--warmup` iterations are left out of the statistics.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use clap::Parser;
use graphon::checkpoint::{Checkpoint, Weights};
use graphon::graphlet::{self, Graphlet};
use graphon::{Arch, Graphon, SpeechStream, config};
use xn::{BackendQ, Tensor, WithDTypeF};

#[derive(Parser, Debug, Clone)]
struct Args {
    /// Export directory with its config.json and weights.
    #[arg(long)]
    model: std::path::PathBuf,

    /// Audio to run on. Without it, `--seconds` of synthetic audio: the timing does not depend
    /// on what is said.
    #[arg(long)]
    audio: Option<std::path::PathBuf>,

    #[arg(long, default_value_t = 20.0)]
    seconds: f64,

    /// Text decoder weights: f32, q8_0, q4_0.
    #[arg(long, default_value = "f32")]
    quant: String,

    /// Encoder transformer weights: f32, q8_0, q4_0.
    #[arg(long, default_value = "f32")]
    encoder_quant: String,

    /// Steps of audio per encoder call (Graphon only).
    #[arg(long, default_value_t = 1)]
    encoder_chunk: usize,

    #[arg(long)]
    threads: Option<usize>,

    /// Start each step when its audio would have arrived from a live microphone, so the device
    /// idles between steps as it does in an app, instead of running them back to back.
    #[arg(long)]
    realtime: bool,

    #[arg(long, default_value_t = 3)]
    iters: usize,

    #[arg(long, default_value_t = 1)]
    warmup: usize,
}

/// The model's config, read once to know its sample rate.
enum Config {
    Graphon(config::Config),
    Graphlet(graphlet::Config),
}

/// What a run measured.
struct Report {
    name: &'static str,
    load: Duration,
    /// Steps per iteration and the audio they cover.
    steps: usize,
    budget: Duration,
    flush_steps: usize,
    /// Per measured iteration: the stream's first step, and its flush at the end.
    first: Vec<Duration>,
    flush: Vec<Duration>,
    /// Per stage, every measured step's time, then the summary rows.
    stages: Vec<(String, Vec<Duration>)>,
    total: Vec<Duration>,
}

fn percentile(sorted: &[Duration], p: f64) -> Duration {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Sum per step over some stages.
fn sum(stages: &[Vec<Duration>]) -> Vec<Duration> {
    (0..stages[0].len()).map(|i| stages.iter().map(|t| t[i]).sum()).collect()
}

/// Wait until step `step`'s audio would have arrived, with `--realtime`.
fn pace(args: &Args, start: Instant, budget: Duration, step: usize) {
    if args.realtime {
        let due = start + budget * step as u32;
        std::thread::sleep(due.saturating_duration_since(Instant::now()));
    }
}

fn graphon<Q, C>(
    args: &Args,
    checkpoint: &Checkpoint,
    config: config::Config,
    pcm: &[f32],
) -> Result<Report>
where
    Q: BackendQ<B = xn::CpuDevice>,
    C: BackendQ<T = Q::T, B = Q::B>,
{
    let start = Instant::now();
    let encoder = checkpoint.encoder.as_ref().expect("a Graphon export has an encoder");
    let model =
        Arc::new(Graphon::<Q, C>::load_files(config, &checkpoint.weights, encoder, xn::CPU)?);
    let load = start.elapsed();
    let frame = model.config.frame_size();
    let chunk = frame * args.encoder_chunk;
    let steps = pcm.len() / chunk * args.encoder_chunk;
    if steps == 0 {
        bail!("{} samples of audio is less than one encoder call's {chunk}", pcm.len());
    }
    let pcm = &pcm[..steps * frame];
    let budget = Duration::from_secs_f64(1.0 / model.config.frame_rate);

    let names = ["seanet", "enc-xfmr", "latent", "trunk", "vad"];
    let mut times: Vec<Vec<Duration>> = vec![Vec::new(); names.len()];
    let (mut first, mut flush) = (Vec::new(), Vec::new());
    for iter in 0..args.warmup + args.iters {
        let mut stream = model.stream()?;
        let measured = iter >= args.warmup;
        let start = Instant::now();
        for (c, samples) in pcm.chunks_exact(chunk).enumerate() {
            pace(args, start, budget, c * args.encoder_chunk);
            let first_step = Instant::now();
            let data = samples.iter().map(|&s| Q::T::from_f32(s)).collect();
            let t0 = Instant::now();
            let x = Tensor::from_vec(data, (1, 1, chunk), &xn::CPU)?;
            let emb = model.gemimi.seanet(&x, &mut stream.gemimi)?;
            let t1 = Instant::now();
            let x = model.gemimi.transformer(&emb, &mut stream.gemimi)?;
            let t2 = Instant::now();
            let latent = model.gemimi.latent_head(&x)?;
            let t3 = Instant::now();
            // An encoder call covers `encoder_chunk` steps: each gets an equal share.
            let n = args.encoder_chunk as u32;
            let shares = [(t1 - t0) / n, (t2 - t1) / n, (t3 - t2) / n];
            for i in 0..args.encoder_chunk {
                let row = latent.narrow(1, i..i + 1)?.contiguous()?;
                let t4 = Instant::now();
                model.trunk.step(&row, &mut stream.trunk)?;
                let trunk = t4.elapsed();
                let t5 = Instant::now();
                if let Some(vad) = &model.vad {
                    vad.inactivity(stream.trunk.taps())?;
                }
                let vad = t5.elapsed();
                if measured {
                    for (stage, d) in shares.iter().chain([&trunk, &vad]).enumerate() {
                        times[stage].push(*d);
                    }
                }
            }
            if measured && c == 0 {
                first.push(first_step.elapsed());
            }
        }
        // What an app does when the speech ends: silence until the text has caught up, as
        // fast as the device runs it.
        let t = Instant::now();
        stream.flush()?;
        if measured {
            flush.push(t.elapsed());
        }
    }

    let total = sum(&times);
    let encoder = sum(&times[..3]);
    let mut stages: Vec<(String, Vec<Duration>)> = names
        .iter()
        .map(|s| s.to_string())
        .zip(times)
        .filter(|(name, _)| name != "vad" || model.vad.is_some())
        .collect();
    stages.push(("encoder".to_string(), encoder));
    let flush_steps = model.config.flush_steps();
    Ok(Report { name: "graphon", load, steps, budget, flush_steps, first, flush, stages, total })
}

fn graphlet<Q, C>(
    args: &Args,
    checkpoint: &Checkpoint,
    config: graphlet::Config,
    pcm: &[f32],
) -> Result<Report>
where
    Q: BackendQ<B = xn::CpuDevice>,
    C: BackendQ<T = Q::T, B = Q::B>,
{
    if args.encoder_chunk != 1 {
        bail!("--encoder-chunk: Graphlet encodes the audio as it arrives");
    }
    let start = Instant::now();
    let model = Arc::new(Graphlet::<Q, C>::load_files(config, &checkpoint.weights, xn::CPU)?);
    let load = start.elapsed();
    let frame = model.config.frame_size();
    if pcm.len() < 2 * frame {
        bail!("{} samples of audio is less than two steps' {}", pcm.len(), 2 * frame);
    }
    let budget = Duration::from_secs_f64(1.0 / model.config.frame_rate);

    let names = ["encoder", "lm"];
    let mut times: Vec<Vec<Duration>> = vec![Vec::new(); names.len()];
    let (mut first, mut flush) = (Vec::new(), Vec::new());
    for iter in 0..args.warmup + args.iters {
        let mut stream = model.stream()?;
        let measured = iter >= args.warmup;
        let start = Instant::now();
        let mut stepped = false;
        for (c, samples) in pcm.chunks_exact(frame).enumerate() {
            pace(args, start, budget, c);
            let step = Instant::now();
            stream.encode(samples)?;
            let encoder = step.elapsed();
            let lm = Instant::now();
            let mut ran = 0;
            while stream.step()?.is_some() {
                ran += 1;
            }
            let lm = lm.elapsed();
            // The front end reads one sample past a step's audio, so a step's latent frame
            // completes with the next push: the first push runs no step.
            if measured && ran > 0 {
                if !stepped {
                    first.push(step.elapsed());
                }
                times[0].push(encoder);
                times[1].push(lm);
            }
            stepped |= ran > 0;
        }
        let t = Instant::now();
        stream.flush()?;
        if measured {
            flush.push(t.elapsed());
        }
    }

    // The steps each iteration timed: all but the last, which only runs in the flush.
    let steps = times[0].len() / args.iters;
    let total = sum(&times);
    let stages = names.iter().map(|s| s.to_string()).zip(times).collect();
    let flush_steps = model.config.flush_steps();
    Ok(Report { name: "graphlet", load, steps, budget, flush_steps, first, flush, stages, total })
}

fn print(args: &Args, report: Report) {
    let Report { name, load, steps, budget, flush_steps, first, flush, stages, total } = report;
    let audio = steps as f64 * budget.as_secs_f64();
    let chunk = if args.encoder_chunk > 1 {
        format!(", encoder chunk {}", args.encoder_chunk)
    } else {
        String::new()
    };
    println!(
        "{name} bench: {steps} steps ({audio:.1} s of audio) x {} iters, {} threads, text decoder {}, encoder {}{chunk}{}",
        args.iters,
        xn::get_num_threads(),
        args.quant,
        args.encoder_quant,
        if args.realtime { ", real time" } else { "" }
    );
    println!("  load        {:8.1} ms", ms(load));
    let mean = |xs: &[Duration]| ms(xs.iter().sum::<Duration>() / xs.len() as u32);
    println!(
        "  first {:<5} {:8.1} ms   compute on top of the model's fixed text delay",
        if args.encoder_chunk == 1 { "step" } else { "call" },
        mean(&first)
    );
    println!(
        "  flush       {:8.1} ms   end of speech to the end of the flush: {flush_steps} silent steps back to back",
        mean(&flush),
    );
    println!("  stage          mean      p50      p90      p99      max   (ms per step)");
    for (name, mut xs) in stages.into_iter().chain([("total".to_string(), total.clone())]) {
        let mean = xs.iter().sum::<Duration>() / xs.len() as u32;
        xs.sort();
        println!(
            "  {name:<9} {:8.2} {:8.2} {:8.2} {:8.2} {:8.2}",
            ms(mean),
            ms(percentile(&xs, 0.5)),
            ms(percentile(&xs, 0.9)),
            ms(percentile(&xs, 0.99)),
            ms(*xs.last().unwrap())
        );
    }
    let total_mean = total.iter().sum::<Duration>() / total.len() as u32;
    let over = total.iter().filter(|d| **d > budget).count();
    println!(
        "  rtf {:.4}  ({:.1}x real time), steps over the {:.0} ms budget: {over}/{}",
        total_mean.as_secs_f64() / budget.as_secs_f64(),
        budget.as_secs_f64() / total_mean.as_secs_f64(),
        ms(budget),
        total.len()
    );
}

fn run<Q, C>(args: &Args, checkpoint: &Checkpoint, config: Config, pcm: &[f32]) -> Result<()>
where
    Q: BackendQ<B = xn::CpuDevice>,
    C: BackendQ<T = Q::T, B = Q::B>,
{
    let report = match config {
        Config::Graphon(config) => graphon::<Q, C>(args, checkpoint, config, pcm)?,
        Config::Graphlet(config) => graphlet::<Q, C>(args, checkpoint, config, pcm)?,
    };
    print(args, report);
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.encoder_chunk == 0 || args.iters == 0 {
        bail!("--encoder-chunk and --iters must be at least 1");
    }
    if let Some(threads) = args.threads {
        xn::set_num_threads(threads);
    }
    let q8 = |quant: &str| matches!(quant, "q8_0" | "q8");
    let weights = match q8(&args.quant) && q8(&args.encoder_quant) {
        true => Weights::Q8,
        false => Weights::Float,
    };
    let checkpoint = Checkpoint::open(&args.model, weights)?;
    let path = &checkpoint.config;
    let (config, sr) = match checkpoint.arch {
        Arch::Graphon => {
            let config = config::Config::load(path)?;
            let sr = config.sample_rate;
            (Config::Graphon(config), sr)
        }
        Arch::Graphlet => {
            let config = graphlet::Config::load(path)?;
            let sr = config.sample_rate();
            (Config::Graphlet(config), sr)
        }
    };
    let pcm = match &args.audio {
        Some(path) => ptts::audio::load_mono_at(path, sr as u32)?,
        None => (0..(args.seconds * sr as f64) as usize)
            .map(|i| {
                let t = i as f32 / sr as f32;
                0.1 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.01 * (((i as u64).wrapping_mul(2654435761) % 1000) as f32 / 500.0 - 1.0)
            })
            .collect(),
    };

    type F32 = xn::Unquantized<f32, xn::CpuDevice>;
    use xn::quantized::{Q40F32, Q80F32};
    macro_rules! encoder {
        ($q:ty) => {
            match args.encoder_quant.as_str() {
                "f32" => run::<$q, F32>(&args, &checkpoint, config, &pcm),
                "q8_0" | "q8" => run::<$q, Q80F32>(&args, &checkpoint, config, &pcm),
                "q4_0" | "q4" => run::<$q, Q40F32>(&args, &checkpoint, config, &pcm),
                other => bail!("unsupported --encoder-quant {other}"),
            }
        };
    }
    match args.quant.as_str() {
        "f32" => encoder!(F32),
        "q8_0" | "q8" => encoder!(Q80F32),
        "q4_0" | "q4" => encoder!(Q40F32),
        other => bail!("unsupported --quant {other}"),
    }
}
