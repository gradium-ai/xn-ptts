//! Compare an exported Graphon bundle with `graphon` on the CPU in f32, on audio files.
//!
//! ```bash
//! cargo run --release -p ptts-coreml --example check_graphon -- --model export --bundle out a.wav
//! ```
//!
//! For each file it prints both transcripts, how many steps' tokens agree, the first that does
//! not, and the largest difference in the voice activity probabilities up to there. After one
//! differing token the two read different text, so later ones can differ too.
//!
//! `--unit ane` and `--unit cpu` run the bundle through Core ML, on Apple, and time its steps.
//! `--unit eval`, the default, runs it anywhere through the tests' evaluator, slowly: it rounds
//! every result to fp16 but says nothing of Core ML itself.

use anyhow::Result;
use clap::Parser;
use graphon::SpeechStream;
use graphon::checkpoint::{Checkpoint, Weights};
use graphon::tokenizer::Pieces;
use ptts::Tokenizer;
use ptts_coreml::graphon::stream::{Graph, Host, Step, Stream};
use ptts_coreml::graphon::{ENCODER, TRUNK};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

#[path = "../tests/eval/mod.rs"]
mod eval;

type Reference = graphon::Graphon<xn::Unquantized<f32, xn::CpuDevice>>;

#[derive(Parser, Debug)]
struct Args {
    /// The export the bundle was made from.
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    bundle: PathBuf,
    /// eval, or on Apple cpu or ane.
    #[arg(long, default_value = "eval")]
    unit: String,
    /// Only the first seconds of each file.
    #[arg(long)]
    seconds: Option<f64>,
    files: Vec<PathBuf>,
}

/// One file through both, as the report to print.
fn compare<G: Graph>(
    args: &Args,
    file: &Path,
    reference: &Arc<Reference>,
    pieces: &Pieces,
    mut stream: Stream<G>,
) -> Result<String> {
    let cfg = &reference.config;
    let frame = cfg.frame_size();
    let mut pcm = ptts::audio::load_mono_at(file, cfg.sample_rate as u32)?;
    if let Some(s) = args.seconds {
        pcm.truncate((s * cfg.sample_rate as f64) as usize);
    }
    pcm.resize((pcm.len().div_ceil(frame) + cfg.flush_steps()) * frame, 0.0);
    let mut cpu = reference.stream()?;
    let (mut want, mut got, mut times) = (Vec::new(), Vec::new(), Vec::<Duration>::new());
    for samples in pcm.chunks(frame) {
        let token = cpu.step(samples)?;
        want.push(Step { token, inactivity: cpu.inactivity().to_vec() });
        let start = std::time::Instant::now();
        got.push(stream.step(samples).map_err(anyhow::Error::msg)?);
        times.push(start.elapsed());
    }
    let pairs = || want.iter().zip(&got);
    let agree = pairs().filter(|(a, b)| a.token == b.token).count();
    let first = pairs().position(|(a, b)| a.token != b.token);
    let probabilities = pairs().take(first.unwrap_or(want.len()));
    let vad = probabilities.flat_map(|(a, b)| a.inactivity.iter().zip(&b.inactivity));
    let vad = vad.map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let text = |steps: &[Step]| -> Result<String> {
        let ids = steps.iter().map(|s| s.token).filter(|&t| cfg.text.is_text(t));
        Ok(pieces.decode(&ids.collect::<Vec<_>>())?.trim().to_string())
    };
    times.sort();
    let ms = |q: usize| times[(times.len() - 1) * q / 100].as_secs_f64() * 1e3;
    Ok(format!(
        "{}\n  cpu    {}\n  bundle {}\n  tokens {agree}/{}, first difference {first:?}, voice \
         activity within {vad:.4}, step median {:.2} ms, p95 {:.2} ms",
        file.display(),
        text(&want)?,
        text(&got)?,
        want.len(),
        ms(50),
        ms(95),
    ))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let checkpoint = Checkpoint::open(&args.model, Weights::Float)?;
    let reference = Arc::new(Reference::load(&checkpoint, xn::CPU)?);
    let pieces = Pieces::load(&checkpoint.tokenizer)?;
    if args.unit == "eval" {
        let host = Arc::new(Host::open(&args.bundle).map_err(anyhow::Error::msg)?);
        let open = |name: &str| {
            let package = args.bundle.join(format!("{name}.mlpackage"));
            Arc::new(eval::Program::open(&package, true))
        };
        let (encoder, trunk) = (open(ENCODER), open(TRUNK));
        // Nothing is timed here worth keeping apart, so the files run side by side.
        return std::thread::scope(|s| {
            let mut threads = Vec::new();
            for file in &args.files {
                let graph = eval::Evaluated::new;
                let stream = Stream::new(host.clone(), graph(&encoder), graph(&trunk));
                let (args, reference, pieces) = (&args, &reference, &pieces);
                threads.push(s.spawn(move || compare(args, file, reference, pieces, stream)));
            }
            threads.into_iter().try_for_each(|t| {
                println!("{}", t.join().expect("a check panicked")?);
                Ok(())
            })
        });
    }
    #[cfg(target_vendor = "apple")]
    {
        use ptts_coreml::run::Compute;
        let unit = match args.unit.as_str() {
            "cpu" => Compute::CpuOnly,
            "ane" => Compute::CpuAndNeuralEngine,
            unit => anyhow::bail!("no unit {unit}"),
        };
        let start = std::time::Instant::now();
        let model = ptts_coreml::graphon::driver::Graphon::load(&args.bundle, unit);
        let model = model.map_err(anyhow::Error::msg)?;
        println!("loaded in {:.1} s", start.elapsed().as_secs_f64());
        for file in &args.files {
            let stream = model.stream().map_err(anyhow::Error::msg)?;
            println!("{}", compare(&args, file, &reference, &pieces, stream)?);
        }
        Ok(())
    }
    #[cfg(not(target_vendor = "apple"))]
    anyhow::bail!("--unit {} needs an Apple system", args.unit)
}
