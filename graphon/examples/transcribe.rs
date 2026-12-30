//! Transcribe audio files with a Graphon or Graphlet export.
//!
//! ```bash
//! cargo run -r -p graphon --example transcribe -- --model graphon-export a.wav b.flac
//! ```
//!
//! `--model` also takes a Hugging Face repo as `hf://owner/name[@revision]`.
//!
//! Prints one line per file: its name and the transcript.

use anyhow::Result;
use clap::Parser;
use graphon::checkpoint::{Checkpoint, Weights};
use graphon::graphlet::Graphlet;
use graphon::tokenizer::Pieces;
use graphon::{Arch, Graphon, SpeechStream};
use ptts::Tokenizer;
use std::sync::Arc;
use xn::BackendQ;

#[derive(Parser, Debug)]
struct Args {
    /// The export: a folder with its config.json, weights and tokenizer.json, or a Hugging Face
    /// repo as hf://owner/name[@revision].
    #[arg(long)]
    model: String,

    /// Weights of the text decoder and the encoder's transformer: f32 or q8_0, quantized at
    /// load, or read from the export's q8_0 GGUF files when it has them. The GPU takes f32 only.
    #[arg(long, default_value = "f32")]
    quant: String,

    /// cpu, or for Graphon cuda, metal or vulkan (each with the feature of its name).
    #[arg(long, default_value = "cpu")]
    device: String,

    #[arg(long)]
    threads: Option<usize>,

    /// Steps of silence fed after the audio for the last words, instead of the stream's default.
    #[arg(long)]
    flush_steps: Option<usize>,

    /// Write each file's voice activity to `<dir>/<stem>.tsv`, one row per step: the step, the
    /// seconds of audio read so far, the token, then for each of the model's windows the
    /// probability that no speech follows within it. Needs a model with voice activity heads.
    #[arg(long)]
    vad: Option<std::path::PathBuf>,

    files: Vec<std::path::PathBuf>,
}

/// Transcribe every file with a fresh stream from `stream`. `windows` holds the voice activity
/// TSV's column headers when writing them.
fn files<S: SpeechStream>(
    args: &Args,
    checkpoint: &Checkpoint,
    windows: Option<String>,
    mut stream: impl FnMut() -> xn::Result<S>,
) -> Result<()> {
    let pieces = Pieces::load(&checkpoint.tokenizer)?;
    if let Some(dir) = &args.vad {
        std::fs::create_dir_all(dir)?;
    }
    for file in args.files.iter() {
        let mut stream = stream()?;
        let (sample_rate, frame) = (stream.sample_rate(), stream.frame_size());
        let flush = args.flush_steps.unwrap_or(stream.default_flush_steps());
        let pcm = ptts::audio::load_mono_at(file, sample_rate as u32)?;
        // The audio, its last frame padded, then the flush's silence, one step at a time.
        let mut padded = pcm;
        padded.resize((padded.len().div_ceil(frame) + flush) * frame, 0.0);
        let mut tokens = Vec::with_capacity(padded.len() / frame);
        let mut rows = format!("step\tseconds\ttoken{}\n", windows.as_deref().unwrap_or(""));
        for (c, samples) in padded.chunks(frame).enumerate() {
            for token in stream.push(samples)? {
                if windows.is_some() {
                    let seconds = ((c + 1) * frame) as f64 / sample_rate as f64;
                    rows += &format!("{}\t{seconds:.2}\t{token}", tokens.len());
                    for p in stream.inactivity() {
                        rows += &format!("\t{p:.4}");
                    }
                    rows += "\n";
                }
                tokens.push(token);
            }
        }
        // Any step still due: Graphlet's front end reads one sample past a step's audio.
        tokens.extend(stream.flush_steps(0)?);
        if let Some(dir) = &args.vad {
            let stem = file.file_stem().unwrap_or_default().to_string_lossy();
            std::fs::write(dir.join(format!("{stem}.tsv")), rows)?;
        }
        let text: Vec<u32> = tokens.into_iter().filter(|&t| stream.is_text(t)).collect();
        println!("{}\t{}", file.display(), pieces.decode(&text)?.trim());
    }
    Ok(())
}

fn transcribe<Q: BackendQ>(args: &Args, checkpoint: &Checkpoint, device: Q::B) -> Result<()> {
    match checkpoint.arch {
        Arch::Graphon => {
            let model = Arc::new(Graphon::<Q>::load(checkpoint, device)?);
            let windows = match (&args.vad, &model.vad) {
                (Some(_), Some(vad)) => {
                    Some(vad.windows().iter().map(|w| format!("\tsilent_{w}s")).collect())
                }
                (Some(_), None) => {
                    anyhow::bail!("--vad: {} has no voice activity heads", args.model)
                }
                (None, _) => None,
            };
            files(args, checkpoint, windows, || {
                let mut stream = model.stream()?;
                stream.set_vad(args.vad.is_some());
                Ok(stream)
            })
        }
        Arch::Graphlet => {
            if args.vad.is_some() {
                anyhow::bail!("--vad: {} has no voice activity heads", args.model)
            }
            let model = Arc::new(Graphlet::<Q>::load(checkpoint, device)?);
            files(args, checkpoint, None, || model.stream())
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(threads) = args.threads {
        xn::set_num_threads(threads);
    }
    // The q8_0 GGUF files, when the export has them, load to the same q8_0 weights.
    let weights =
        if matches!(args.quant.as_str(), "q8_0" | "q8") { Weights::Q8 } else { Weights::Float };
    let checkpoint = Checkpoint::locate(&args.model, weights)?;
    let c = &checkpoint;
    match (args.device.as_str(), args.quant.as_str()) {
        ("cpu", "f32") => transcribe::<xn::Unquantized<f32, xn::CpuDevice>>(&args, c, xn::CPU),
        ("cpu", "q8_0" | "q8") => transcribe::<xn::quantized::Q80F32>(&args, c, xn::CPU),
        (device, "f32") if device != "cpu" && c.arch == Arch::Graphlet => {
            anyhow::bail!("--device {device}: Graphlet runs on the CPU only")
        }
        #[cfg(feature = "cuda")]
        ("cuda", "f32") => {
            let device = xn::cuda_backend::Device::new(0)?;
            transcribe::<xn::Unquantized<f32, _>>(&args, c, device)
        }
        #[cfg(feature = "metal")]
        ("metal", "f32") => {
            let device = xn::metal_backend::Device::new(0)?;
            transcribe::<xn::Unquantized<f32, _>>(&args, c, device)
        }
        #[cfg(feature = "vulkan")]
        ("vulkan", "f32") => {
            let device = xn::vulkan_backend::Device::new(0)?;
            transcribe::<xn::Unquantized<f32, _>>(&args, c, device)
        }
        (device, quant) => anyhow::bail!("unsupported --device {device} with --quant {quant}"),
    }
}
