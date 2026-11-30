//! Transcribe audio files with a Graphon or Graphlet export.
//!
//! ```bash
//! cargo run -r -p graphon --example transcribe -- --model graphon-export a.wav b.flac
//! ```
//!
//! Prints one line per file: its name and the transcript.

use anyhow::Result;
use clap::Parser;
use graphon::graphlet::Graphlet;
use graphon::tokenizer::Pieces;
use graphon::{Arch, Graphon};
use ptts::Tokenizer;
use xn::BackendQ;

#[derive(Parser, Debug)]
struct Args {
    /// Export directory with its config.json, weights and tokenizer.json.
    #[arg(long)]
    model: std::path::PathBuf,

    /// Weights of the text decoder and the encoder's transformer: f32 or q8_0, quantized at
    /// load. The GPU takes f32 only.
    #[arg(long, default_value = "f32")]
    quant: String,

    /// cpu, or cuda (with the `cuda` feature; Graphon only).
    #[arg(long, default_value = "cpu")]
    device: String,

    #[arg(long)]
    threads: Option<usize>,

    /// Print every step's token id.
    #[arg(long)]
    tokens: bool,

    /// Steps of silence fed after the audio for the last words, instead of the stream's default.
    #[arg(long)]
    flush_steps: Option<usize>,

    /// Also write each file's audio, as the model reads it, to `<dir>/<stem>.f32`: raw
    /// little-endian f32 at the model's sample rate.
    #[arg(long)]
    save_pcm: Option<std::path::PathBuf>,

    /// Write each file's voice activity to `<dir>/<stem>.tsv`, one row per step: the step, the
    /// seconds of audio read so far, the token, then for each of the model's windows the
    /// probability that no speech follows within it. Needs a model with voice activity heads.
    #[arg(long)]
    vad: Option<std::path::PathBuf>,

    files: Vec<std::path::PathBuf>,
}

/// What transcribing needs from either model's stream.
trait Steps {
    fn push(&mut self, pcm: &[f32]) -> xn::Result<Vec<u32>>;
    fn is_text(&self, token: u32) -> bool;
    /// Run the steps whose audio was pushed but that are still waiting, feeding no silence.
    fn finish(&mut self) -> xn::Result<Vec<u32>>;
    /// The voice activity heads' output after the last step; empty without them.
    fn inactivity(&self) -> &[f32] {
        &[]
    }
}

impl<Q: BackendQ, C: BackendQ<T = Q::T, B = Q::B>> Steps for graphon::Stream<'_, Q, C> {
    fn push(&mut self, pcm: &[f32]) -> xn::Result<Vec<u32>> {
        graphon::Stream::push(self, pcm)
    }
    fn is_text(&self, token: u32) -> bool {
        graphon::Stream::is_text(self, token)
    }
    fn inactivity(&self) -> &[f32] {
        graphon::Stream::inactivity(self)
    }
    fn finish(&mut self) -> xn::Result<Vec<u32>> {
        graphon::Stream::flush_steps(self, 0)
    }
}

impl<Q: BackendQ, C: BackendQ<T = Q::T, B = Q::B>> Steps for graphon::graphlet::Stream<'_, Q, C> {
    fn push(&mut self, pcm: &[f32]) -> xn::Result<Vec<u32>> {
        graphon::graphlet::Stream::push(self, pcm)
    }
    fn is_text(&self, token: u32) -> bool {
        graphon::graphlet::Stream::is_text(self, token)
    }
    fn finish(&mut self) -> xn::Result<Vec<u32>> {
        graphon::graphlet::Stream::flush_steps(self, 0)
    }
}

/// The model's audio format and defaults.
struct Format {
    sample_rate: usize,
    frame: usize,
    flush: usize,
    /// The voice activity windows' column headers, when writing them.
    windows: Option<String>,
}

fn files<S: Steps>(
    args: &Args,
    format: Format,
    mut stream: impl FnMut() -> xn::Result<S>,
) -> Result<()> {
    let pieces = Pieces::load(&args.model.join("tokenizer.json"))?;
    let Format { sample_rate, frame, .. } = format;
    let flush = args.flush_steps.unwrap_or(format.flush);
    for dir in [&args.save_pcm, &args.vad].into_iter().flatten() {
        std::fs::create_dir_all(dir)?;
    }
    for file in args.files.iter() {
        let pcm = ptts::audio::load_mono_at(file, sample_rate as u32)?;
        if let Some(dir) = &args.save_pcm {
            let stem = file.file_stem().unwrap_or_default().to_string_lossy();
            let bytes: Vec<u8> = pcm.iter().flat_map(|s| s.to_le_bytes()).collect();
            std::fs::write(dir.join(format!("{stem}.f32")), bytes)?;
        }
        let mut stream = stream()?;
        // The audio, its last frame padded, then the flush's silence, one step at a time.
        let mut padded = pcm;
        padded.resize((padded.len().div_ceil(frame) + flush) * frame, 0.0);
        let mut tokens = Vec::with_capacity(padded.len() / frame);
        let mut rows = format!("step\tseconds\ttoken{}\n", format.windows.as_deref().unwrap_or(""));
        for (c, samples) in padded.chunks(frame).enumerate() {
            for token in stream.push(samples)? {
                if format.windows.is_some() {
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
        // Graphlet's front end reads one sample past a step's audio: its last step is still due.
        tokens.extend(stream.finish()?);
        if let Some(dir) = &args.vad {
            let stem = file.file_stem().unwrap_or_default().to_string_lossy();
            std::fs::write(dir.join(format!("{stem}.tsv")), rows)?;
        }
        if args.tokens {
            println!("{tokens:?}");
        }
        let text: Vec<u32> = tokens.into_iter().filter(|&t| stream.is_text(t)).collect();
        println!("{}\t{}", file.display(), pieces.decode(&text)?.trim());
    }
    Ok(())
}

fn transcribe<Q: BackendQ>(args: &Args, device: Q::B) -> Result<()> {
    match Arch::of(&args.model)? {
        Arch::Graphon => {
            let model = Graphon::<Q>::load(&args.model, device)?;
            let windows = match (&args.vad, &model.vad) {
                (Some(_), Some(vad)) => {
                    Some(vad.windows().iter().map(|w| format!("\tsilent_{w}s")).collect())
                }
                (Some(_), None) => {
                    anyhow::bail!("--vad: {} has no voice activity heads", args.model.display())
                }
                (None, _) => None,
            };
            let config = &model.config;
            let format = Format {
                sample_rate: config.sample_rate,
                frame: config.frame_size(),
                flush: config.flush_steps(),
                windows,
            };
            files(args, format, || {
                let mut stream = model.stream()?;
                stream.set_vad(args.vad.is_some());
                Ok(stream)
            })
        }
        Arch::Graphlet => {
            if args.vad.is_some() {
                anyhow::bail!("--vad: {} has no voice activity heads", args.model.display())
            }
            let model = Graphlet::<Q>::load(&args.model, device)?;
            let config = &model.config;
            let format = Format {
                sample_rate: config.sample_rate(),
                frame: config.frame_size(),
                flush: config.flush_steps(),
                windows: None,
            };
            files(args, format, || model.stream())
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(threads) = args.threads {
        xn::set_num_threads(threads);
    }
    match (args.device.as_str(), args.quant.as_str()) {
        ("cpu", "f32") => transcribe::<xn::Unquantized<f32, xn::CpuDevice>>(&args, xn::CPU),
        ("cpu", "q8_0" | "q8") => transcribe::<xn::quantized::Q80F32>(&args, xn::CPU),
        #[cfg(feature = "cuda")]
        ("cuda", "f32") => {
            if Arch::of(&args.model)? == Arch::Graphlet {
                anyhow::bail!("--device cuda: Graphlet runs on the CPU only");
            }
            let device = xn::cuda_backend::Device::new(0)?;
            transcribe::<xn::Unquantized<f32, xn::cuda_backend::Device>>(&args, device)
        }
        (device, quant) => anyhow::bail!("unsupported --device {device} with --quant {quant}"),
    }
}
