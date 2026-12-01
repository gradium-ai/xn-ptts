//! Transcribe speech on the command line with Graphon or Graphlet.
//!
//! ```text
//! graphon --model /path/to/export speech.wav
//! arecord -q -f S16_LE -r 16000 -c 1 -t raw | graphon --model /path/to/export -
//! ```
//!
//! Everything between the audio and the words is `graphon::transcriber`; what is left here is
//! argument parsing, reading the audio, and printing the words.

use anyhow::{Context, Result};
use clap::Parser;
use graphon::checkpoint::{Checkpoint, Weights};
use graphon::transcriber::{Event, Session, SessionOptions, Transcriber};
use ptts::audio::Resampler;
use ptts::synth::DeviceKind;
use std::io::{Read, Write};
use std::time::Instant;

/// Default tracing directives. `RUST_LOG` overrides these.
const LOG_DIRECTIVES: &str = "info,symphonia=warn,xet=warn,xet_client=warn,xet_data=warn,xet_runtime=warn,xet_core_structures=warn";

/// Threads when `--threads` is not given, at most: one stream gains nothing from more, and on
/// many cores it slows down.
const DEFAULT_THREADS: usize = 4;

/// The end-of-turn heads' probability of silence, in their longest window, past which the
/// speaker on standard input has finished a turn.
const END_OF_TURN: f32 = 0.5;

#[derive(Parser, Debug)]
#[command(name = "graphon", version, about = "Transcribe speech with Graphon")]
struct Args {
    /// Audio files to transcribe, in any common format (WAV, FLAC, MP3, Ogg, ...), or `-` alone
    /// for raw audio on standard input, transcribed as it arrives: 16-bit little-endian mono
    /// samples at --rate.
    #[arg(required = true, value_name = "FILE")]
    inputs: Vec<String>,

    /// The model: a Graphon or Graphlet export, as a local folder with its config.json, weights
    /// and tokenizer.json, or a Hugging Face repo as hf://owner/name or
    /// hf://owner/name@revision, downloaded and cached on first use.
    #[arg(long)]
    model: String,

    /// Weights of the model's linears: f32, or q8_0, read from the export's q8_0 GGUF files
    /// when it has them and quantized at load otherwise.
    #[arg(long, default_value = "f32")]
    quant: String,

    /// Device to run on: auto, cpu or cuda. Graphon runs on CUDA with f32 weights in a build
    /// with the `cuda` feature, which `auto` then picks; everything else runs on the CPU.
    #[arg(long, default_value = "auto")]
    device: String,

    /// Number of CPU threads for tensor ops. Defaults to four, or fewer on a CPU with fewer
    /// cores.
    #[arg(long)]
    threads: Option<usize>,

    /// Print each word on a line of its own, after where it starts and ends in the audio in
    /// seconds, separated by tabs.
    #[arg(long)]
    words: bool,

    /// Sample rate of the raw audio on standard input, in Hz.
    #[arg(long, default_value_t = 16000)]
    rate: usize,
}

fn main() -> std::process::ExitCode {
    match run(Args::parse()) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        // Standard output closed early, as `graphon ... | head` does: nothing left to do.
        Err(e)
            if e.downcast_ref::<std::io::Error>().map(|e| e.kind())
                == Some(std::io::ErrorKind::BrokenPipe) =>
        {
            std::process::ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Error: {e:?}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn run(args: Args) -> Result<()> {
    let stdin = args.inputs.iter().any(|input| input == "-");
    anyhow::ensure!(!stdin || args.inputs.len() == 1, "`-` reads standard input, alone");
    anyhow::ensure!(args.rate > 0, "--rate must be positive");
    // Refused before anything is downloaded.
    let weights = match args.quant.as_str() {
        "f32" => Weights::Float,
        "q8_0" | "q8" => Weights::Q8,
        quant => anyhow::bail!("unsupported --quant {quant}; use f32 or q8_0"),
    };
    let device = args.device.parse::<DeviceKind>()?;
    anyhow::ensure!(
        matches!(device, DeviceKind::Auto | DeviceKind::Cpu | DeviceKind::Cuda),
        "unsupported --device {}; use auto, cpu or cuda",
        args.device
    );
    if device == DeviceKind::Cuda {
        anyhow::ensure!(
            cfg!(feature = "cuda"),
            "this build has no CUDA: build with `--features cuda`"
        );
        anyhow::ensure!(weights == Weights::Float, "q8_0 weights run on the CPU; CUDA takes f32");
    }
    for input in args.inputs.iter().filter(|input| *input != "-") {
        anyhow::ensure!(std::path::Path::new(input).is_file(), "no audio file at {input}");
    }
    // Must happen before the first tensor op, since it sets the size of rayon's global pool.
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    xn::set_num_threads(args.threads.unwrap_or(cores.min(DEFAULT_THREADS)));
    init_tracing();

    tracing::info!("loading model");
    let checkpoint = Checkpoint::locate(&args.model, weights)?;
    let transcriber = Transcriber::load(&checkpoint, weights, device)
        .with_context(|| format!("loading {}", args.model))?;
    let info = transcriber.info();
    tracing::info!(
        arch = ?checkpoint.arch,
        device = transcriber.device_name(),
        weights = args.quant,
        sample_rate = info.sample_rate,
        end_of_turn = !info.vad_windows.is_empty(),
        "model loaded"
    );

    let mut out = Output { stdout: std::io::stdout().lock(), words: args.words, line: 0 };
    if stdin {
        let start = Instant::now();
        let mut live = Live::new(&transcriber, args.rate)?;
        listen(&mut live, args.rate, &mut out)?;
        report("standard input", live.session.duration_s(), start);
        return Ok(());
    }
    for input in &args.inputs {
        let start = Instant::now();
        let (pcm, rate) = ptts::audio::decode_file(input.as_ref())?;
        let mut live = Live::new(&transcriber, rate as usize)?;
        let mut words = vec![];
        let mut collect = |event| {
            words.extend(word(event));
            Ok(())
        };
        // A tenth of a second at a time, as a live stream comes, so the words are those the
        // same audio gives on standard input.
        for piece in pcm.chunks((rate as usize).div_ceil(10)) {
            live.run(piece, false, &mut collect)?;
        }
        live.run(&[], true, &mut collect)?;
        let name = (args.inputs.len() > 1).then_some(input.as_str());
        out.file(name, &words)?;
        report(input, live.session.duration_s(), start);
    }
    Ok(())
}

/// Transcribe standard input as it arrives, until it ends. With end-of-turn heads, a turn's
/// last words are brought out once the speaker has finished it, and it ends its line.
fn listen(live: &mut Live, rate: usize, out: &mut Output<impl Write>) -> Result<()> {
    let windows = live.session.info().vad_windows.len();
    let mut stdin = std::io::stdin().lock();
    // A tenth of a second at most per read, and less when that is all there is.
    let mut bytes = vec![0u8; rate.div_ceil(10) * 2];
    let mut odd = None;
    let mut silent = 0f32;
    loop {
        let n = match stdin.read(&mut bytes) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e).context("reading standard input"),
        };
        let mut pcm = Vec::with_capacity(n / 2 + 1);
        let mut rest = &bytes[..n];
        if let Some(low) = odd.take() {
            pcm.push(sample([low, rest[0]]));
            rest = &rest[1..];
        }
        let (pairs, tail) = rest.as_chunks::<2>();
        odd = tail.first().copied();
        pcm.extend(pairs.iter().map(|&b| sample(b)));
        live.run(&pcm, false, &mut |event| match event {
            Event::Step { inactivity, .. } if inactivity.len() == windows && windows > 0 => {
                silent = inactivity[windows - 1].1;
                Ok(())
            }
            event => out.live(event),
        })?;
        if out.line > 0 && silent > END_OF_TURN {
            live.run(&[], true, &mut |event| out.live(event))?;
            out.end_line()?;
        }
    }
    live.run(&[], true, &mut |event| out.live(event))?;
    out.end_line()
}

fn sample(bytes: [u8; 2]) -> f32 {
    i16::from_le_bytes(bytes) as f32 / 32768.0
}

/// A word, with where it starts and ends in seconds.
type Word = (String, f64, f64);

fn word(event: Event) -> Option<Word> {
    match event {
        Event::Word { text, start_s, stop_s } => Some((text, start_s, stop_s)),
        Event::Step { .. } => None,
    }
}

/// A session, and the resampling the audio goes through on its way to it.
struct Live {
    session: Session,
    /// `None` when the audio comes at the model's rate.
    resample: Option<Resampler>,
}

impl Live {
    /// A session for audio at `rate` Hz.
    fn new(transcriber: &Transcriber, rate: usize) -> Result<Self> {
        let to = transcriber.info().sample_rate;
        // In 10 ms chunks, as the servers resample their streams.
        let resample = (rate != to).then(|| Resampler::new(rate, to, rate.div_ceil(100)));
        let session = transcriber.session(&SessionOptions::default())?;
        Ok(Self { session, resample: resample.transpose()? })
    }

    /// Run `pcm`, then the flush after it when `flush`; `emit` gets what the steps give.
    fn run(
        &mut self,
        pcm: &[f32],
        flush: bool,
        emit: &mut dyn FnMut(Event) -> Result<()>,
    ) -> Result<()> {
        let mut pcm = match &mut self.resample {
            Some(resample) => resample.push(pcm)?,
            None => pcm.to_vec(),
        };
        if flush && let Some(resample) = &mut self.resample {
            pcm.extend(resample.flush()?);
        }
        // The session's callback cannot fail; the first error is kept and returned after.
        let mut error = None;
        let mut emit = |event| {
            if error.is_none() {
                error = emit(event).err();
            }
        };
        self.session.push(&pcm, &mut emit)?;
        if flush {
            self.session.flush(&mut emit)?;
        }
        error.map_or(Ok(()), Err)
    }
}

/// Where the words go.
struct Output<W> {
    stdout: W,
    /// One word per line, with its times.
    words: bool,
    /// Words on the current line of live text.
    line: usize,
}

impl<W: Write> Output<W> {
    /// A file's words: its text on one line, or a line per word with `--words`, after the
    /// file's name when there are several files.
    fn file(&mut self, name: Option<&str>, words: &[Word]) -> Result<()> {
        let prefix = name.map(|name| format!("{name}\t")).unwrap_or_default();
        if self.words {
            for (text, start, stop) in words {
                writeln!(self.stdout, "{prefix}{start:.2}\t{stop:.2}\t{text}")?;
            }
        } else {
            let text: Vec<&str> = words.iter().map(|(text, ..)| text.as_str()).collect();
            writeln!(self.stdout, "{prefix}{}", text.join(" "))?;
        }
        Ok(self.stdout.flush()?)
    }

    /// A word of live text, printed as soon as it is written.
    fn live(&mut self, event: Event) -> Result<()> {
        let Some((text, start, stop)) = word(event) else { return Ok(()) };
        if self.words {
            writeln!(self.stdout, "{start:.2}\t{stop:.2}\t{text}")?;
        } else {
            write!(self.stdout, "{}{text}", if self.line > 0 { " " } else { "" })?;
        }
        self.line += 1;
        Ok(self.stdout.flush()?)
    }

    /// End the line of live text, if one was started.
    fn end_line(&mut self) -> Result<()> {
        if self.line > 0 && !self.words {
            writeln!(self.stdout)?;
        }
        self.line = 0;
        Ok(self.stdout.flush()?)
    }
}

/// Log how long transcribing `seconds` of audio took.
fn report(input: &str, seconds: f64, start: Instant) {
    let elapsed = start.elapsed().as_secs_f64();
    let rtf = if seconds > 0.0 { format!("{:.3}", elapsed / seconds) } else { "?".into() };
    tracing::info!("transcribed {seconds:.2}s of {input} in {elapsed:.2}s (RTF={rtf})");
}

fn init_tracing() {
    use tracing_subscriber::{EnvFilter, prelude::*};

    let filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(LOG_DIRECTIVES));
    // Logs go to stderr, so standard output holds nothing but the words.
    let fmt = tracing_subscriber::fmt::Layer::new().with_target(false).with_writer(std::io::stderr);
    tracing_subscriber::registry().with(fmt).with(filter).init();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_and_an_input_are_required() {
        assert!(Args::try_parse_from(["graphon", "a.wav"]).is_err());
        assert!(Args::try_parse_from(["graphon", "--model", "m"]).is_err());
        let args = Args::try_parse_from(["graphon", "--model", "m", "a.wav", "b.flac"]).unwrap();
        assert_eq!(args.inputs, ["a.wav", "b.flac"]);
        assert_eq!((args.quant.as_str(), args.device.as_str(), args.rate), ("f32", "auto", 16000));
    }

    #[test]
    fn samples_are_little_endian() {
        assert_eq!(sample([0x00, 0x80]), -1.0);
        assert_eq!(sample([0x00, 0x40]), 0.5);
        assert_eq!(sample([0x00, 0x00]), 0.0);
    }

    #[test]
    fn several_files_are_named() {
        let mut out = Output { stdout: vec![], words: false, line: 0 };
        let words = [("hello".into(), 0.1, 0.4), ("world".into(), 0.5, 0.9)];
        out.file(Some("a.wav"), &words).unwrap();
        out.file(None, &words).unwrap();
        out.words = true;
        out.file(None, &words[..1]).unwrap();
        let text = String::from_utf8(out.stdout).unwrap();
        assert_eq!(text, "a.wav\thello world\nhello world\n0.10\t0.40\thello\n");
    }

    #[test]
    fn live_words_share_a_line_until_it_ends() {
        let mut out = Output { stdout: vec![], words: false, line: 0 };
        let word = |text: &str| Event::Word { text: text.into(), start_s: 0.0, stop_s: 0.0 };
        out.live(word("hello")).unwrap();
        out.live(Event::Step { index: 0, end_s: 0.08, inactivity: vec![] }).unwrap();
        out.live(word("there")).unwrap();
        out.end_line().unwrap();
        out.end_line().unwrap();
        out.live(word("bye")).unwrap();
        out.end_line().unwrap();
        assert_eq!(String::from_utf8(out.stdout).unwrap(), "hello there\nbye\n");
    }
}
