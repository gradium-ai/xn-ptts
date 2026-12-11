//! Write an export's weights as q8_0 GGUF files, `model.q8.gguf` and, for Graphon,
//! `gemimi.q8.gguf`, next to its float ones or into `--out`.
//!
//! ```bash
//! cargo run -r -p graphon --example quantize -- graphon-export
//! ```
//!
//! A q8_0 model loads the same weights from them as from the float files, from a smaller
//! download; `transcribe --quant q8_0` prefers them when an export has both.

use anyhow::Result;
use clap::Parser;
use graphon::checkpoint::{Checkpoint, Weights};

#[derive(Parser, Debug)]
struct Args {
    /// Export directory with its float safetensors weights.
    model: std::path::PathBuf,

    /// Where to write the GGUF files: the export directory by default.
    #[arg(long)]
    out: Option<std::path::PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let checkpoint = Checkpoint::open(&args.model, Weights::Float)?;
    let out = args.out.as_ref().unwrap_or(&args.model);
    std::fs::create_dir_all(out)?;
    for path in graphon::quantize::write_q8(&checkpoint, out)? {
        let size = std::fs::metadata(&path)?.len();
        println!("wrote {} ({:.1} MB)", path.display(), size as f64 / 1e6);
    }
    Ok(())
}
