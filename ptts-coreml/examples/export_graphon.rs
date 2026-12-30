//! Export a Graphon checkpoint as Core ML models for the Neural Engine.
//!
//! Writes one directory: the encoder and the trunk as ML Programs, the few tensors the driver
//! applies on the host, the export's own `config.json` and `tokenizer.json`, and a `bundle.json`
//! with every file's size and SHA-256. `ptts_stt_new`, and so `Graphon.load` in Swift, take the
//! directory in place of an export folder. It runs on any system.
//!
//! ```bash
//! cargo run --release -p ptts-coreml --example export_graphon --features gguf -- path/to/export out
//! ```

use anyhow::{Context, Result};
use clap::Parser;
use graphon::Arch;
use graphon::checkpoint::{Checkpoint, Weights as Format};
use ptts_coreml::{Weights, graphon as graphs};
use std::path::{Path, PathBuf};

#[derive(Parser, Debug)]
#[command(about = "Export a Graphon checkpoint as Core ML models")]
struct Args {
    /// The export: a folder with config.json, model.safetensors, gemimi.safetensors and
    /// tokenizer.json. q8_0 GGUF files are taken when it has no safetensors.
    model: PathBuf,
    /// Output directory.
    out: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let ck = Checkpoint::open(&args.model, Format::Float)?;
    let (Arch::Graphon, Some(encoder)) = (ck.arch, &ck.encoder) else {
        anyhow::bail!("{} is a Graphlet export: only Graphon has graphs", args.model.display())
    };
    let config = graphon::config::Config::load(&ck.config)?;
    let open = |path: &Path| {
        match path.extension().is_some_and(|e| e == "gguf") {
            true => Weights::open_gguf(path),
            false => Weights::open(path),
        }
        .map_err(anyhow::Error::msg)
    };
    std::fs::create_dir_all(&args.out)?;
    // A stale compiled graph would be loaded in place of the one written here.
    for name in [graphs::ENCODER, graphs::TRUNK] {
        let compiled = args.out.join(format!("{name}.mlmodelc"));
        anyhow::ensure!(!compiled.exists(), "{} exists: export elsewhere", compiled.display());
    }
    graphs::write_bundle(&args.out, &config, &open(&ck.weights)?, &open(encoder)?)
        .map_err(anyhow::Error::msg)?;
    std::fs::copy(&ck.config, args.out.join("config.json"))?;
    std::fs::copy(&ck.tokenizer, args.out.join("tokenizer.json"))?;

    // As `export_coreml` writes it, so that `PhononModels` in Swift can fetch and check either.
    let mut files = Vec::new();
    list_files(&args.out, &args.out, &mut files).context("listing the bundle")?;
    files.sort_by(|a: &serde_json::Value, b| a["path"].as_str().cmp(&b["path"].as_str()));
    let size: u64 = files.iter().filter_map(|f| f["size"].as_u64()).sum();
    let built = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs();
    let meta = serde_json::json!({ "model": graphs::MODEL, "built": built, "files": files });
    std::fs::write(args.out.join("bundle.json"), serde_json::to_vec_pretty(&meta)?)?;
    println!("wrote {} ({:.0} MB)", args.out.display(), size as f64 / 1e6);
    Ok(())
}

fn list_files(root: &Path, dir: &Path, out: &mut Vec<serde_json::Value>) -> Result<()> {
    use sha2::Digest;
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            list_files(root, &path, out)?;
        } else if path.file_name().is_some_and(|n| n != "bundle.json") {
            let bytes = std::fs::read(&path)?;
            let parts = path.strip_prefix(root)?.components();
            let parts: Vec<_> = parts.map(|c| c.as_os_str().to_string_lossy()).collect();
            out.push(serde_json::json!({
                "path": parts.join("/"),
                "size": bytes.len(),
                "sha256": format!("{:x}", sha2::Sha256::digest(&bytes)),
            }));
        }
    }
    Ok(())
}
