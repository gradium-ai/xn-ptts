//! Writes the `prompts.h` the ESP32-P4 port speaks (`esp32/`): each text normalized, split and
//! tokenized as every frontend does, one entry per chunk with its frame budget.
//!
//! ```text
//! cargo run --release -p ptts --example esp32_prompts --features hf -- \
//!     --model /path/to/model --lang en -o esp32/app/main/prompts.h "Hello from Phonon."
//! ```

use anyhow::{Context as _, bail};
use clap::Parser;
use ptts::preprocess::Normalize;
use ptts::tok::Tok;
use ptts::tts_model::{MAX_TOKENS_PER_CHUNK, TTSConfig};
use std::fmt::Write as _;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    /// The model folder, with config.json and tokenizer.json.
    #[arg(long)]
    model: PathBuf,
    /// The text's language for normalization, or `none`.
    #[arg(long)]
    lang: Normalize,
    #[arg(short, long, default_value = "prompts.h")]
    out: PathBuf,
    #[arg(long, default_value_t = 0.3)]
    temperature: f32,
    #[arg(long, default_value_t = 4242424242424242)]
    seed: u64,
    /// The texts to speak, in order.
    #[arg(required = true)]
    texts: Vec<String>,
}

fn c_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let config = args.model.join("config.json");
    let cfg: TTSConfig = serde_json::from_str(
        &std::fs::read_to_string(&config)
            .with_context(|| format!("reading {}", config.display()))?,
    )?;
    let tok = Tok::open(&args.model.join("tokenizer.json"))?;
    let frame_rate = cfg.mimi.frame_rate;
    let mut header = String::from("// written by ptts's esp32_prompts example\n");
    header +=
        "typedef struct { int budget, after, n; const int *tok; const char *text; } prompt_t;\n";
    writeln!(header, "#define PROMPT_TEMPERATURE {:?}f", args.temperature)?;
    writeln!(header, "#define PROMPT_SEED {}ull", args.seed)?;
    let mut entries = Vec::new();
    for text in &args.texts {
        let chunks = ptts::plan::chunks(&tok, text, args.lang, MAX_TOKENS_PER_CHUNK, frame_rate)?;
        for c in ptts::plan::fit_or_error(chunks, MAX_TOKENS_PER_CHUNK, &tok, frame_rate)? {
            let i = entries.len();
            let ids: Vec<String> = c.tokens.iter().map(u32::to_string).collect();
            writeln!(header, "static const int tok{i}[] = {{{}}};", ids.join(", "))?;
            entries.push(format!(
                "{{{}, {}, {}, tok{i}, {}}}",
                c.frame_budget,
                c.frames_after_eos,
                c.tokens.len(),
                c_string(&c.text)
            ));
        }
    }
    if entries.is_empty() {
        bail!("nothing to speak");
    }
    writeln!(
        header,
        "static const prompt_t PROMPTS[] = {{\n    {},\n}};",
        entries.join(",\n    ")
    )?;
    writeln!(header, "#define N_PROMPTS {}", entries.len())?;
    std::fs::write(&args.out, header)?;
    println!("wrote {} ({} chunks)", args.out.display(), entries.len());
    Ok(())
}
