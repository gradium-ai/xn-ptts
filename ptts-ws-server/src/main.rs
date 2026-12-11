mod asr;
mod asr_model;
mod decoder;
mod encoder;
mod protocol;
mod session;
mod tts;
mod tts_model;

use anyhow::{Context, Result};
use axum::Router;
use axum::routing::any;
use clap::Parser;
use ptts::preprocess::{Normalize, Rules};
use ptts::synth::{DeviceKind, Quant};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::prelude::*;

#[derive(Parser, Debug)]
#[command(name = "ptts-ws-server")]
#[command(about = "WebSocket server for Phonon text-to-speech and Graphon speech-to-text")]
struct Args {
    #[arg(long, default_value = "0.0.0.0:8080")]
    addr: String,

    /// Maximum open WebSocket sessions on each route, `/speech/tts` and `/speech/asr` counted
    /// apart so that a voice agent can hold one of each. Excess connections receive HTTP 429.
    #[arg(long, default_value = "1", value_parser = parse_request_limit)]
    max_concurrent_requests: std::num::NonZeroUsize,

    /// Device the models run on: auto, cpu, cuda, vulkan or metal. `auto` picks the GPU backend
    /// this build was compiled with, if any, and the CPU otherwise or when that GPU fails to
    /// start. Speech-to-text runs on CUDA for Graphon with f32 weights, and on the CPU
    /// otherwise: `auto` picks between them, and Metal or Vulkan take the CPU.
    #[arg(long, default_value = "auto")]
    device: String,

    /// Text-to-speech model to serve at `/speech/tts`: a local checkpoint folder or a
    /// `config.json` in one, or a Hugging Face repo as `hf://owner/name` or
    /// `hf://owner/name@revision`. Use a commit as the revision to reproduce a release. Defaults to
    /// the default model, downloaded from the Hub and cached on first use; empty for none.
    #[arg(
        long = "tts-model",
        visible_alias = "model",
        alias = "config",
        default_value = ptts::checkpoint::DEFAULT_MODEL,
        help_heading = "Text to speech"
    )]
    tts_model: String,

    /// Optional directory of additional voice safetensors to load. Each
    /// `*.safetensors` file is loaded as a voice keyed by its file stem; load
    /// errors are logged and skipped rather than fatal.
    #[arg(long, help_heading = "Text to speech")]
    voice_dir: Option<std::path::PathBuf>,

    /// Voice catalog whose voices in --lang are served besides the checkpoint's: a Hugging Face
    /// repo as hf://owner/name[@revision], or a local JSONL file or folder holding voices.jsonl,
    /// one `{"name", "filename"}` object per line with `filename` relative to the catalog.
    /// Defaults to the default voice catalog; empty for none. Voices that fail to load are logged
    /// and skipped.
    #[arg(long, default_value = ptts::voice_catalog::DEFAULT_VOICE_CATALOG, help_heading = "Text to speech")]
    voice_catalog: String,

    #[arg(long, default_value_t = 0.3, help_heading = "Text to speech")]
    temperature: f32,

    #[arg(long, default_value_t = 4242424242424242, help_heading = "Text to speech")]
    seed: u64,

    #[arg(long, default_value_t = 4096, help_heading = "Text to speech")]
    max_seq_len: usize,

    /// Quantization for the flow_lm transformer linear weights.
    /// One of: q8|q8_0, q8_1, q8k, q6k, q5|q5_0, q5_1, q5k, q4|q4_0, q4_1, q4k.
    /// CPU only.
    #[arg(long = "tts-quant", visible_alias = "quant", help_heading = "Text to speech")]
    tts_quant: Option<String>,

    /// Language incoming text is normalized as before tokenizing: `en`, `fr`, `de`, `es`, `pt`,
    /// `ar`, `hi`, `ko`, `pl`, `sv`, `fi`, `no`, `it`, `nl` or `ja`. Required to serve
    /// text-to-speech: the spoken forms differ per language, so there is nothing safe to guess.
    /// `none` serves the text as written, which the model reads less well. It is the default for
    /// sessions that send no `lang` in `setup`.
    #[arg(long, help_heading = "Text to speech")]
    lang: Option<String>,

    /// Which word rewrites run on the normalized text: `default` (numbers, currency,
    /// dashed-digits, codes, emails, urls, abbreviations, elongations, local-dates), `all` (those and phones,
    /// times, dates), `none`, or a comma-separated list of rule names. Has no effect with
    /// `--lang none`.
    #[arg(long, default_value = "default", help_heading = "Text to speech")]
    rewrites: String,

    /// Set one of the checkpoint's conditioners, e.g. `duration_delta=0.5`; repeatable. Those
    /// not set take their defaults.
    #[arg(long = "condition", value_name = "NAME=VALUE", help_heading = "Text to speech")]
    conditions: Vec<String>,

    /// Speech-to-text model to serve at `/speech/asr`, a Graphon or Graphlet export: a local
    /// folder with its config.json, weights and tokenizer.json, or a Hugging Face repo as
    /// `hf://owner/name` or `hf://owner/name@revision`. Empty for none, the default.
    #[arg(long, default_value = "", help_heading = "Speech to text")]
    asr_model: String,

    /// Weights of the speech-to-text model's linears: f32, or q8_0, read from the export's
    /// q8_0 GGUF files when it has them and quantized at load otherwise.
    #[arg(long, default_value = "f32", help_heading = "Speech to text")]
    asr_quant: String,
}

fn parse_request_limit(value: &str) -> Result<std::num::NonZeroUsize, String> {
    let limit: std::num::NonZeroUsize = value.parse().map_err(|e| format!("{e}"))?;
    if limit.get() > tokio::sync::Semaphore::MAX_PERMITS {
        return Err(format!("limit must be at most {}", tokio::sync::Semaphore::MAX_PERMITS));
    }
    Ok(limit)
}

fn init_tracing() {
    // `info` for everything but the Hub download stack: `hf_hub` transfers through the Xet
    // backend, which reports every retry policy and range probe at `info`. Keep in sync with
    // `LOG_DIRECTIVES` in `ptts/src/bin/ptts/model_helpers.rs`.
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| {
        EnvFilter::new(
            "info,xet=warn,xet_client=warn,xet_data=warn,xet_runtime=warn,xet_core_structures=warn",
        )
    });
    tracing_subscriber::registry()
        .with(tracing_subscriber::fmt::Layer::new().with_target(false))
        .with(filter)
        .init();
}

#[tokio::main]
async fn main() -> Result<()> {
    init_tracing();
    let args = Args::parse();

    // The weight loading after the download is CPU-bound and blocks the runtime thread, which is
    // fine here: nothing is served until it is done.
    let (tts, asr) = (load_tts(&args).await?, load_asr(&args).await?);
    let mut routes = vec![];
    routes.extend(tts.as_ref().map(|_| "/speech/tts"));
    routes.extend(asr.as_ref().map(|_| "/speech/asr"));
    anyhow::ensure!(!routes.is_empty(), "nothing to serve: give --tts-model or --asr-model");

    // Both routes are always there; one without a model answers with an error in its protocol.
    let app = Router::new()
        .route("/speech/tts", any(tts::ws_handler))
        .with_state(tts)
        .merge(Router::new().route("/speech/asr", any(asr::ws_handler)).with_state(asr))
        .layer(tower_http::trace::TraceLayer::new_for_http());

    let listener = tokio::net::TcpListener::bind(&args.addr).await?;
    tracing::info!(addr = %args.addr, routes = routes.join(", "), "listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("shutdown requested");
        })
        .await?;
    Ok(())
}

/// The text-to-speech model, unless `--tts-model` is empty.
async fn load_tts(args: &Args) -> Result<Option<tts_model::TtsApp>> {
    if args.tts_model.is_empty() {
        return Ok(None);
    }
    let lang = args.lang.as_deref().context(
        "--lang is required to serve text-to-speech: the language text is normalized as \
         (`none` serves it as written); --tts-model '' serves none",
    )?;
    let device = args.device.parse::<DeviceKind>()?;
    let quant = match args.tts_quant.as_deref() {
        None => Quant::F32,
        Some(name) => name.parse::<Quant>()?,
    };
    // Device and weight-format checks run before downloading: `SynthBuilder`
    // would catch them, but only after the checkpoint is on disk.
    quant.check_device(device)?;
    let rules = args.rewrites.parse::<Rules>()?;
    let normalize = lang.parse::<Normalize>()?.with_rules(rules);
    let mut conditions = Vec::new();
    for condition in &args.conditions {
        let (name, value) = condition.split_once('=').context("--condition takes NAME=VALUE")?;
        conditions.push((name.to_string(), value.to_string()));
    }
    let app = tts_model::load(
        &args.tts_model,
        args.voice_dir.as_ref(),
        Some(args.voice_catalog.as_str()).filter(|c| !c.is_empty()),
        device,
        quant,
        args.temperature,
        args.seed,
        args.max_seq_len,
        normalize,
        rules,
        &conditions,
        args.max_concurrent_requests,
    )
    .await?;
    Ok(Some(app))
}

/// The speech-to-text model, if `--asr-model` names one.
async fn load_asr(args: &Args) -> Result<Option<asr_model::AsrApp>> {
    if args.asr_model.is_empty() {
        return Ok(None);
    }
    let device = args.device.parse::<DeviceKind>()?;
    let limit = args.max_concurrent_requests;
    let app = asr_model::load(&args.asr_model, &args.asr_quant, device, limit)
        .await
        .with_context(|| format!("--asr-model {}", args.asr_model))?;
    Ok(Some(app))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_limit_is_positive_and_defaults_to_one() {
        assert!(parse_request_limit(&usize::MAX.to_string()).is_err());
        let args = Args::try_parse_from(["server", "--model", "model", "--lang", "none"]).unwrap();
        assert_eq!(args.max_concurrent_requests.get(), 1);
        let args = Args::try_parse_from([
            "server",
            "--model",
            "model",
            "--lang",
            "none",
            "--max-concurrent-requests",
            "3",
        ])
        .unwrap();
        assert_eq!(args.max_concurrent_requests.get(), 3);
        assert!(
            Args::try_parse_from([
                "server",
                "--model",
                "model",
                "--lang",
                "none",
                "--max-concurrent-requests",
                "0",
            ])
            .is_err()
        );
    }

    #[test]
    fn either_model_is_served_alone_and_the_older_flags_still_work() {
        let args = ["server", "--tts-model", "", "--asr-model", "hf://o/n", "--asr-quant", "q8_0"];
        let args = Args::try_parse_from(args).unwrap();
        assert!(args.tts_model.is_empty() && args.lang.is_none());
        assert_eq!((args.asr_model.as_str(), args.asr_quant.as_str()), ("hf://o/n", "q8_0"));
        let args = ["server", "--config", "m", "--quant", "q8", "--lang", "en"];
        let args = Args::try_parse_from(args).unwrap();
        assert_eq!((args.tts_model.as_str(), args.tts_quant.as_deref()), ("m", Some("q8")));
        assert!(args.asr_model.is_empty());
    }
}
