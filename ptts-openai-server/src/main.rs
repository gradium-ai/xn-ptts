mod api;
mod asr_model;
mod compat;
mod encoder;
mod mp3;
mod speech;
mod transcription;
mod tts_model;
mod wyoming;

use anyhow::{Context, Result};
use axum::Router;
use axum::routing::{get, post};
use clap::Parser;
use ptts::preprocess::{Normalize, Rules};
use ptts::synth::{DeviceKind, Quant};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::prelude::*;

#[derive(Parser, Debug)]
#[command(name = "ptts-openai-server")]
#[command(
    about = "OpenAI-compatible speech server for Phonon text-to-speech and Graphon speech-to-text"
)]
struct Args {
    #[arg(long, default_value = "0.0.0.0:8880", env = "PTTS_ADDR")]
    addr: String,

    /// Also serve the Wyoming protocol, which Home Assistant uses for local voice services, on
    /// this address, such as `0.0.0.0:10200`. Off when not set.
    #[arg(long, env = "PTTS_WYOMING_ADDR")]
    wyoming_addr: Option<String>,

    /// Maximum simultaneous requests in each direction, speech generations and transcriptions
    /// counted apart. Excess HTTP requests receive 429; Wyoming ones wait.
    #[arg(long, default_value = "1", env = "PTTS_MAX_CONCURRENT_REQUESTS", value_parser = parse_request_limit)]
    max_concurrent_requests: std::num::NonZeroUsize,

    /// Device the models run on: auto, cpu, cuda, vulkan or metal. `auto` picks the GPU backend
    /// this build was compiled with, if any, and the CPU otherwise or when that GPU fails to
    /// start. Speech-to-text runs on CUDA for Graphon with f32 weights, and on the CPU
    /// otherwise: `auto` picks between them, and Metal or Vulkan take the CPU.
    #[arg(long, default_value = "auto", env = "PTTS_DEVICE")]
    device: String,

    /// Text-to-speech model to serve: a local checkpoint folder or a `config.json` in one, or a
    /// Hugging Face repo as `hf://owner/name` or `hf://owner/name@revision`. Use a commit as the
    /// revision to reproduce a release. Defaults to the default model, downloaded from the Hub
    /// and cached on first use; `none` serves no text-to-speech.
    #[arg(long, visible_alias = "tts-model", env = "PTTS_MODEL", help_heading = "Text to speech")]
    model: Option<String>,

    /// Deprecated: a local model or a bare Hugging Face repo ID. Use --model.
    #[arg(long, env = "PTTS_CONFIG", hide = true)]
    config: Option<String>,

    /// Deprecated: the revision of --config. Use --model hf://owner/name@revision.
    #[arg(long, env = "PTTS_REVISION", hide = true)]
    revision: Option<String>,

    /// Optional directory of additional voice safetensors to load. Each
    /// `*.safetensors` file is loaded as a voice keyed by its file stem; load
    /// errors are logged and skipped rather than fatal.
    #[arg(long, env = "PTTS_VOICE_DIR", help_heading = "Text to speech")]
    voice_dir: Option<std::path::PathBuf>,

    /// Voice catalog whose voices in --lang and in the checkpoint's languages are served besides
    /// the checkpoint's: a Hugging Face repo as hf://owner/name[@revision], or a local JSONL file or folder holding voices.jsonl,
    /// one `{"name", "filename"}` object per line with `filename` relative to the catalog.
    /// Defaults to the default voice catalog; empty for none. Voices that fail to load are logged
    /// and skipped.
    #[arg(long, env = "PTTS_VOICE_CATALOG", default_value = ptts::voice_catalog::DEFAULT_VOICE_CATALOG, help_heading = "Text to speech")]
    voice_catalog: String,

    /// The voice of requests that name none or ask for `default`, over the HTTP API and
    /// Wyoming: a voice of this server, in any case, from the checkpoint, --voice-dir or the
    /// catalog. Not set, the checkpoint's own default voice, which speaks English in the
    /// published checkpoints, so set it when --lang is another language.
    #[arg(long, env = "PTTS_VOICE", help_heading = "Text to speech")]
    voice: Option<String>,

    #[arg(long, default_value_t = 0.3, env = "PTTS_TEMPERATURE", help_heading = "Text to speech")]
    temperature: f32,

    #[arg(
        long,
        default_value_t = 4242424242424242,
        env = "PTTS_SEED",
        help_heading = "Text to speech"
    )]
    seed: u64,

    /// Quantization for the flow_lm transformer linear weights.
    /// One of: q8|q8_0, q8_1, q8k, q6k, q5|q5_0, q5_1, q5k, q4|q4_0, q4_1, q4k.
    /// CPU only.
    #[arg(long, env = "PTTS_QUANT", help_heading = "Text to speech")]
    quant: Option<String>,

    /// Language incoming text is normalized as before tokenizing: `en`, `fr`, `de`, `es`, `pt`,
    /// `ar`, `hi`, `ko`, `pl`, `sv`, `fi`, `no`, `it`, `nl` or `ja`. Required to serve
    /// text-to-speech: the spoken forms differ per language, so there is nothing safe to guess.
    /// `none` serves the text as written, which the model reads less well.
    #[arg(long, env = "PTTS_LANG", help_heading = "Text to speech")]
    lang: Option<String>,

    /// Which word rewrites run on the normalized text: `default` (numbers, currency,
    /// dashed-digits, codes, emails, urls, abbreviations, elongations, local-dates), `all` (those and phones,
    /// times, dates), `none`, or a comma-separated list of rule names. Has no effect with
    /// `--lang none`.
    #[arg(long, default_value = "default", env = "PTTS_REWRITES", help_heading = "Text to speech")]
    rewrites: String,

    /// Set one of the checkpoint's conditioners, e.g. `duration_delta=0.5`; repeatable. Those
    /// not set take their defaults. In the environment, a comma-separated list.
    #[arg(
        long = "condition",
        value_name = "NAME=VALUE",
        env = "PTTS_CONDITION",
        value_delimiter = ',',
        help_heading = "Text to speech"
    )]
    conditions: Vec<String>,

    /// Accept another name for a voice, as `ALIAS=VOICE`, for clients that only offer a fixed
    /// list of names; repeatable. VOICE is a voice of this server or `default`. Off when not
    /// set: an unknown voice is an error. In the environment, a comma-separated list.
    #[arg(
        long = "voice-alias",
        value_name = "ALIAS=VOICE",
        env = "PTTS_VOICE_ALIAS",
        value_delimiter = ',',
        help_heading = "Text to speech"
    )]
    voice_aliases: Vec<String>,

    /// Accept each of OpenAI's own voice names, such as `alloy`, as this voice, or `default` for
    /// the default voice. For clients that only offer those names. A `--voice-alias` for one of
    /// them wins. Off when not set.
    #[arg(long, value_name = "VOICE", env = "PTTS_OPENAI_VOICES", help_heading = "Text to speech")]
    openai_voices: Option<String>,

    /// Accept a `speed` other than 1, up to OpenAI's range of 0.25 to 4, and ignore it: the
    /// model has no rate control, so speech is always at the normal rate. For clients that
    /// always send a speed. Without it, such a request is an error.
    #[arg(long, env = "PTTS_IGNORE_SPEED", help_heading = "Text to speech")]
    ignore_speed: bool,

    /// Raise (or lower) the output level by this many dB, for example `3`. A limiter keeps
    /// raised peaks below -1 dBFS, so nothing clips. Applies to the HTTP API and Wyoming.
    #[arg(
        long,
        default_value_t = 0.0,
        env = "PTTS_GAIN_DB",
        allow_negative_numbers = true,
        help_heading = "Text to speech"
    )]
    gain_db: f32,

    /// Speech-to-text model to serve, a Graphon or Graphlet export: a local folder with its
    /// config.json, weights and tokenizer.json, or a Hugging Face repo as `hf://owner/name` or
    /// `hf://owner/name@revision`. None by default.
    #[arg(long, env = "PTTS_ASR_MODEL", help_heading = "Speech to text")]
    asr_model: Option<String>,

    /// Weights of the speech-to-text model's linears: f32, or q8_0, read from the export's
    /// q8_0 GGUF files when it has them and quantized at load otherwise.
    #[arg(long, default_value = "f32", env = "PTTS_ASR_QUANT", help_heading = "Speech to text")]
    asr_quant: String,
}

impl Args {
    /// The text-to-speech model, or `None` for `none`. The deprecated flags are checked here
    /// rather than by clap, whose errors would name the hidden flags, not the variable left over
    /// from an older setup.
    fn model_source(&self) -> Result<Option<String>> {
        // Compose files pass `PTTS_MODEL=` for "not set".
        let model = self.model.as_ref().filter(|m| !m.is_empty());
        if model.is_some_and(|m| m.eq_ignore_ascii_case("none")) {
            anyhow::ensure!(
                self.config.is_none(),
                "PTTS_MODEL=none serves no text-to-speech: unset PTTS_CONFIG (or --config)"
            );
            return Ok(None);
        }
        let source = match (model, &self.config) {
            (Some(_), Some(_)) => {
                anyhow::bail!("PTTS_MODEL replaces PTTS_CONFIG: unset PTTS_CONFIG (or --config)")
            }
            (Some(_), None) if self.revision.is_some() => anyhow::bail!(
                "PTTS_MODEL takes the revision itself, as hf://owner/name@revision: unset \
                 PTTS_REVISION (or --revision)"
            ),
            (Some(model), None) => Ok(model.clone()),
            (None, Some(config)) => {
                tracing::warn!("--config and --revision are deprecated: use --model (PTTS_MODEL)");
                Ok(ptts::checkpoint::legacy_source(config, self.revision.as_deref())?)
            }
            (None, None) => Ok(ptts::checkpoint::DEFAULT_MODEL.to_string()),
        };
        source.map(Some)
    }

    /// The speech-to-text model, if one is named. Compose files pass `PTTS_ASR_MODEL=` for none.
    fn asr_source(&self) -> Option<&str> {
        self.asr_model.as_deref().map(str::trim).filter(|m| !m.is_empty())
    }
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
    routes.extend(tts.as_ref().map(|_| "/v1/audio/speech"));
    routes.extend(asr.as_ref().map(|_| "/v1/audio/transcriptions"));
    anyhow::ensure!(!routes.is_empty(), "nothing to serve: --model is none and no --asr-model");

    if let Some(addr) = &args.wyoming_addr {
        let server = std::sync::Arc::new(wyoming::Server::new(tts.as_ref(), asr.as_ref())?);
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .with_context(|| format!("cannot listen for Wyoming on {addr}"))?;
        tracing::info!(%addr, "listening for Wyoming");
        tokio::spawn(wyoming::serve(listener, server));
    }

    // Every route is there; one of a direction without a model answers 501.
    let upload_limit = axum::extract::DefaultBodyLimit::max(transcription::MAX_UPLOAD_BYTES);
    let app = Router::new()
        .route("/v1/audio/speech", post(speech::speech))
        .route("/v1/audio/voices", get(speech::voices))
        .with_state(tts.clone())
        .merge(
            Router::new()
                .route("/v1/audio/transcriptions", post(transcription::transcriptions))
                .layer(upload_limit)
                .with_state(asr.clone()),
        )
        .merge(
            Router::new()
                .route("/v1/models", get(api::models))
                .route("/health", get(api::health))
                .with_state((tts, asr)),
        )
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

/// The text-to-speech model, unless `--model` is `none`.
async fn load_tts(args: &Args) -> Result<Option<tts_model::TtsApp>> {
    let Some(source) = args.model_source()? else { return Ok(None) };
    let lang = args.lang.as_deref().context(
        "--lang (PTTS_LANG) is required to serve text-to-speech: the language text is \
         normalized as (`none` serves it as written); --model none serves none",
    )?;
    let device = args.device.parse::<DeviceKind>()?;
    let quant = match args.quant.as_deref() {
        None => Quant::F32,
        Some(name) => name.parse::<Quant>()?,
    };
    // Device and weight-format checks run before downloading: `SynthBuilder`
    // would catch them, but only after the checkpoint is on disk.
    quant.check_device(device)?;
    let rewrites = args.rewrites.parse::<Rules>()?;
    let normalize = lang.parse::<Normalize>()?.with_rules(rewrites);
    let mut conditions = Vec::new();
    // Empty entries are skipped: compose files often pass `PTTS_CONDITION=` for none, which
    // clap reads as one empty value, and a trailing comma leaves one too.
    for condition in args.conditions.iter().filter(|c| !c.is_empty()) {
        let (name, value) = condition.split_once('=').context("--condition takes NAME=VALUE")?;
        conditions.push((name.to_string(), value.to_string()));
    }
    let app = tts_model::load(
        &source,
        args.voice_dir.as_ref(),
        Some(args.voice_catalog.as_str()).filter(|c| !c.is_empty()),
        // Compose files pass `PTTS_VOICE=` for none.
        args.voice.as_deref().map(str::trim).filter(|v| !v.is_empty()),
        device,
        quant,
        args.temperature,
        args.seed,
        normalize,
        rewrites,
        &conditions,
        args.gain_db,
        args.max_concurrent_requests,
        &compat::Compat {
            voice_aliases: args.voice_aliases.clone(),
            // Compose files pass `PTTS_OPENAI_VOICES=` for none.
            openai_voices: args
                .openai_voices
                .as_deref()
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(str::to_string),
            ignore_speed: args.ignore_speed,
        },
    )
    .await?;
    Ok(Some(app))
}

/// The speech-to-text model, if `--asr-model` names one.
async fn load_asr(args: &Args) -> Result<Option<asr_model::AsrApp>> {
    let Some(source) = args.asr_source() else { return Ok(None) };
    let device = args.device.parse::<DeviceKind>()?;
    let limit = args.max_concurrent_requests;
    let app = asr_model::load(source, &args.asr_quant, device, limit)
        .await
        .with_context(|| format!("--asr-model {source}"))?;
    Ok(Some(app))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_a_model_the_default_loads() {
        for argv in
            [&["server", "--lang", "none"][..], &["server", "--model", "", "--lang", "none"]]
        {
            let args = Args::try_parse_from(argv).unwrap();
            let model = args.model_source().unwrap();
            assert_eq!(model.as_deref(), Some(ptts::checkpoint::DEFAULT_MODEL));
        }
    }

    #[test]
    fn the_deprecated_config_flag_still_names_a_model() {
        let args = Args::try_parse_from([
            "server",
            "--config",
            "owner/model",
            "--revision",
            "abc",
            "--lang",
            "none",
        ])
        .unwrap();
        assert_eq!(args.model_source().unwrap().as_deref(), Some("hf://owner/model@abc"));
        let both = ["server", "--model", "a", "--config", "b", "--lang", "none"];
        let err = Args::try_parse_from(both).unwrap().model_source().unwrap_err();
        assert!(err.to_string().contains("unset PTTS_CONFIG"), "{err}");
        let stale = ["server", "--model", "a", "--revision", "main", "--lang", "none"];
        let err = Args::try_parse_from(stale).unwrap().model_source().unwrap_err();
        assert!(err.to_string().contains("hf://owner/name@revision"), "{err}");
    }

    #[test]
    fn either_direction_is_served_alone() {
        let argv = ["server", "--model", "none", "--asr-model", "hf://o/n", "--asr-quant", "q8_0"];
        let args = Args::try_parse_from(argv).unwrap();
        assert_eq!(args.model_source().unwrap(), None);
        assert!(args.lang.is_none());
        assert_eq!((args.asr_source(), args.asr_quant.as_str()), (Some("hf://o/n"), "q8_0"));
        let args = Args::try_parse_from(["server", "--tts-model", "m", "--lang", "en"]).unwrap();
        assert_eq!(args.model_source().unwrap().as_deref(), Some("m"));
        let blank = ["server", "--lang", "en", "--asr-model", " "];
        assert_eq!(Args::try_parse_from(blank).unwrap().asr_source(), None);
    }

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
}
