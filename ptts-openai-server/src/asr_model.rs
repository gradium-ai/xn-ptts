//! Locating the speech-to-text export, a Graphon or Graphlet, on disk or on the Hub, and loading
//! it into a `graphon::transcriber::Transcriber`, as `crate::tts_model` does a `Synth` for
//! text-to-speech. Everything about how speech is transcribed lives in `graphon::transcriber`.

use anyhow::{Context as _, Result};
use graphon::checkpoint::{Checkpoint, Weights};
use graphon::transcriber::Transcriber;
use ptts::synth::DeviceKind;
use std::sync::Arc;

/// The loaded model, shared by every request.
#[derive(Clone)]
pub struct AsrApp(Arc<Inner>);

pub struct Inner {
    pub transcriber: Transcriber,
    pub requests: Arc<tokio::sync::Semaphore>,
    /// The export that loaded: its repo id, or for a local export the name of its folder.
    pub model_name: String,
    /// Where the export is from: its Hub page, or this repository for a local folder.
    pub model_url: String,
}

impl std::ops::Deref for AsrApp {
    type Target = Inner;

    fn deref(&self) -> &Inner {
        &self.0
    }
}

impl AsrApp {
    pub fn new(
        transcriber: Transcriber,
        model_name: String,
        model_url: String,
        limit: usize,
    ) -> Self {
        let requests = Arc::new(tokio::sync::Semaphore::new(limit));
        Self(Arc::new(Inner { transcriber, requests, model_name, model_url }))
    }

    /// The languages the export was made for: its `lang` condition, which can list several.
    pub fn languages(&self) -> Vec<String> {
        let lang = self.transcriber.info().conditions.get("lang");
        lang.map(|l| l.split(',').map(|l| l.trim().to_string()).collect()).unwrap_or_default()
    }
}

/// Load the export `model` names, `hf://owner/name[@revision]` or a local folder, with its
/// linears in `quant` (`f32` or `q8_0`), on `device`.
pub async fn load(
    model: &str,
    quant: &str,
    device: DeviceKind,
    max_concurrent_requests: std::num::NonZeroUsize,
) -> Result<AsrApp> {
    let weights = match quant {
        "f32" => Weights::Float,
        "q8_0" | "q8" => Weights::Q8,
        _ => anyhow::bail!("unsupported --asr-quant {quant}; use f32 or q8_0"),
    };
    let source = model.to_string();
    // The blocking Hub client runs its own runtime, which cannot be started inside this one.
    let checkpoint =
        tokio::task::spawn_blocking(move || Checkpoint::locate(&source, weights)).await??;
    let (model_name, model_url) = match ptts::hub::HubSource::parse(model)? {
        Some(hub) => (hub.repo.clone(), hub.url()),
        None => {
            let dir = std::fs::canonicalize(model)?;
            let name = dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
            (name, env!("CARGO_PKG_REPOSITORY").to_string())
        }
    };
    let transcriber = Transcriber::load(&checkpoint, weights, device)
        .with_context(|| format!("loading {model}"))?;
    let info = transcriber.info();
    tracing::info!(
        model = model_name,
        arch = ?checkpoint.arch,
        device = transcriber.device_name(),
        weights = quant,
        delay_steps = info.delay_steps,
        vad_windows = ?info.vad_windows,
        "speech-to-text model loaded"
    );
    let limit = max_concurrent_requests.get();
    Ok(AsrApp::new(transcriber, model_name, model_url, limit))
}
