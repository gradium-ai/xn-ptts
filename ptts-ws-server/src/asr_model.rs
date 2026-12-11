//! Locating the speech-to-text export, a Graphon or Graphlet, on disk or on the Hub, and loading
//! it into a `graphon::transcriber::Transcriber`, as `crate::tts_model` does a `Synth` for
//! text-to-speech. Everything about how speech is transcribed lives in `graphon::transcriber`.

use anyhow::{Context as _, Result};
use graphon::checkpoint::{Checkpoint, Weights};
use graphon::transcriber::Transcriber;
use ptts::synth::DeviceKind;
use std::sync::Arc;

/// What `/speech/asr` serves.
#[derive(Clone)]
pub struct AsrApp(Arc<Inner>);

pub struct Inner {
    pub transcriber: Transcriber,
    pub requests: Arc<tokio::sync::Semaphore>,
    /// The export that loaded: its repo id, or for a local export the name of its folder.
    pub model_name: String,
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
        max_concurrent_requests: std::num::NonZeroUsize,
    ) -> Self {
        let requests = Arc::new(tokio::sync::Semaphore::new(max_concurrent_requests.get()));
        Self(Arc::new(Inner { transcriber, requests, model_name }))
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
    let model_name = match ptts::hub::HubSource::parse(model)? {
        Some(hub) => hub.repo,
        None => {
            let dir = std::fs::canonicalize(model)?;
            dir.file_name().unwrap_or_default().to_string_lossy().into_owned()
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
    Ok(AsrApp::new(transcriber, model_name, max_concurrent_requests))
}
