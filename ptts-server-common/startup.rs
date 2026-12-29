//! Startup shared by the WebSocket and OpenAI servers.

use anyhow::{Context as _, Result};
use graphon::checkpoint::{Checkpoint, Weights};
use graphon::transcriber::{Transcriber, check_device};
use ptts::hub::HubSource;
use ptts::synth::{DeviceKind, Quant};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::prelude::*;

pub fn parse_request_limit(value: &str) -> Result<std::num::NonZeroUsize, String> {
    let limit: std::num::NonZeroUsize = value.parse().map_err(|e| format!("{e}"))?;
    if limit.get() > tokio::sync::Semaphore::MAX_PERMITS {
        return Err(format!("limit must be at most {}", tokio::sync::Semaphore::MAX_PERMITS));
    }
    Ok(limit)
}

pub fn init_tracing() {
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

pub enum ModelSource {
    Hub(HubSource),
    Local(String),
}

impl ModelSource {
    fn resolve(model: &str) -> Result<Self> {
        if let Some(hub) = HubSource::parse(model)? {
            return Ok(Self::Hub(hub));
        }
        let path = std::fs::canonicalize(model)?;
        // Phonon also accepts a path to the config inside the checkpoint folder.
        let dir = if path.is_dir() {
            path.as_path()
        } else {
            path.parent().context("config has a parent directory")?
        };
        Ok(Self::Local(dir.file_name().unwrap_or_default().to_string_lossy().into_owned()))
    }

    pub fn name(&self) -> &str {
        match self {
            Self::Hub(hub) => &hub.repo,
            Self::Local(name) => name,
        }
    }
}

/// Check the requested device and concurrency before any download.
pub async fn locate_tts(
    model: &str,
    quant: Quant,
    device: DeviceKind,
    limit: std::num::NonZeroUsize,
) -> Result<(ptts::checkpoint::Checkpoint, ModelSource)> {
    use ptts::checkpoint::{Checkpoint, ResolveOptions};
    anyhow::ensure!(
        limit.get() <= tokio::sync::Semaphore::MAX_PERMITS,
        "--max-concurrent-requests must be at most {}",
        tokio::sync::Semaphore::MAX_PERMITS
    );
    quant.check_device(device)?;
    let path = model.to_owned();
    let checkpoint = tokio::task::spawn_blocking(move || {
        Checkpoint::locate(&path, ResolveOptions { quant, weights: None })
    })
    .await??;
    Ok((checkpoint, ModelSource::resolve(model)?))
}

/// Select the recognition device. The shared flag used CPU recognition with Metal and Vulkan
/// before those backends were available for Graphon.
pub fn asr_device(device: &str, requested: Option<&str>) -> Result<DeviceKind> {
    if let Some(requested) = requested {
        let requested = requested.parse()?;
        anyhow::ensure!(requested != DeviceKind::Metal, "unsupported --asr-device metal");
        return Ok(requested);
    }
    Ok(match device.parse()? {
        DeviceKind::Metal | DeviceKind::Vulkan => DeviceKind::Cpu,
        device => device,
    })
}

/// Load the export `model` names, `hf://owner/name[@revision]` or a local folder, with its
/// linears in `quant` (`f32` or `q8_0`), on `device`.
pub async fn load_asr(
    model: &str,
    quant: &str,
    device: DeviceKind,
) -> Result<(Transcriber, ModelSource)> {
    let weights = match quant {
        "f32" => Weights::Float,
        "q8_0" | "q8" => Weights::Q8,
        _ => anyhow::bail!("unsupported --asr-quant {quant}; use f32 or q8_0"),
    };
    check_device(weights, device)?;
    let path = model.to_string();
    // The blocking Hub client runs its own runtime, which cannot be started inside this one.
    let checkpoint =
        tokio::task::spawn_blocking(move || Checkpoint::locate(&path, weights)).await??;
    let source = ModelSource::resolve(model)?;
    let transcriber = Transcriber::load(&checkpoint, weights, device)
        .with_context(|| format!("loading {model}"))?;
    let info = transcriber.info();
    // Keep existing RUST_LOG filters for each server's asr_model module working.
    tracing::info!(
        target: concat!(env!("CARGO_CRATE_NAME"), "::asr_model"),
        model = source.name(),
        arch = ?checkpoint.arch,
        device = transcriber.device_name(),
        weights = quant,
        delay_steps = info.delay_steps,
        vad_windows = ?info.vad_windows,
        "speech-to-text model loaded"
    );
    Ok((transcriber, source))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vulkan_recognition_is_opt_in() -> Result<()> {
        assert_eq!(asr_device("metal", None)?, DeviceKind::Cpu);
        assert_eq!(asr_device("vulkan", None)?, DeviceKind::Cpu);
        assert_eq!(asr_device("cuda", None)?, DeviceKind::Cuda);
        assert_eq!(asr_device("auto", None)?, DeviceKind::Auto);
        assert_eq!(asr_device("cpu", Some("vulkan"))?, DeviceKind::Vulkan);
        assert!(asr_device("cpu", Some("metal")).is_err());
        Ok(())
    }

    #[test]
    fn model_name_excludes_the_revision_or_parent_path() -> Result<()> {
        let hub = ModelSource::resolve("hf://owner/export@revision")?;
        assert_eq!(hub.name(), "owner/export");
        let local = ModelSource::resolve(concat!(env!("CARGO_MANIFEST_DIR"), "/src/."))?;
        assert_eq!(local.name(), "src");
        let file = ModelSource::resolve(concat!(env!("CARGO_MANIFEST_DIR"), "/src/main.rs"))?;
        assert_eq!(file.name(), local.name());
        Ok(())
    }

    #[tokio::test]
    async fn unsupported_quant_is_rejected_before_lookup() {
        let err = load_asr("hf://invalid", "q4", DeviceKind::Cpu).await.err().unwrap();
        assert_eq!(err.to_string(), "unsupported --asr-quant q4; use f32 or q8_0");
    }

    #[tokio::test]
    async fn a_gpu_refuses_q8_before_lookup() {
        for device in [DeviceKind::Cuda, DeviceKind::Vulkan] {
            let err = load_asr("hf://invalid", "q8_0", device).await.err().unwrap().to_string();
            assert!(err.contains("takes f32") || err.contains("feature"), "{err}");
        }
    }
}
