//! Locating the text-to-speech checkpoint on disk or on the Hub, and loading it into a
//! [`Synth`].
//!
//! Everything about *how* speech is generated lives in `ptts::synth`. What is
//! left here is deciding which files to load, which voices to register, and
//! holding the result for the request handlers.

use anyhow::{Context as _, Result};
use ptts::checkpoint::{Checkpoint, ResolveOptions};
use ptts::hub::HubSource;
use ptts::preprocess::{Normalize, Rules};
use ptts::synth::{DeviceKind, Quant, Synth};
use ptts::voice_catalog::{DEFAULT_VOICE_CATALOG, VoiceCatalog};
use std::collections::HashMap;
use std::sync::Arc;

#[path = "../../ptts-server-common/catalog.rs"]
mod catalog;

/// The loaded model and the request defaults, shared by every connection.
#[derive(Clone)]
pub struct TtsApp(Arc<Inner>);

pub struct Inner {
    pub synth: Synth,
    pub requests: Arc<tokio::sync::Semaphore>,
    /// The checkpoint that loaded: its repo id, or for a local config the name of its folder.
    pub model_name: String,
    pub voices: Vec<String>,
    /// The catalog's `voice_id`s of the voices served, each with its voice's name, so a setup
    /// can name a voice by the id the hosted API knows it by.
    pub voice_ids: HashMap<String, String>,
    pub default_voice: String,
    /// The rewrites of a setup that names its own language.
    pub rewrites: Rules,
    pub max_seq_len: usize,
    pub seed_base: u64,
    pub sample_rate: u32,
    pub frame_size: u32,
}

impl std::ops::Deref for TtsApp {
    type Target = Inner;

    fn deref(&self) -> &Inner {
        &self.0
    }
}

/// Resolve `model`, `hf://owner/name[@revision]` or a local checkpoint folder or `config.json`
/// in one, with the name it is reported by.
async fn locate(model: &str, quant: Quant) -> Result<(Checkpoint, String)> {
    let hub = HubSource::parse(model)?;
    let source = model.to_string();
    // The blocking Hub client runs its own runtime, which cannot be started inside this one.
    let checkpoint = tokio::task::spawn_blocking(move || {
        Checkpoint::locate(&source, ResolveOptions { quant, weights: None })
    })
    .await??;
    if let Some(hub) = hub {
        return Ok((checkpoint, hub.repo));
    }
    let absolute = std::fs::canonicalize(model)?;
    let dir = if absolute.is_dir() {
        absolute.as_path()
    } else {
        absolute.parent().context("config has a parent directory")?
    };
    let name = dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
    Ok((checkpoint, name))
}

/// The catalog entries of a checkpoint's built-in `voices`, each with the voice it is, for
/// serving them under the catalog's names too. Such a checkpoint takes no voice file.
async fn catalog_names(
    source: &str,
    voices: Vec<String>,
) -> Result<Vec<(ptts::voice_catalog::CatalogVoice, String)>> {
    let source = source.to_string();
    tokio::task::spawn_blocking(move || Ok(VoiceCatalog::new(&source)?.built_in_names(&voices)?))
        .await?
}

/// Load the model named by `model`. The source is required.
#[allow(clippy::too_many_arguments)]
pub async fn load(
    model: &str,
    voice_dir: Option<&std::path::PathBuf>,
    voice_catalog: Option<&str>,
    device: DeviceKind,
    quant: Quant,
    temperature: f32,
    seed_base: u64,
    max_seq_len: usize,
    normalize: Normalize,
    rewrites: Rules,
    conditions: &[(String, String)],
    max_concurrent_requests: std::num::NonZeroUsize,
) -> Result<TtsApp> {
    anyhow::ensure!(
        max_concurrent_requests.get() <= tokio::sync::Semaphore::MAX_PERMITS,
        "--max-concurrent-requests must be at most {}",
        tokio::sync::Semaphore::MAX_PERMITS
    );
    quant.check_device(device)?;
    let (m, model_name) = locate(model, quant).await?;
    let mut catalog_entries = Vec::new();
    let extra_voices = if let Some(voice_dir) = voice_dir {
        let found = ptts::loader::voices_in(voice_dir);
        if found.is_empty() {
            tracing::warn!(?voice_dir, "no voice files found in --voice-dir");
        }
        found
    } else {
        Vec::new()
    };
    let mut catalog_aliases = Vec::new();
    if let Some(catalog) = voice_catalog {
        let read = if m.config.closed_voices() {
            let built_in = m.config.voices.iter().map(|v| v.name.clone()).collect();
            catalog_names(catalog, built_in).await.map(|names| catalog_aliases = names)
        } else {
            catalog::voices(catalog, normalize.as_str(), &m.config.languages)
                .await
                .map(|(voices, _)| catalog_entries = voices)
        };
        match read {
            Ok(()) => {}
            // Offline, a server that needs no catalog voice still starts.
            Err(e) if catalog == DEFAULT_VOICE_CATALOG => {
                tracing::warn!(error = %e, "the default voice catalog could not be read")
            }
            Err(e) => return Err(e.context(format!("voice catalog {catalog}"))),
        }
    }
    let frame_rate = m.config.mimi.frame_rate;
    let mut builder = m
        .builder(normalize)
        .device(device)
        .quant(quant)
        .temperature(temperature)
        .concurrent_generations(max_concurrent_requests.get());
    for (name, value) in conditions {
        builder = builder.condition(name, value);
    }
    let mut synth = builder.build()?;
    m.register_voices(&mut synth);
    // Additional user voices remain optional and override names from the checkpoint.
    let mut voice_ids = HashMap::new();
    let from_catalog = catalog_entries.into_iter().map(|(v, path)| (v.name, path, v.voice_id));
    let from_dir = extra_voices.into_iter().map(|(name, path)| (name, path, None));
    for (name, path, voice_id) in from_dir.chain(from_catalog) {
        match synth.add_voice_file(&name, &path) {
            Ok(()) => {
                if let Some(id) = voice_id {
                    voice_ids.insert(id, name);
                }
            }
            Err(e) => {
                tracing::warn!(voice = %name, error = %e, "failed to load additional voice embedding")
            }
        }
    }
    for (entry, voice) in catalog_aliases {
        synth.add_voice_alias(&entry.name, &voice)?;
        if let Some(id) = entry.voice_id {
            voice_ids.insert(id, entry.name);
        }
    }

    let voices = synth.voices();
    let default_voice = synth.default_voice().context("no voice embeddings found in model")?;
    let sample_rate = synth.sample_rate();
    let frame_size = (sample_rate as f64 / frame_rate).round() as u32;
    tracing::info!(
        device = %synth.device_name(),
        weights = %synth.quant().as_str(),
        num_voices = voices.len(),
        %default_voice,
        lang = normalize.as_str(),
        "model loaded"
    );

    Ok(TtsApp(Arc::new(Inner {
        synth,
        requests: Arc::new(tokio::sync::Semaphore::new(max_concurrent_requests.get())),
        model_name,
        voices,
        voice_ids,
        default_voice,
        rewrites,
        max_seq_len,
        seed_base,
        sample_rate,
        frame_size,
    })))
}

#[cfg(test)]
mod checkpoint_tests {
    use super::*;

    #[tokio::test]
    #[ignore = "requires PTTS_TEST_MODEL pointing to a private q8 checkpoint"]
    async fn private_checkpoint_loads_with_the_shared_default_voice() {
        let path = std::path::PathBuf::from(
            std::env::var("PTTS_TEST_MODEL").expect("set PTTS_TEST_MODEL"),
        );
        let checkpoint =
            Checkpoint::resolve(&path, ResolveOptions { quant: Quant::Q80, weights: None })
                .unwrap();
        let suffix =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let extra_dir =
            std::env::temp_dir().join(format!("ptts-extra-voices-{}-{suffix}", std::process::id()));
        std::fs::create_dir(&extra_dir).unwrap();
        std::fs::write(extra_dir.join("invalid.safetensors"), b"unreadable optional voice")
            .unwrap();
        let loaded = load(
            path.to_str().unwrap(),
            Some(&extra_dir),
            None,
            DeviceKind::Cpu,
            Quant::Q80,
            0.3,
            7,
            1024,
            Normalize::OFF,
            Rules::NONE,
            &[],
            std::num::NonZeroUsize::new(1).unwrap(),
        )
        .await;
        std::fs::remove_dir_all(extra_dir).unwrap();
        let state = loaded.unwrap();
        assert!(!state.voices.iter().any(|v| v == "invalid"));
        assert_eq!(state.sample_rate, checkpoint.config.mimi.sample_rate as u32);
        let audio = state.synth.say("Hello from Phonon.").unwrap();
        assert!(audio.len() > state.sample_rate as usize / 4);
        assert!(audio.iter().all(|x| x.is_finite()));
        assert!(audio.iter().any(|x| x.abs() > 0.01));
    }
}
