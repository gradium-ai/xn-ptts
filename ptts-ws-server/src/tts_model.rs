//! Register the server's voices and hold the loaded model and request defaults.

use anyhow::{Context as _, Result};
use ptts::preprocess::{Normalize, Rules};
use ptts::synth::{DeviceKind, Quant, Synth};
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
    let (m, source) =
        crate::startup::locate_tts(model, quant, device, max_concurrent_requests).await?;
    let extra = catalog::discover(&m.config, normalize.as_str(), voice_dir, voice_catalog).await?;
    let frame_rate = m.config.mimi.frame_rate;
    let mut builder = m
        .builder(normalize)
        .device(device)
        .temperature(temperature)
        .concurrent_generations(max_concurrent_requests.get());
    for (name, value) in conditions {
        builder = builder.condition(name, value);
    }
    let mut synth = builder.build()?;
    m.register_voices(&mut synth);
    // Additional user voices remain optional and override names from the checkpoint.
    let mut voice_ids = HashMap::new();
    let from_catalog = extra.files.into_iter().map(|(v, path)| (v.name, path, v.voice_id));
    let from_dir = extra.directory.into_iter().map(|(name, path)| (name, path, None));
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
    for (entry, voice) in extra.aliases {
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
        model_name: source.name().to_owned(),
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
    use ptts::checkpoint::{Checkpoint, ResolveOptions};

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
        assert_eq!(state.synth.quant(), checkpoint.quant);
        assert_eq!(state.sample_rate, checkpoint.config.mimi.sample_rate as u32);
        let audio = state.synth.say("Hello from Phonon.").unwrap();
        assert!(audio.len() > state.sample_rate as usize / 4);
        assert!(audio.iter().all(|x| x.is_finite()));
        assert!(audio.iter().any(|x| x.abs() > 0.01));
    }
}
