//! Register the server's voices and hold the loaded model and request defaults.

use crate::compat::{Aliases, Compat};
use anyhow::{Context as _, Result};
use ptts::comp::{GainConfig, LimiterConfig, ModuleConfig};
use ptts::preprocess::{Normalize, Rules};
use ptts::synth::{DeviceKind, Quant, Synth};
use std::collections::HashMap;
use std::sync::Arc;

#[path = "../../ptts-server-common/catalog.rs"]
mod catalog;

/// The loaded model and the request defaults, shared by every request.
#[derive(Clone)]
pub struct TtsApp(Arc<Inner>);

pub struct Inner {
    pub synth: Synth,
    pub requests: Arc<tokio::sync::Semaphore>,
    /// The checkpoint that loaded: its repo id, or for a local config the name of its folder.
    pub model_name: String,
    /// Where the checkpoint is from: its Hub page, or this repository for a local folder.
    pub model_url: String,
    /// How text is normalized. Wyoming lists the voices in its language.
    pub normalize: Normalize,
    /// The rewrites of a request that names its own language.
    pub rewrites: Rules,
    pub voices: Vec<String>,
    /// The language the voice catalog gives each of its voices served, by voice name.
    pub voice_languages: HashMap<String, String>,
    /// The voice of requests that name none, or name `default`: `--voice`, else the
    /// checkpoint's.
    pub default_voice: String,
    /// Other names requests may give for those voices.
    pub aliases: Aliases,
    /// Accept a `speed` other than 1 and speak at the normal rate.
    pub ignore_speed: bool,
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

/// The audio modules that apply `--gain-db`: none at 0 dB, a gain alone when it lowers the
/// level, and a gain followed by a limiter at -1 dBFS when it raises it, so that peaks the gain
/// pushes over the ceiling are turned down rather than clipped.
fn output_level(gain_db: f32) -> Result<Vec<ModuleConfig>> {
    anyhow::ensure!(gain_db.is_finite(), "--gain-db must be a number, got {gain_db}");
    let mut modules = Vec::new();
    if gain_db != 0.0 {
        modules.push(ModuleConfig::Gain(GainConfig { gain_db }));
    }
    if gain_db > 0.0 {
        modules.push(ModuleConfig::Limiter(LimiterConfig {
            lookahead_ms: 5.0,
            headroom_db: 1.0,
            release_ms: 50.0,
        }));
    }
    Ok(modules)
}

/// Load the model named by `model`. The source is required.
#[allow(clippy::too_many_arguments)]
pub async fn load(
    model: &str,
    voice_dir: Option<&std::path::PathBuf>,
    voice_catalog: Option<&str>,
    default_voice: Option<&str>,
    device: DeviceKind,
    quant: Quant,
    temperature: f32,
    seed_base: u64,
    normalize: Normalize,
    rewrites: Rules,
    conditions: &[(String, String)],
    gain_db: f32,
    max_concurrent_requests: std::num::NonZeroUsize,
    compat: &Compat,
) -> Result<TtsApp> {
    let post_process = output_level(gain_db)?;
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
    let mut synth = builder.post_process(post_process).build()?;
    m.register_voices(&mut synth);
    // Additional user voices remain optional and override names from the checkpoint.
    let mut voices_missing = extra.missing;
    let mut voice_languages = HashMap::new();
    let files = extra.files.into_iter().map(|(voice, path)| {
        if let Some(language) = voice.language {
            voice_languages.insert(voice.name.clone(), language);
        }
        (voice.name, path)
    });
    for (name, path) in extra.directory.into_iter().chain(files) {
        if let Err(e) = synth.add_voice_file(&name, &path) {
            tracing::warn!(voice = %name, error = %e, "failed to load additional voice embedding");
            voices_missing = true;
        }
    }
    for (entry, voice) in extra.aliases {
        synth.add_voice_alias(&entry.name, &voice)?;
    }

    let voices = synth.voices();
    let default_voice =
        pick_default_voice(default_voice, &voices, voices_missing, || synth.default_voice())?;
    let aliases = Aliases::new(compat, &voices)?;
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
        model_url: source.url(),
        normalize,
        rewrites,
        voice_languages: voice_languages.into_iter().filter(|(v, _)| voices.contains(v)).collect(),
        voices,
        default_voice,
        aliases,
        ignore_speed: compat.ignore_speed,
        seed_base,
        sample_rate,
        frame_size,
    })))
}

/// The voice of requests that name none: `requested` (`--voice`) matched as a request's `voice`
/// is, else the checkpoint's own. An unknown name is an error, so a typo stops the server,
/// unless `voices_missing` says a voice failed to load: then it may be that one, and the server
/// starts in the checkpoint's voice rather than failing until the network is back.
fn pick_default_voice(
    requested: Option<&str>,
    voices: &[String],
    voices_missing: bool,
    checkpoint: impl FnOnce() -> Option<String>,
) -> Result<String> {
    let checkpoint = || checkpoint().context("no voice embeddings found in model");
    match requested.map(|name| crate::compat::resolve(name, voices)) {
        Some(Ok(Some(voice))) => Ok(voice),
        Some(Err(e)) if voices_missing => {
            let voice = checkpoint()?;
            tracing::warn!(
                "--voice: {e}. Some voices failed to load, so speaking in {voice} until a \
                 restart finds it"
            );
            Ok(voice)
        }
        Some(Err(e)) => anyhow::bail!("--voice: {e}"),
        // Not set, or `default`.
        Some(Ok(None)) | None => checkpoint(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_voice_flag_matches_in_any_case_and_refuses_unknown_names() {
        let voices = vec!["Jette".to_string(), "marius".to_string()];
        let pick = |requested, missing| {
            pick_default_voice(requested, &voices, missing, || Some("marius".to_string()))
        };
        assert_eq!(pick(Some("jette"), false).unwrap(), "Jette");
        assert_eq!(pick(Some("Default"), false).unwrap(), "marius");
        assert_eq!(pick(None, false).unwrap(), "marius");
        let err = pick(Some("Annika"), false).unwrap_err().to_string();
        assert!(err.contains("'Annika'") && err.contains("Jette"), "{err}");
        // Annika may be a catalog voice that could not be downloaded.
        assert_eq!(pick(Some("Annika"), true).unwrap(), "marius");
        assert!(pick_default_voice(None, &[], false, || None).is_err());
    }

    #[test]
    fn gain_raises_the_level_without_clipping() {
        assert!(output_level(0.0).unwrap().is_empty());
        assert!(output_level(f32::NAN).is_err());
        assert_eq!(output_level(-3.0).unwrap().len(), 1);

        // A 440 Hz tone peaking at -3 dBFS, raised by 6 dB: the limiter holds it at -1 dBFS.
        let rate = 24000;
        let peak = 10f32.powf(-3.0 / 20.0);
        let tone = |i: usize| (i as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin() * peak;
        let mut pcm: Vec<f32> = (0..rate as usize).map(tone).collect();
        use ptts::comp::AudioModule;
        let mut chain = ptts::comp::Chain::from_modules(rate, &output_level(6.0).unwrap());
        chain.process(&mut pcm);
        let ceiling = 10f32.powf(-1.0 / 20.0);
        assert!(pcm.iter().all(|x| x.abs() <= ceiling + 1e-6));
        // Past the limiter's attack, the tone is louder than it went in.
        let out_peak = pcm[rate as usize / 2..].iter().fold(0f32, |m, x| m.max(x.abs()));
        assert!(out_peak > peak * 1.2, "{out_peak} vs {peak}");
    }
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
            None,
            DeviceKind::Cpu,
            Quant::Q80,
            0.3,
            7,
            Normalize::OFF,
            Rules::NONE,
            &[],
            0.0,
            std::num::NonZeroUsize::new(1).unwrap(),
            &Default::default(),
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
