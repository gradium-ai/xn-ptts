//! Locating the text-to-speech checkpoint on disk or on the Hub, and loading it into a
//! [`Synth`].
//!
//! Everything about *how* speech is generated lives in `ptts::synth`. What is
//! left here is deciding which files to load, which voices to register, and
//! holding the result for the request handlers.

use crate::compat::{Aliases, Compat};
use anyhow::{Context as _, Result};
use ptts::checkpoint::{Checkpoint, ResolveOptions};
use ptts::comp::{GainConfig, LimiterConfig, ModuleConfig};
use ptts::hub::HubSource;
use ptts::preprocess::{Normalize, Rules};
use ptts::synth::{DeviceKind, Quant, Synth};
use ptts::voice_catalog::{DEFAULT_VOICE_CATALOG, VoiceCatalog};
use std::collections::HashMap;
use std::sync::Arc;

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

/// Resolve `model`, `hf://owner/name[@revision]` or a local checkpoint folder or `config.json`
/// in one, with the name it is reported by and where it is from.
async fn locate(model: &str, quant: Quant) -> Result<(Checkpoint, String, String)> {
    let hub = HubSource::parse(model)?;
    let source = model.to_string();
    // The blocking Hub client runs its own runtime, which cannot be started inside this one.
    let checkpoint = tokio::task::spawn_blocking(move || {
        Checkpoint::locate(&source, ResolveOptions { quant, weights: None })
    })
    .await??;
    if let Some(hub) = hub {
        return Ok((checkpoint, hub.repo.clone(), hub.url()));
    }
    let absolute = std::fs::canonicalize(model)?;
    let dir = if absolute.is_dir() {
        absolute.as_path()
    } else {
        absolute.parent().context("config has a parent directory")?
    };
    let name = dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
    Ok((checkpoint, name, env!("CARGO_PKG_REPOSITORY").to_string()))
}

/// The languages whose catalog voices a server loads: those the checkpoint lists, since a
/// request may name any language, and `lang` itself. `None`, every voice, when `lang` is `none`.
fn catalog_languages(lang: &str, listed: &[String]) -> Option<Vec<String>> {
    if lang == "none" {
        return None;
    }
    let mut languages = listed.to_vec();
    if !languages.iter().any(|l| l == lang) {
        languages.push(lang.to_string());
    }
    Some(languages)
}

/// The voices of the catalog `source` names, each downloaded on first use: those in one of
/// `languages` and those with no language, or all of them when `languages` is `None`. A voice
/// that cannot be fetched is logged and skipped, and counted in the second value. Each comes
/// with its name, its file and its language, if the catalog gives one.
async fn catalog_voices(
    source: &str,
    languages: Option<Vec<String>>,
) -> Result<(Vec<CatalogFile>, usize)> {
    let source = source.to_string();
    // The blocking Hub client runs its own runtime, which cannot be started inside this one.
    tokio::task::spawn_blocking(move || {
        let catalog = VoiceCatalog::new(&source)?;
        let (mut voices, mut failed) = (vec![], 0);
        for voice in catalog.voices()? {
            let wanted = |l: &str| languages.as_ref().is_none_or(|ls| ls.iter().any(|w| w == l));
            if !voice.language.as_deref().is_none_or(wanted) {
                continue;
            }
            match catalog.fetch(voice) {
                Ok(path) => voices.push((voice.name.clone(), path, voice.language.clone())),
                Err(e) => {
                    tracing::warn!(voice = %voice.name, error = %e, "failed to fetch catalog voice");
                    failed += 1;
                }
            }
        }
        Ok((voices, failed))
    })
    .await?
}

/// A catalog voice's name, file and language.
type CatalogFile = (String, std::path::PathBuf, Option<String>);

/// The catalog's names for a checkpoint's built-in `voices`, each with the voice it is, for
/// serving them under those names too. Such a checkpoint takes no voice file.
async fn catalog_names(source: &str, voices: Vec<String>) -> Result<Vec<(String, String)>> {
    let source = source.to_string();
    tokio::task::spawn_blocking(move || {
        let names = VoiceCatalog::new(&source)?.built_in_names(&voices)?;
        Ok(names.into_iter().map(|(entry, voice)| (entry.name, voice)).collect())
    })
    .await?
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
    anyhow::ensure!(
        max_concurrent_requests.get() <= tokio::sync::Semaphore::MAX_PERMITS,
        "--max-concurrent-requests must be at most {}",
        tokio::sync::Semaphore::MAX_PERMITS
    );
    quant.check_device(device)?;
    let (m, model_name, model_url) = locate(model, quant).await?;
    let mut extra_voices = if let Some(voice_dir) = voice_dir {
        let found = ptts::loader::voices_in(voice_dir);
        if found.is_empty() {
            tracing::warn!(?voice_dir, "no voice files found in --voice-dir");
        }
        found
    } else {
        Vec::new()
    };
    // Whether a voice that may have been there failed to load, as it can offline.
    let mut voices_missing = false;
    let mut catalog_aliases = Vec::new();
    let mut voice_languages = HashMap::new();
    if let Some(catalog) = voice_catalog {
        let read = if m.config.closed_voices() {
            let built_in = m.config.voices.iter().map(|v| v.name.clone()).collect();
            catalog_names(catalog, built_in).await.map(|names| catalog_aliases = names)
        } else {
            let languages = catalog_languages(normalize.as_str(), &m.config.languages);
            catalog_voices(catalog, languages).await.map(|(voices, failed)| {
                for (name, path, language) in voices {
                    if let Some(language) = language {
                        voice_languages.insert(name.clone(), language);
                    }
                    extra_voices.push((name, path));
                }
                voices_missing |= failed > 0;
            })
        };
        match read {
            Ok(()) => {}
            // Offline, a server that needs no catalog voice still starts.
            Err(e) if catalog == DEFAULT_VOICE_CATALOG => {
                tracing::warn!(error = %e, "the default voice catalog could not be read");
                voices_missing = true;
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
    let mut synth = builder.post_process(post_process).build()?;
    m.register_voices(&mut synth);
    // Additional user voices remain optional and override names from the checkpoint.
    for (name, path) in extra_voices {
        if let Err(e) = synth.add_voice_file(&name, &path) {
            tracing::warn!(voice = %name, error = %e, "failed to load additional voice embedding");
            voices_missing = true;
        }
    }
    for (alias, voice) in catalog_aliases {
        synth.add_voice_alias(&alias, &voice)?;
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
        model_name,
        model_url,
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

    #[test]
    fn the_catalog_languages_are_the_checkpoints_and_lang() {
        let listed = ["en".to_string(), "fr".to_string()];
        assert_eq!(catalog_languages("fr", &listed), Some(vec!["en".into(), "fr".into()]));
        assert_eq!(
            catalog_languages("de", &listed),
            Some(vec!["en".into(), "fr".into(), "de".into()])
        );
        assert_eq!(catalog_languages("de", &[]), Some(vec!["de".into()]));
        assert_eq!(catalog_languages("none", &listed), None);
    }

    #[tokio::test]
    async fn the_catalog_voices_served_are_those_in_the_language() {
        let dir = std::env::temp_dir().join(format!("ptts-server-catalog-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("voices.jsonl"),
            r#"{"name": "Zoey", "filename": "voices/a.safetensors", "language": "en"}
{"name": "Annika", "filename": "voices/b.safetensors", "language": "de"}
{"name": "Mine", "filename": "voices/c.safetensors"}
"#,
        )
        .unwrap();
        let source = dir.to_str().unwrap();
        let names = |voices: Vec<CatalogFile>| -> Vec<String> {
            voices.into_iter().map(|(name, ..)| name).collect()
        };
        let langs = |ls: &[&str]| Some(ls.iter().map(|l| l.to_string()).collect());
        assert_eq!(
            names(catalog_voices(source, langs(&["en"])).await.unwrap().0),
            ["Zoey", "Mine"]
        );
        assert_eq!(
            names(catalog_voices(source, langs(&["en", "de"])).await.unwrap().0),
            ["Zoey", "Annika", "Mine"]
        );
        assert_eq!(
            names(catalog_voices(source, None).await.unwrap().0),
            ["Zoey", "Annika", "Mine"]
        );
        let (_, path, language) = catalog_voices(source, langs(&["de"])).await.unwrap().0.remove(0);
        assert_eq!(language.as_deref(), Some("de"));
        assert_eq!(path, dir.join("voices/b.safetensors"));
        let missing = dir.join("missing");
        assert!(catalog_voices(missing.to_str().unwrap(), langs(&["en"])).await.is_err());
    }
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
        assert_eq!(state.sample_rate, checkpoint.config.mimi.sample_rate as u32);
        let audio = state.synth.say("Hello from Phonon.").unwrap();
        assert!(audio.len() > state.sample_rate as usize / 4);
        assert!(audio.iter().all(|x| x.is_finite()));
        assert!(audio.iter().any(|x| x.abs() > 0.01));
    }
}
