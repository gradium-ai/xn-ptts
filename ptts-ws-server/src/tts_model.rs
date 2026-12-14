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
use ptts::voice_catalog::{CatalogVoice, DEFAULT_VOICE_CATALOG, VoiceCatalog};
use std::collections::HashMap;
use std::sync::Arc;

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
    /// What a session that sends no `lang` is normalized as.
    pub default_lang: Normalize,
    /// The rewrite rules every session's language is combined with.
    pub rules: Rules,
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

/// A catalog voice to serve: its name, its `voice_id` if the catalog gives one, and its file.
struct FetchedVoice {
    name: String,
    voice_id: Option<String>,
    path: std::path::PathBuf,
}

/// The languages whose catalog voices a server offers. Sessions pick their language, so these are
/// the languages the checkpoint lists plus the server's own `--lang`, which keeps a single-language
/// checkpoint offering the voices of its `--lang`. `--lang none` offers them all (`None`).
fn catalog_languages(lang: &str, listed: &[String]) -> Option<Vec<String>> {
    if lang == "none" {
        return None;
    }
    let mut langs = listed.to_vec();
    if !langs.iter().any(|l| l == lang) {
        langs.push(lang.to_string());
    }
    Some(langs)
}

/// Drops the catalog voices whose name a `--voice-dir` voice already has: a user's own voice must
/// not be replaced by a catalog voice that happens to share its name.
fn drop_shadowed_catalog_voices(
    extra_voices: &[(String, std::path::PathBuf)],
    catalog: &mut Vec<FetchedVoice>,
) {
    catalog.retain(|v| {
        let shadowed = extra_voices.iter().any(|(own, _)| *own == v.name);
        if shadowed {
            tracing::warn!(voice = %v.name, "catalog voice skipped: --voice-dir has one of that name");
        }
        !shadowed
    });
}

/// Keeps one entry per voice name, so a name shared by two languages maps to one embedding. The
/// entry in `lang` wins, otherwise the first one; the others are logged and dropped.
fn dedupe_by_name<'a>(voices: Vec<&'a CatalogVoice>, lang: &str) -> Vec<&'a CatalogVoice> {
    let mut kept: Vec<&CatalogVoice> = vec![];
    for voice in voices {
        match kept.iter().position(|k| k.name == voice.name) {
            None => kept.push(voice),
            Some(i) => {
                let wins = voice.language.as_deref() == Some(lang)
                    && kept[i].language.as_deref() != Some(lang);
                let (keep, drop) = if wins { (voice, kept[i]) } else { (kept[i], voice) };
                tracing::warn!(
                    voice = %voice.name,
                    kept = ?keep.language,
                    dropped = ?drop.language,
                    "two catalog voices share a name; serving one"
                );
                kept[i] = keep;
            }
        }
    }
    kept
}

/// The voices of the catalog `source` names, each downloaded on first use: those in one of
/// `langs` and those with no language, or all of them when `langs` is `None`. A name two voices
/// share is served once, preferring the one in `lang`. A voice that cannot be fetched is logged
/// and skipped.
async fn catalog_voices(
    source: &str,
    langs: Option<Vec<String>>,
    lang: &str,
) -> Result<Vec<FetchedVoice>> {
    let source = source.to_string();
    let lang = lang.to_string();
    // The blocking Hub client runs its own runtime, which cannot be started inside this one.
    tokio::task::spawn_blocking(move || {
        let catalog = VoiceCatalog::new(&source)?;
        let mut voices = vec![];
        let unwanted = |l: &str| langs.as_ref().is_some_and(|langs| !langs.iter().any(|x| x == l));
        let wanted = catalog
            .voices()?
            .iter()
            .filter(|v| !v.language.as_deref().is_some_and(unwanted))
            .collect();
        for voice in dedupe_by_name(wanted, &lang) {
            match catalog.fetch(voice) {
                Ok(path) => voices.push(FetchedVoice {
                    name: voice.name.clone(),
                    voice_id: voice.voice_id.clone(),
                    path,
                }),
                Err(e) => {
                    tracing::warn!(voice = %voice.name, error = %e, "failed to fetch catalog voice")
                }
            }
        }
        Ok(voices)
    })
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
    rules: Rules,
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
    if let Some(catalog) = voice_catalog {
        let langs = catalog_languages(normalize.as_str(), &m.config.languages);
        match catalog_voices(catalog, langs, normalize.as_str()).await {
            Ok(mut voices) => {
                drop_shadowed_catalog_voices(&extra_voices, &mut voices);
                catalog_entries = voices;
            }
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
    for (name, path) in &extra_voices {
        if let Err(e) = synth.add_voice_file(name, path) {
            tracing::warn!(voice = %name, error = %e, "failed to load additional voice embedding")
        }
    }
    // Read before the catalog's voices are added, so the catalog never changes the default. Only
    // when the checkpoint and --voice-dir have no voice does the fallback below take a catalog
    // voice: the first one in byte order, among the served languages.
    let checkpoint_default = synth.default_voice();
    let mut voice_ids = HashMap::new();
    for v in catalog_entries {
        match synth.add_voice_file(&v.name, &v.path) {
            Ok(()) => {
                if let Some(id) = v.voice_id {
                    voice_ids.insert(id, v.name.clone());
                }
            }
            Err(e) => {
                tracing::warn!(voice = %v.name, error = %e, "failed to load additional voice embedding")
            }
        }
    }

    let voices = synth.voices();
    let default_voice = checkpoint_default
        .or_else(|| synth.default_voice())
        .context("no voice embeddings found in model")?;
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
        default_lang: normalize,
        rules,
        max_seq_len,
        seed_base,
        sample_rate,
        frame_size,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_voice_dir_voice_wins_a_name_the_catalog_also_has() {
        let fetched = |name: &str, file: &str| FetchedVoice {
            name: name.to_string(),
            voice_id: None,
            path: std::path::PathBuf::from(file),
        };
        let extra = vec![("Alba".to_string(), std::path::PathBuf::from("mine.safetensors"))];
        let mut catalog = vec![fetched("Alba", "catalog.safetensors"), fetched("Zoey", "z")];
        drop_shadowed_catalog_voices(&extra, &mut catalog);
        let names: Vec<&str> = catalog.iter().map(|v| v.name.as_str()).collect();
        assert_eq!(names, ["Zoey"]);
    }

    #[test]
    fn the_catalog_languages_are_the_checkpoints_plus_the_servers() {
        let listed = |l: &[&str]| l.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let multi = listed(&["en", "fr", "de", "pt", "es"]);
        assert_eq!(catalog_languages("pt", &multi), Some(multi.clone()));
        assert_eq!(
            catalog_languages("ja", &multi),
            Some(listed(&["en", "fr", "de", "pt", "es", "ja"]))
        );
        assert_eq!(catalog_languages("fr", &listed(&["en"])), Some(listed(&["en", "fr"])));
        assert_eq!(catalog_languages("fr", &[]), Some(listed(&["fr"])));
        assert_eq!(catalog_languages("none", &multi), None);
    }

    #[tokio::test]
    async fn the_catalog_voices_served_are_those_in_the_language() {
        let dir = std::env::temp_dir().join(format!("ptts-server-catalog-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("voices.jsonl"),
            r#"{"name": "Zoey", "filename": "voices/a.safetensors", "language": "en"}
{"name": "Annika", "filename": "voices/b.safetensors", "language": "de", "voice_id": "b2"}
{"name": "Mine", "filename": "voices/c.safetensors"}
"#,
        )
        .unwrap();
        let source = dir.to_str().unwrap();
        let names = |voices: Vec<FetchedVoice>| -> Vec<String> {
            voices.into_iter().map(|v| v.name).collect()
        };
        let langs = |langs: &[&str]| Some(langs.iter().map(|l| l.to_string()).collect());
        assert_eq!(
            names(catalog_voices(source, langs(&["en"]), "en").await.unwrap()),
            ["Zoey", "Mine"]
        );
        assert_eq!(
            names(catalog_voices(source, langs(&["en", "de"]), "en").await.unwrap()),
            ["Zoey", "Annika", "Mine"]
        );
        assert_eq!(
            names(catalog_voices(source, None, "none").await.unwrap()),
            ["Zoey", "Annika", "Mine"]
        );
        let annika = catalog_voices(source, langs(&["de"]), "de").await.unwrap().remove(0);
        assert_eq!(annika.path, dir.join("voices/b.safetensors"));
        assert_eq!(annika.voice_id.as_deref(), Some("b2"));
        assert!(catalog_voices(dir.join("missing").to_str().unwrap(), None, "none").await.is_err());
    }

    #[tokio::test]
    async fn a_name_two_languages_share_is_served_once_in_the_servers_language() {
        let dir = std::env::temp_dir().join(format!("ptts-server-dupes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("voices.jsonl"),
            r#"{"name": "Alex", "filename": "voices/de.safetensors", "language": "de", "voice_id": "id-de"}
{"name": "Alex", "filename": "voices/en.safetensors", "language": "en", "voice_id": "id-en"}
{"name": "Sam", "filename": "voices/sam-fr.safetensors", "language": "fr", "voice_id": "sam-fr"}
{"name": "Sam", "filename": "voices/sam-de.safetensors", "language": "de", "voice_id": "sam-de"}
"#,
        )
        .unwrap();
        let source = dir.to_str().unwrap();
        let all = || None;
        let voices = catalog_voices(source, all(), "en").await.unwrap();
        let names: Vec<&str> = voices.iter().map(|v| v.name.as_str()).collect();
        assert_eq!(names, ["Alex", "Sam"]);
        assert_eq!(voices[0].path, dir.join("voices/en.safetensors"));
        // The id of the dropped voice must not reach `voice_ids`, which maps ids to names.
        let ids: Vec<_> = voices.iter().filter_map(|v| v.voice_id.as_deref()).collect();
        assert_eq!(ids, ["id-en", "sam-fr"]);
        // With no entry in the server's language, the first one stays.
        assert_eq!(voices[1].path, dir.join("voices/sam-fr.safetensors"));
    }
}

#[cfg(test)]
mod checkpoint_tests {
    use super::*;

    #[tokio::test]
    #[ignore = "requires PTTS_TEST_MODEL pointing to a private q8 checkpoint"]
    async fn private_checkpoint_loads_with_the_shared_default_voice() {
        let source = std::env::var("PTTS_TEST_MODEL").expect("set PTTS_TEST_MODEL");
        check_private_checkpoint(&source).await;
    }

    #[tokio::test]
    #[ignore = "requires PTTS_TEST_MODEL_DIR pointing to a local folder of the private q8 checkpoint"]
    async fn private_checkpoint_folder_loads_with_the_shared_default_voice() {
        let source = std::env::var("PTTS_TEST_MODEL_DIR").expect("set PTTS_TEST_MODEL_DIR");
        check_private_checkpoint(&source).await;
    }

    async fn check_private_checkpoint(source: &str) {
        let checkpoint =
            Checkpoint::locate(source, ResolveOptions { quant: Quant::Q80, weights: None })
                .unwrap();
        let suffix =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let extra_dir =
            std::env::temp_dir().join(format!("ptts-extra-voices-{}-{suffix}", std::process::id()));
        std::fs::create_dir(&extra_dir).unwrap();
        std::fs::write(extra_dir.join("invalid.safetensors"), b"unreadable optional voice")
            .unwrap();
        let loaded = load(
            source,
            Some(&extra_dir),
            None,
            DeviceKind::Cpu,
            Quant::Q80,
            0.3,
            7,
            1024,
            Normalize::OFF,
            Rules::DEFAULT,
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

    /// With no `default` voice in the checkpoint, a `--voice-dir` voice is the default, not a
    /// catalog voice. The catalog's `Alice` (fr) sorts before `Zoey`, so it would win if the
    /// catalog were read before the default is chosen.
    #[tokio::test]
    #[ignore = "requires PTTS_TEST_MODEL_DIR pointing to a local folder of the q8 checkpoint"]
    async fn catalog_voices_do_not_change_the_default_voice() {
        let source = std::path::PathBuf::from(
            std::env::var("PTTS_TEST_MODEL_DIR").expect("set PTTS_TEST_MODEL_DIR"),
        );
        let suffix =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root =
            std::env::temp_dir().join(format!("ptts-default-{}-{suffix}", std::process::id()));
        let (model, voices, catalog) =
            (root.join("model"), root.join("voices"), root.join("catalog"));
        for dir in [&model, &voices, &catalog] {
            std::fs::create_dir_all(dir).unwrap();
        }
        for entry in std::fs::read_dir(&source).unwrap() {
            let entry = entry.unwrap();
            if entry.file_name() != "default-voice.safetensors" {
                std::os::unix::fs::symlink(entry.path(), model.join(entry.file_name())).unwrap();
            }
        }
        let voice_file = source.join("default-voice.safetensors");
        std::fs::copy(&voice_file, voices.join("Zoey.safetensors")).unwrap();
        std::fs::create_dir_all(catalog.join("voices")).unwrap();
        std::fs::copy(&voice_file, catalog.join("voices/alice.safetensors")).unwrap();
        std::fs::write(
            catalog.join("voices.jsonl"),
            r#"{"name": "Alice", "filename": "voices/alice.safetensors", "language": "fr"}
"#,
        )
        .unwrap();

        let loaded = load(
            model.to_str().unwrap(),
            Some(&voices),
            Some(catalog.to_str().unwrap()),
            DeviceKind::Cpu,
            Quant::Q80,
            0.3,
            7,
            1024,
            "en".parse::<Normalize>().unwrap(),
            Rules::DEFAULT,
            &[],
            std::num::NonZeroUsize::new(1).unwrap(),
        )
        .await;
        std::fs::remove_dir_all(root).unwrap();
        let state = loaded.unwrap();
        assert!(state.voices.iter().any(|v| v == "Alice"));
        assert_eq!(state.default_voice, "Zoey");
    }
}
