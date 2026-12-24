//! Voice catalog discovery for both Phonon servers. Each server registers the voices it loads.

use anyhow::Result;
use ptts::tts_model::TTSConfig;
use ptts::voice_catalog::{CatalogVoice, DEFAULT_VOICE_CATALOG, VoiceCatalog};
use std::path::PathBuf;

const TARGET: &str = concat!(env!("CARGO_CRATE_NAME"), "::tts_model");

#[derive(Default, Debug, PartialEq)]
pub struct Voices {
    pub directory: Vec<(String, PathBuf)>,
    pub files: Vec<(CatalogVoice, PathBuf)>,
    pub aliases: Vec<(CatalogVoice, String)>,
    pub missing: bool,
}

pub async fn discover(
    config: &TTSConfig,
    lang: &'static str,
    voice_dir: Option<&PathBuf>,
    catalog: Option<&str>,
) -> Result<Voices> {
    let directory = voice_dir.map_or_else(Vec::new, |voice_dir| {
        let files = ptts::loader::voices_in(voice_dir);
        if files.is_empty() {
            tracing::warn!(target: TARGET, ?voice_dir, "no voice files found in --voice-dir");
        }
        files
    });
    let found = match catalog {
        Some(source) => catalog_or_offline(source, read(source, config, lang).await)?,
        None => Voices::default(),
    };
    Ok(Voices { directory, ..found })
}

// Offline, a server that needs no default catalog voice can still start.
fn catalog_or_offline(source: &str, result: Result<Voices>) -> Result<Voices> {
    match result {
        Err(e) if source == DEFAULT_VOICE_CATALOG => {
            tracing::warn!(target: TARGET, error = %e, "the default voice catalog could not be read");
            Ok(Voices { missing: true, ..Voices::default() })
        }
        Err(e) => Err(e.context(format!("voice catalog {source}"))),
        Ok(voices) => Ok(voices),
    }
}

async fn read(source: &str, config: &TTSConfig, lang: &'static str) -> Result<Voices> {
    let source = source.to_owned();
    let listed = config.languages.clone();
    let built_in = config
        .closed_voices()
        .then(|| config.voices.iter().map(|v| v.name.clone()).collect::<Vec<_>>());
    // The blocking Hub client runs its own runtime, which cannot be started inside this one.
    tokio::task::spawn_blocking(move || {
        let catalog = VoiceCatalog::new(&source)?;
        let mut found = Voices::default();
        if let Some(names) = built_in {
            found.aliases = catalog.built_in_names(&names)?;
            return Ok(found);
        }
        // Keep catalog order, including untagged voices and every language the checkpoint lists.
        let wanted = |language: &String| lang == "none" || language == lang || listed.contains(language);
        for voice in catalog.voices()? {
            if !voice.language.as_ref().is_none_or(wanted) {
                continue;
            }
            match catalog.fetch(voice) {
                Ok(path) => found.files.push((voice.clone(), path)),
                Err(e) => {
                    tracing::warn!(target: TARGET, voice = %voice.name, error = %e, "failed to fetch catalog voice");
                    found.missing = true;
                }
            }
        }
        Ok(found)
    })
    .await?
}

#[test]
fn only_the_default_catalog_is_optional() {
    let offline = || Err(anyhow::anyhow!("offline"));
    assert!(catalog_or_offline(DEFAULT_VOICE_CATALOG, offline()).unwrap().missing);
    assert_eq!(
        catalog_or_offline("other", offline()).unwrap_err().to_string(),
        "voice catalog other"
    );
}

#[tokio::test]
async fn catalog_selection_preserves_order_metadata_and_fetch_failures() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("ptts-server-catalog-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    std::fs::write(
        dir.join("voices.jsonl"),
        r#"{"name":"Zoey","filename":"a.safetensors","language":"en"}
{"name":"Broken","filename":"../invalid","language":"de"}
{"name":"Annika","filename":"voices/b.safetensors","language":"de","voice_id":"b2"}
{"name":"Mine","filename":"c.safetensors"}
"#,
    )?;
    let source = Some(dir.to_str().unwrap());
    let mut cfg: TTSConfig =
        serde_json::from_str(include_str!("../ptts/tests/fixtures/config.json"))?;
    std::fs::write(dir.join("local.safetensors"), b"")?;
    let local = discover(&cfg, "en", Some(&dir), None).await?;
    assert_eq!(local.directory, [("local".into(), dir.join("local.safetensors"))]);
    assert!(local.files.is_empty() && local.aliases.is_empty() && !local.missing);
    let en = discover(&cfg, "en", None, source).await?;
    assert!(!en.missing);
    assert_eq!(en.files.iter().map(|(v, _)| &v.name).collect::<Vec<_>>(), ["Zoey", "Mine"]);
    let all = discover(&cfg, "none", None, source).await?;
    assert!(all.missing);
    assert_eq!(
        all.files.iter().map(|(v, _)| &v.name).collect::<Vec<_>>(),
        ["Zoey", "Annika", "Mine"]
    );
    cfg.languages = vec!["en".into()];
    assert_eq!(discover(&cfg, "en", None, source).await?, en);
    cfg.languages = vec!["de".into()];
    assert_eq!(discover(&cfg, "en", None, source).await?, all);
    let (voice, path) = &all.files[1];
    assert_eq!(voice.language.as_deref(), Some("de"));
    assert_eq!(voice.voice_id.as_deref(), Some("b2"));
    assert_eq!(*path, dir.join("voices/b.safetensors"));
    cfg.voices =
        serde_json::from_str(r#"[{"name":"b2.encoder","conditions":{"voice_name":"b2"}}]"#)?;
    let built_in = discover(&cfg, "en", None, source).await?;
    assert!(built_in.files.is_empty() && !built_in.missing);
    assert_eq!(built_in.aliases, [(voice.clone(), "b2.encoder".into())]);
    std::fs::remove_dir_all(&dir)?;
    assert!(discover(&cfg, "en", None, source).await.is_err());
    Ok(())
}
