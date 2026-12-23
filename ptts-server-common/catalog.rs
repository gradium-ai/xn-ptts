//! Voice catalog discovery for both Phonon servers. Each server registers the voices it loads.

use anyhow::Result;
use ptts::voice_catalog::{CatalogVoice, VoiceCatalog};
use std::path::PathBuf;

/// Include every language the checkpoint lists and the server's own. With `--lang none`,
/// serve the whole catalog. Untagged voices are always included. Return successful fetches
/// in catalog order and the number of failed fetches for offline fallback.
pub async fn voices(
    source: &str,
    lang: &'static str,
    listed: &[String],
) -> Result<(Vec<(CatalogVoice, PathBuf)>, usize)> {
    let source = source.to_owned();
    let listed = listed.to_vec();
    // The blocking Hub client runs its own runtime, which cannot be started inside this one.
    tokio::task::spawn_blocking(move || {
        let catalog = VoiceCatalog::new(&source)?;
        let mut voices = Vec::new();
        let mut failed = 0;
        let wanted =
            |language: &String| lang == "none" || language == lang || listed.contains(language);
        for voice in catalog.voices()? {
            if !voice.language.as_ref().is_none_or(wanted) {
                continue;
            }
            match catalog.fetch(voice) {
                Ok(path) => voices.push((voice.clone(), path)),
                Err(e) => {
                    tracing::warn!(
                        target: concat!(env!("CARGO_CRATE_NAME"), "::tts_model"),
                        voice = %voice.name, error = %e, "failed to fetch catalog voice"
                    );
                    failed += 1;
                }
            }
        }
        Ok((voices, failed))
    })
    .await?
}

/// Built-in voices need only an alias, with no voice file to download.
pub async fn built_in_names(
    source: &str,
    voices: Vec<String>,
) -> Result<Vec<(CatalogVoice, String)>> {
    let source = source.to_owned();
    tokio::task::spawn_blocking(move || Ok(VoiceCatalog::new(&source)?.built_in_names(&voices)?))
        .await?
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
    let source = dir.to_str().unwrap();
    let (en, failed) = voices(source, "en", &[]).await?;
    assert_eq!(failed, 0);
    assert_eq!(en.iter().map(|(v, _)| &v.name).collect::<Vec<_>>(), ["Zoey", "Mine"]);
    let (all, failed) = voices(source, "en", &["de".into()]).await?;
    assert_eq!(failed, 1);
    assert_eq!(all.iter().map(|(v, _)| &v.name).collect::<Vec<_>>(), ["Zoey", "Annika", "Mine"]);
    assert_eq!(voices(source, "none", &[]).await?, (all.clone(), failed));
    assert_eq!(voices(source, "en", &["en".into()]).await?, (en, 0));
    let (voice, path) = &all[1];
    assert_eq!(voice.language.as_deref(), Some("de"));
    assert_eq!(voice.voice_id.as_deref(), Some("b2"));
    assert_eq!(*path, dir.join("voices/b.safetensors"));
    let aliases = built_in_names(source, vec!["b2.encoder".into()]).await?;
    assert_eq!(aliases, [(voice.clone(), "b2.encoder".into())]);
    std::fs::remove_dir_all(&dir)?;
    assert!(voices(source, "en", &[]).await.is_err());
    Ok(())
}
