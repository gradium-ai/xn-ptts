//! Finding an export's files: a local folder, or a Hugging Face repo as
//! `hf://owner/name[@revision]`, as `ptts::checkpoint` finds Phonon's.
//!
//! A Graphon export holds `config.json`, `model.safetensors` (the text decoder),
//! `gemimi.safetensors` (the encoder) and `tokenizer.json`; a Graphlet export the same without
//! `gemimi.safetensors`, its encoder being in `model.safetensors`.

use crate::Arch;
use std::path::{Path, PathBuf};
use xn::Result;

/// An export's files, ready for [`crate::Graphon::load`] or [`crate::graphlet::Graphlet::load`].
#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub arch: Arch,
    pub config: PathBuf,
    /// The text decoder's weights, and a Graphlet's encoder's.
    pub weights: PathBuf,
    /// A Graphon's encoder; `None` for a Graphlet.
    pub encoder: Option<PathBuf>,
    pub tokenizer: PathBuf,
}

impl Checkpoint {
    /// Find an export: `hf://owner/name[@revision]` on the Hugging Face Hub, which needs the
    /// `hub` feature, or else a local folder. Downloads go to the Hugging Face cache, or are found
    /// there, and only the files the model uses are downloaded.
    pub fn locate(source: &str) -> Result<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(hub) = ptts::hub::HubSource::parse(source)? {
            return Self::from_hub(&hub);
        }
        #[cfg(target_arch = "wasm32")]
        if source.starts_with("hf://") {
            xn::bail!("cannot download {source}: no Hub downloads in this build")
        }
        Self::open(source)
    }

    /// The export in a local folder.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let file = |name: &str| -> Result<PathBuf> {
            let path = dir.join(name);
            if !path.is_file() {
                xn::bail!("no {name} in {}", dir.display())
            }
            Ok(path)
        };
        let config = file("config.json")?;
        let arch = Arch::read(&config)?;
        let encoder = match arch {
            Arch::Graphon => Some(file("gemimi.safetensors")?),
            Arch::Graphlet => None,
        };
        Ok(Self {
            arch,
            config,
            weights: file("model.safetensors")?,
            encoder,
            tokenizer: file("tokenizer.json")?,
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn from_hub(hub: &ptts::hub::HubSource) -> Result<Self> {
        tracing::info!(
            repo = hub.repo,
            revision = hub.revision.as_deref().unwrap_or("main"),
            "resolving checkpoint on the Hugging Face Hub"
        );
        let get = |name: &str| -> Result<PathBuf> { Ok(ptts::hub::download(hub, name)?) };
        let config = get("config.json")?;
        let arch = Arch::read(&config)?;
        let encoder = match arch {
            Arch::Graphon => Some(get("gemimi.safetensors")?),
            Arch::Graphlet => None,
        };
        Ok(Self {
            arch,
            config,
            weights: get("model.safetensors")?,
            encoder,
            tokenizer: get("tokenizer.json")?,
        })
    }
}
