//! Finding an export's files: a local folder, or a Hugging Face repo as
//! `hf://owner/name[@revision]`, as `ptts::checkpoint` finds Phonon's.
//!
//! A Graphon export holds `config.json`, `model.safetensors` (the text decoder),
//! `gemimi.safetensors` (the encoder) and `tokenizer.json`; a Graphlet export the same without
//! `gemimi.safetensors`, its encoder being in `model.safetensors`. Either can also hold its weights
//! as `model.q8.gguf` and `gemimi.q8.gguf`, which [`crate::quantize`] writes.

use crate::Arch;
use std::path::{Path, PathBuf};
use xn::Result;

/// Which weight files to take when an export has both kinds. Each file falls back to the other
/// kind when it is missing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Weights {
    /// `model.safetensors` and `gemimi.safetensors`, quantized at load if the model's type asks.
    #[default]
    Float,
    /// `model.q8.gguf` and `gemimi.q8.gguf`, stored quantized: a smaller download that loads to
    /// what quantizing the float weights at load gives.
    Q8,
}

impl Weights {
    /// `stem`'s files, the preferred one first.
    fn candidates(self, stem: &str) -> [String; 2] {
        let (float, q8) = (format!("{stem}.safetensors"), format!("{stem}.q8.gguf"));
        match self {
            Self::Float => [float, q8],
            Self::Q8 => [q8, float],
        }
    }
}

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
    pub fn locate(source: &str, weights: Weights) -> Result<Self> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(hub) = ptts::hub::HubSource::parse(source)? {
            tracing::info!(
                repo = hub.repo,
                revision = hub.revision.as_deref().unwrap_or("main"),
                "resolving checkpoint on the Hugging Face Hub"
            );
            return Self::find(weights, |name| match ptts::hub::download(&hub, name) {
                Ok(path) => Ok(Some(path)),
                Err(ptts::Error::NotFound(_)) => Ok(None),
                Err(e) => Err(e.into()),
            });
        }
        #[cfg(target_arch = "wasm32")]
        if source.starts_with("hf://") {
            xn::bail!("cannot download {source}: no Hub downloads in this build")
        }
        Self::open(source, weights)
    }

    /// The export in a local folder.
    pub fn open(dir: impl AsRef<Path>, weights: Weights) -> Result<Self> {
        let dir = dir.as_ref();
        if !dir.is_dir() {
            xn::bail!("no export folder at {}", dir.display())
        }
        Self::find(weights, |name| Ok(Some(dir.join(name)).filter(|path| path.is_file())))
            .map_err(|e| xn::Error::msg(format!("{}: {e}", dir.display())))
    }

    /// The export whose files `get` finds, `None` for one it does not have.
    fn find(weights: Weights, get: impl Fn(&str) -> Result<Option<PathBuf>>) -> Result<Self> {
        let file = |name: &str| get(name)?.ok_or_else(|| xn::Error::msg(format!("no {name}")));
        let weights_file = |stem: &str| -> Result<PathBuf> {
            let [first, second] = weights.candidates(stem);
            match get(&first)? {
                Some(path) => Ok(path),
                None => {
                    get(&second)?.ok_or_else(|| xn::Error::msg(format!("no {first} or {second}")))
                }
            }
        };
        let config = file("config.json")?;
        let arch = Arch::read(&config)?;
        let encoder = match arch {
            Arch::Graphon => Some(weights_file("gemimi")?),
            Arch::Graphlet => None,
        };
        let weights = weights_file("model")?;
        Ok(Self { arch, config, weights, encoder, tokenizer: file("tokenizer.json")? })
    }
}

/// Open a weights file, safetensors or GGUF by its extension.
pub(crate) fn weights<B: xn::Backend>(
    path: &Path,
    device: &B,
) -> Result<xn::nn::var_builder::Path<B>> {
    let vb = if path.extension().is_some_and(|e| e == "gguf") {
        let file = std::fs::File::open(path)
            .map_err(|e| xn::Error::msg(format!("opening {}: {e}", path.display())))?;
        xn::nn::VB::load_gguf(std::io::BufReader::new(file), device.clone())?
    } else {
        xn::nn::VB::load(&[path], device.clone())?
    };
    Ok(vb.root())
}

/// Weights already read, safetensors or GGUF by their first bytes.
pub(crate) fn weights_from_bytes<B: xn::Backend>(
    bytes: Vec<u8>,
    device: &B,
) -> Result<xn::nn::var_builder::Path<B>> {
    let vb = if bytes.starts_with(b"GGUF") {
        xn::nn::VB::load_gguf(std::io::Cursor::new(bytes), device.clone())?
    } else {
        xn::nn::VB::from_bytes(vec![bytes], device.clone())?
    };
    Ok(vb.root())
}

/// An export's files read into memory, for a frontend that has no file system to open them
/// from: the browser.
pub struct InMemory {
    /// `config.json`.
    pub config: Vec<u8>,
    /// `tokenizer.json`.
    pub tokenizer: Vec<u8>,
    /// The text decoder's weights, and a Graphlet's encoder's: `model.q8.gguf` or
    /// `model.safetensors`.
    pub weights: Vec<u8>,
    /// A Graphon's encoder, `gemimi.q8.gguf` or `gemimi.safetensors`; `None` for a Graphlet.
    pub encoder: Option<Vec<u8>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_files_follow_the_preference_and_fall_back() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("graphon-checkpoint-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let touch = |name: &str| std::fs::write(dir.join(name), b"").unwrap();
        std::fs::write(dir.join("config.json"), r#"{"trunk": {}}"#).unwrap();
        for name in ["tokenizer.json", "model.safetensors", "gemimi.safetensors", "gemimi.q8.gguf"]
        {
            touch(name);
        }
        let name = |p: &Option<PathBuf>| p.as_ref().unwrap().file_name().unwrap().to_owned();
        let float = Checkpoint::open(&dir, Weights::Float)?;
        assert_eq!(float.arch, Arch::Graphon);
        assert_eq!(float.weights, dir.join("model.safetensors"));
        assert_eq!(name(&float.encoder), "gemimi.safetensors");
        let q8 = Checkpoint::open(&dir, Weights::Q8)?;
        assert_eq!(q8.weights, dir.join("model.safetensors"));
        assert_eq!(name(&q8.encoder), "gemimi.q8.gguf");
        std::fs::write(dir.join("config.json"), r#"{"lm": {}}"#).unwrap();
        let graphlet = Checkpoint::open(&dir, Weights::Q8)?;
        assert_eq!((graphlet.arch, graphlet.encoder), (Arch::Graphlet, None));
        std::fs::remove_file(dir.join("tokenizer.json")).unwrap();
        let missing = Checkpoint::open(&dir, Weights::Float).unwrap_err().to_string();
        assert!(missing.contains("no tokenizer.json"), "{missing}");
        std::fs::remove_dir_all(&dir).unwrap();
        Ok(())
    }

    #[test]
    fn weights_in_memory_load_as_the_same_file_does() -> Result<()> {
        use xn::quantized::{GgmlDType, QStorage, QTensor, gguf_file};
        let dir = std::env::temp_dir().join(format!("graphon-bytes-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let values: Vec<f32> = (0..64).map(|i| i as f32 / 7.0 - 3.0).collect();
        let float = xn::Tensor::from_vec(values.clone(), (2, 32), &xn::CPU)?;
        let st = dir.join("w.safetensors");
        float.save_safetensors("w", &st)?;
        let gguf = dir.join("w.gguf");
        let stored = QTensor::new(QStorage::Cpu(Box::new(values.clone())), (2, 32))?;
        let quantized = QTensor::quantize_f32(&values, float.shape(), GgmlDType::Q8_0)?;
        let mut file = std::fs::File::create(&gguf).unwrap();
        gguf_file::write(&mut file, &[], &[("w", &stored), ("q", &quantized)])?;
        drop(file);
        for path in [&st, &gguf] {
            let from_file = weights(path, &xn::CPU)?;
            let from_bytes = weights_from_bytes(std::fs::read(path).unwrap(), &xn::CPU)?;
            let read = |vb: &xn::nn::var_builder::Path<xn::CpuDevice>, name| {
                vb.tensor::<f32>(name, (2, 32))?.to_vec()
            };
            assert_eq!(read(&from_bytes, "w")?, read(&from_file, "w")?, "{}", path.display());
            assert_eq!(read(&from_file, "w")?, values);
            if path == &gguf {
                assert_eq!(read(&from_bytes, "q")?, read(&from_file, "q")?);
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
        Ok(())
    }
}
