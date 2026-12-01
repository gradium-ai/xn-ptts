//! Writing an export's weights as q8_0 GGUF files, `model.q8.gguf` and, for Graphon,
//! `gemimi.q8.gguf`, which [`crate::checkpoint::Weights::Q8`] loads.
//!
//! The weights quantized are exactly those a q8_0 model quantizes at load: every linear the
//! loader reads through `BackendQ::linear_load`, found by loading the model once with a backend
//! that records them, and the decoders' feed-forward layers, stored padded to a whole number of
//! blocks as the loader pads them. Everything else, the SEANet convolutions, norms, embedding
//! tables and the front end's filters, keeps the type it is stored in. So a q8_0 model loads the
//! same weights from these files as from the float ones, only from a smaller download.

use crate::checkpoint::Checkpoint;
use crate::{Arch, config, graphlet};
use std::cell::RefCell;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use xn::nn::Linear;
use xn::quantized::{GgmlDType, QStorage, QTensor, gguf_file};
use xn::{CpuDevice, Result, Tensor, TypedTensor};

thread_local! {
    static LINEARS: RefCell<HashSet<String>> = RefCell::new(HashSet::new());
}

/// A float CPU backend that records the name of every linear loaded through it.
#[derive(Clone)]
struct Record;

impl xn::BackendQ for Record {
    type T = f32;
    type B = CpuDevice;
    type LinearQ = Linear<f32, CpuDevice>;

    fn from_linear(l: Linear<f32, CpuDevice>) -> Result<Self::LinearQ> {
        Ok(l)
    }

    fn linear_load<V: std::borrow::Borrow<xn::nn::var_builder::Path<CpuDevice>>>(
        vb: V,
        in_features: usize,
        out_features: usize,
    ) -> Result<Self::LinearQ> {
        let vb = vb.borrow();
        LINEARS.with(|l| l.borrow_mut().insert(format!("{}.weight", vb.prefix())));
        Linear::load(vb, in_features, out_features)
    }
}

/// The weights a q8_0 model quantizes, by name in their file.
fn linears(checkpoint: &Checkpoint) -> Result<HashSet<String>> {
    LINEARS.with(|l| l.borrow_mut().clear());
    match checkpoint.arch {
        Arch::Graphon => {
            let config = config::Config::load(&checkpoint.config)?;
            let Some(encoder) = &checkpoint.encoder else { xn::bail!("no encoder weights") };
            crate::Graphon::<Record>::load_files(config, &checkpoint.weights, encoder, xn::CPU)?;
        }
        Arch::Graphlet => {
            let config = graphlet::Config::load(&checkpoint.config)?;
            graphlet::Graphlet::<Record>::load_files(config, &checkpoint.weights, xn::CPU)?;
        }
    }
    Ok(LINEARS.with(|l| l.take()))
}

/// Write `checkpoint`'s weights as q8_0 GGUF files into `out`, named as an export names them;
/// returns their paths. The checkpoint's weights must be its float safetensors files.
pub fn write_q8(checkpoint: &Checkpoint, out: &Path) -> Result<Vec<PathBuf>> {
    let linears = linears(checkpoint)?;
    let mut written = vec![];
    let files =
        [Some((&checkpoint.weights, "model")), checkpoint.encoder.as_ref().map(|e| (e, "gemimi"))];
    for (src, stem) in files.into_iter().flatten() {
        if src.extension().is_none_or(|e| e != "safetensors") {
            xn::bail!("{} is not a safetensors file", src.display())
        }
        let dst = out.join(format!("{stem}.q8.gguf"));
        write_file(src, &dst, &linears)?;
        written.push(dst);
    }
    Ok(written)
}

fn write_file(src: &Path, dst: &Path, linears: &HashSet<String>) -> Result<()> {
    let tensors = xn::safetensors::load_from_file(src, &xn::CPU)?;
    let mut names: Vec<&String> = tensors.keys().collect();
    names.sort();
    let mut out: Vec<(String, QTensor)> = Vec::with_capacity(names.len());
    for name in names {
        let tensor = &tensors[name];
        // The feed-forward pairs are written together, padded, from their `linear_out`.
        if let Some(prefix) = name.strip_suffix(".gating.linear_in.weight") {
            if !tensors.contains_key(&format!("{prefix}.gating.linear_out.weight")) {
                xn::bail!("{name} has no linear_out")
            }
            continue;
        }
        if let Some(prefix) = name.strip_suffix(".gating.linear_out.weight") {
            let w_in = &tensors[&format!("{prefix}.gating.linear_in.weight")];
            let (w_in, w_out) = crate::decoder::pad_ffn(&float(w_in)?, &float(tensor)?)?;
            out.push((format!("{prefix}.gating.linear_in.weight"), q8(&w_in)?));
            out.push((name.clone(), q8(&w_out)?));
            continue;
        }
        let quantized =
            linears.contains(name) && tensor.shape().dims().last().is_some_and(|d| d % 32 == 0);
        let qtensor = if quantized { q8(&float(tensor)?)? } else { as_stored(tensor)? };
        out.push((name.clone(), qtensor));
    }
    let refs: Vec<(&str, &QTensor)> = out.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let file = std::fs::File::create(dst)
        .map_err(|e| xn::Error::msg(format!("creating {}: {e}", dst.display())))?;
    let mut writer = std::io::BufWriter::new(file);
    gguf_file::write(&mut writer, &[], &refs)?;
    use std::io::Write;
    writer.flush().map_err(|e| xn::Error::msg(format!("writing {}: {e}", dst.display())))?;
    Ok(())
}

fn float(tensor: &TypedTensor<CpuDevice>) -> Result<Tensor<f32, CpuDevice>> {
    match tensor {
        TypedTensor::F32(t) => Ok(t.clone()),
        TypedTensor::F16(t) => t.to::<f32>(),
        TypedTensor::BF16(t) => t.to::<f32>(),
        _ => xn::bail!("not a float tensor"),
    }
}

fn q8(tensor: &Tensor<f32, CpuDevice>) -> Result<QTensor> {
    QTensor::quantize_f32(&tensor.to_vec()?, tensor.shape(), GgmlDType::Q8_0)
}

fn as_stored(tensor: &TypedTensor<CpuDevice>) -> Result<QTensor> {
    let shape = tensor.shape().clone();
    match tensor {
        TypedTensor::F32(t) => QTensor::new(QStorage::Cpu(Box::new(t.to_vec()?)), shape),
        TypedTensor::F16(t) => QTensor::new(QStorage::Cpu(Box::new(t.to_vec()?)), shape),
        TypedTensor::BF16(t) => QTensor::new(QStorage::Cpu(Box::new(t.to_vec()?)), shape),
        _ => xn::bail!("only float tensors can be stored in GGUF"),
    }
}
