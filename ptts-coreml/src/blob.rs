//! The "blob v2" weight file, reverse-engineered from a coremltools package.
//!
//! Layout, all offsets 64-byte aligned:
//!
//! ```text
//! 0    : u32 count, u32 version(=2), then zero padding to 64
//! then for each blob:
//!   u32 0xdeadbeef, u32 dtype, u64 size_in_bytes, u64 payload_offset, zero padding to 64
//!   payload
//! ```
//!
//! Weights live here rather than inline in the protobuf, which keeps the model spec small and
//! lets CoreML map them straight from the file.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

/// Blob element types, which are numbered differently again from MIL and ArrayFeatureType.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BlobDType {
    Fp16 = 1,
    Fp32 = 2,
}

const ALIGN: usize = 64;

pub struct BlobWriter {
    buf: Vec<u8>,
    count: u32,
    /// Deduplication index: hash of `(dtype, payload)` -> list of `(dtype, meta_off, data_off, len)`.
    /// Lets multi-function programs share one `weight.bin` even when a function (like a lean
    /// prefill) uses only a subset of the default function's weights.
    dedup: HashMap<u64, Vec<(BlobDType, u64, usize, usize)>>,
}

impl Default for BlobWriter {
    // Not derived: an empty buffer lacks the header `finish` writes into.
    fn default() -> Self {
        Self::new()
    }
}

impl BlobWriter {
    pub fn new() -> Self {
        Self { buf: vec![0u8; ALIGN], count: 0, dedup: HashMap::new() }
    }

    fn pad(&mut self) {
        let r = self.buf.len() % ALIGN;
        if r != 0 {
            self.buf.resize(self.buf.len() + (ALIGN - r), 0);
        }
    }

    /// Append a payload (or reuse an identical existing entry), returning the offset of its
    /// metadata record -- which is what `blobFileValue.offset` refers to, not the payload itself.
    pub fn add(&mut self, dtype: BlobDType, payload: &[u8]) -> u64 {
        let mut h = DefaultHasher::new();
        dtype.hash(&mut h);
        payload.hash(&mut h);
        let key = h.finish();
        if let Some(entries) = self.dedup.get(&key) {
            for &(dt, meta_off, data_off, len) in entries {
                if dt == dtype
                    && len == payload.len()
                    && &self.buf[data_off..data_off + len] == payload
                {
                    return meta_off;
                }
            }
        }
        self.pad();
        let meta_off = self.buf.len() as u64;
        let data_off = meta_off + ALIGN as u64;
        let mut meta = Vec::with_capacity(ALIGN);
        meta.extend_from_slice(&0xdead_beefu32.to_le_bytes());
        meta.extend_from_slice(&(dtype as u32).to_le_bytes());
        meta.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        meta.extend_from_slice(&data_off.to_le_bytes());
        meta.resize(ALIGN, 0);
        self.buf.extend_from_slice(&meta);
        self.buf.extend_from_slice(payload);
        self.count += 1;
        self.dedup.entry(key).or_default().push((
            dtype,
            meta_off,
            data_off as usize,
            payload.len(),
        ));
        meta_off
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.pad();
        self.buf[0..4].copy_from_slice(&self.count.to_le_bytes());
        self.buf[4..8].copy_from_slice(&2u32.to_le_bytes());
        self.buf
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_payloads_reuse_one_offset() {
        let mut w = BlobWriter::new();
        let a = [1u8, 2, 3, 4];
        let b = [5u8, 6, 7, 8];
        let o1 = w.add(BlobDType::Fp16, &a);
        let o2 = w.add(BlobDType::Fp16, &b);
        let o3 = w.add(BlobDType::Fp16, &a);
        let o4 = w.add(BlobDType::Fp32, &a);
        assert_eq!(o1, o3);
        assert_ne!(o1, o2);
        assert_ne!(o1, o4);
        let bytes = w.finish();
        assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), 3);
    }
}
