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
    Uint8 = 3,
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

/// 8-bit palettization of a `[rows, cols]` matrix, one 256-entry table per `group` rows,
/// fitted by 1-D k-means: `(indices, tables)`, tables `[rows / group, 256]`.
pub fn palettize8(data: &[f32], rows: usize, cols: usize, group: usize) -> (Vec<u8>, Vec<f32>) {
    let mut idx = vec![0u8; rows * cols];
    let mut tables = vec![0f32; rows / group * 256];
    for g in 0..rows / group {
        let vals = &data[g * group * cols..(g + 1) * group * cols];
        let mut sorted = vals.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        // Start with the entries as dense as the cube root of the density, which is where the
        // least squares fit puts them, then Lloyd iterations on the sorted values.
        let at = |i: usize| sorted[i * (sorted.len() - 1) / 1024] as f64;
        let mut cum = vec![0f64; 1025];
        for i in 0..1024 {
            cum[i + 1] = cum[i] + (at(i + 1) - at(i)).powf(2. / 3.);
        }
        let mut i = 0;
        let mut c: Vec<f32> = (0..256)
            .map(|k| {
                let t = (k as f64 + 0.5) / 256. * cum[1024];
                while i < 1023 && cum[i + 1] < t {
                    i += 1;
                }
                let w = (cum[i + 1] - cum[i]).max(f64::MIN_POSITIVE);
                (at(i) + (at(i + 1) - at(i)) * ((t - cum[i]) / w).clamp(0., 1.)) as f32
            })
            .collect();
        for _ in 0..12 {
            c.sort_by(|a, b| a.total_cmp(b));
            c.dedup();
            let (mut sum, mut cnt) = (vec![0f64; c.len()], vec![0usize; c.len()]);
            let mut j = 0;
            for &v in &sorted {
                while j + 1 < c.len() && (c[j + 1] - v).abs() <= (c[j] - v).abs() {
                    j += 1;
                }
                sum[j] += v as f64;
                cnt[j] += 1;
            }
            for k in 0..c.len() {
                if cnt[k] > 0 {
                    c[k] = (sum[k] / cnt[k] as f64) as f32;
                }
            }
        }
        c.sort_by(|a, b| a.total_cmp(b));
        // The table is stored as fp16: assign against the rounded entries.
        let c: Vec<f32> = c.iter().map(|v| half::f16::from_f32(*v).to_f32()).collect();
        let t = &mut tables[g * 256..(g + 1) * 256];
        t[..c.len()].copy_from_slice(&c);
        t[c.len()..].fill(c[c.len() - 1]);
        for (o, &v) in idx[g * group * cols..(g + 1) * group * cols].iter_mut().zip(vals) {
            let p = c.partition_point(|&x| x < v);
            let k = if p == 0 {
                0
            } else if p == c.len() || (v - c[p - 1]).abs() <= (c[p] - v).abs() {
                p - 1
            } else {
                p
            };
            *o = k as u8;
        }
    }
    (idx, tables)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palettes_are_about_as_close_as_q8_0() {
        // Heavy tails, as trained weights have.
        let (rows, cols) = (32, 512);
        let mut x = 1u64;
        let mut unit = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let data: Vec<f32> = (0..rows * cols)
            .map(|_| {
                let g: f32 = (0..6).map(|_| unit()).sum();
                g * (1. + 4. * g * g)
            })
            .collect();
        let (idx, t) = palettize8(&data, rows, cols, 16);
        let (mut e, mut p) = (0f64, 0f64);
        for (i, &v) in data.iter().enumerate() {
            let q = t[i / (16 * cols) * 256 + idx[i] as usize];
            e += ((q - v) as f64).powi(2);
            p += (v as f64).powi(2);
        }
        let rel = (e / p).sqrt();
        assert!(rel < 0.01, "relative error {rel}");
    }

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
