use xn::{Backend, Result, Tensor, WithDTypeF};

/// Rotary position embedding (RoPE).
/// Precomputes cos/sin tables and wraps the tensor `rope_i` primitive.
#[derive(Clone, Debug)]
pub struct RotaryEmbedding<T: WithDTypeF, B: Backend> {
    cos: Tensor<T, B>,
    sin: Tensor<T, B>,
}

impl<T: WithDTypeF, B: Backend> RotaryEmbedding<T, B> {
    /// Precompute the `head_dim / 2` inverse frequencies once at model load.
    pub fn inv_freq(head_dim: usize, max_period: f32) -> Vec<f32> {
        let half_dim = head_dim / 2;
        (0..half_dim).map(|i| 1.0f32 / max_period.powf(i as f32 / half_dim as f32)).collect()
    }

    #[cfg(test)]
    pub fn new(
        head_dim: usize,
        offset: usize,
        max_seq_len: usize,
        max_period: f32,
        device: &B,
    ) -> Result<Self> {
        let inv_freq = Self::inv_freq(head_dim, max_period);
        Self::from_inv_freq(&inv_freq, offset, max_seq_len, device)
    }

    /// Build tables for `offset..offset + max_seq_len` from precomputed `inv_freq`.
    pub fn from_inv_freq(
        inv_freq: &[f32],
        offset: usize,
        max_seq_len: usize,
        device: &B,
    ) -> Result<Self> {
        let positions = (0..max_seq_len).map(|pos| (pos + offset) as f32);
        Self::at_positions_with_freq(inv_freq, positions, max_seq_len, device)
    }

    /// Tables that move `len` keys, already embedded at their positions, `shift` positions
    /// back: every row is the rotation by `-shift`. For a cache that drops `shift` positions in
    /// front of them.
    pub fn shift_back(
        head_dim: usize,
        shift: usize,
        len: usize,
        max_period: f32,
        device: &B,
    ) -> Result<Self> {
        let inv_freq = Self::inv_freq(head_dim, max_period);
        let positions = std::iter::repeat_n(-(shift as f32), len);
        Self::at_positions_with_freq(&inv_freq, positions, len, device)
    }

    fn at_positions_with_freq(
        inv_freq: &[f32],
        positions: impl Iterator<Item = f32>,
        len: usize,
        device: &B,
    ) -> Result<Self> {
        let half_dim = inv_freq.len();
        let mut cos_data = Vec::with_capacity(len * half_dim);
        let mut sin_data = Vec::with_capacity(len * half_dim);
        for pos in positions {
            for &freq in inv_freq {
                let angle = pos * freq;
                cos_data.push(T::from_f32(angle.cos()));
                sin_data.push(T::from_f32(angle.sin()));
            }
        }

        let cos = Tensor::from_vec(cos_data, (len, half_dim), device)?;
        let sin = Tensor::from_vec(sin_data, (len, half_dim), device)?;
        Ok(Self { cos, sin })
    }

    /// The rows of the table at `positions`, a `[n]` index tensor on the device.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub fn rows(&self, positions: &Tensor<i64, B>) -> Result<Self> {
        let cos = self.cos.index_select(positions, 0)?;
        let sin = self.sin.index_select(positions, 0)?;
        Ok(Self { cos, sin })
    }

    pub(crate) fn cos(&self) -> &Tensor<T, B> {
        &self.cos
    }

    pub(crate) fn sin(&self) -> &Tensor<T, B> {
        &self.sin
    }

    /// Apply RoPE to one tensor in [B, T, H, D] layout.
    pub fn rotate(&self, x: &Tensor<T, B>) -> Result<Tensor<T, B>> {
        let (b, t, h, d) = x.dims4()?;
        if t == 1 {
            let x = x.reshape((b, h, 1, d))?;
            return x.rope_i(&self.cos, &self.sin, 0)?.reshape((b, 1, h, d));
        }
        let x = x.transpose(1, 2)?.contiguous()?;
        x.rope_i(&self.cos, &self.sin, 0)?.transpose(1, 2)?.contiguous()
    }

    /// Apply RoPE to q and k already in [B, H, T, D] layout, avoiding round-trip transposes.
    pub fn forward_bhtd(
        &self,
        q: &Tensor<T, B>,
        k: &Tensor<T, B>,
    ) -> Result<(Tensor<T, B>, Tensor<T, B>)> {
        let q = q.rope_i(&self.cos, &self.sin, 0)?;
        let k = k.rope_i(&self.cos, &self.sin, 0)?;
        Ok((q, k))
    }

    /// Apply RoPE to q and k tensors in [B, T, H, D] layout.
    /// Internally transposes to [B, H, T, D] for the `rope_i` primitive.
    pub fn forward(
        &self,
        q: &Tensor<T, B>,
        k: &Tensor<T, B>,
    ) -> Result<(Tensor<T, B>, Tensor<T, B>)> {
        let (b, t, h, d) = q.dims4()?;
        if t == 1 {
            // [B, 1, H, D] and [B, H, 1, D] have identical memory layout, so reshape avoids
            // four contiguous copies per layer during autoregressive decode.
            let q =
                q.reshape((b, h, 1, d))?.rope_i(&self.cos, &self.sin, 0)?.reshape((b, 1, h, d))?;
            let k =
                k.reshape((b, h, 1, d))?.rope_i(&self.cos, &self.sin, 0)?.reshape((b, 1, h, d))?;
            return Ok((q, k));
        }
        // [B, T, H, D] -> [B, H, T, D]
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let q = q.rope_i(&self.cos, &self.sin, 0)?;
        let k = k.rope_i(&self.cos, &self.sin, 0)?;
        // [B, H, T, D] -> [B, T, H, D]
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        Ok((q, k))
    }
}
