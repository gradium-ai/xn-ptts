//! The streaming transformer both the flow LM and Mimi are built on, with its KV caches.
//!
//! [`StreamingTransformerState`] holds one cache per layer. [`Kind`] picks which model a layer
//! belongs to, as the two lay out their attention differently.

use crate::layer_scale::LayerScale;
use crate::q8::Q8Linear;
use crate::rope::RotaryEmbedding;
use xn::inplace_ops::UnaryOp;
use xn::nn::{Around, LayerNorm, Linear, var_builder::Path};
use xn::{Backend, BackendQ, ModuleT, Result, Tensor, TensorView, Unquantized, WithDTypeF};

/// State for StreamingMultiheadAttention.
#[derive(Debug, Clone)]
pub struct StreamingMHAState<T: WithDTypeF, B: Backend> {
    /// Key cache: shape [batch_size, sequence_length, num_heads, dim_per_head]
    pub k_cache: Tensor<T, B>,
    /// Value cache: shape [batch_size, sequence_length, num_heads, dim_per_head]
    pub v_cache: Tensor<T, B>,
    /// Current end position (number of tokens seen so far). With a ring, the position of the
    /// next row, wherever its slot is.
    pub current_end: usize,
    /// Set when the cache is a ring of slots rather than appended to, see
    /// [`StreamingTransformer::start_ring`].
    pub ring: Option<RingSlots>,
}

/// A flow-LM cache used as a ring: rows stay in their slots, and new rows take the slots of
/// those dropped. Every layer's state carries one, all alike.
#[derive(Debug, Clone)]
pub struct RingSlots {
    /// Which slots hold a row attention may see.
    pub valid: Vec<bool>,
    /// The slot the next row goes into.
    pub write: usize,
    /// One past the highest slot written: attention spans `0..filled`.
    pub filled: usize,
}

impl RingSlots {
    /// The decode step's mask over `0..filled`, the row being written included, or `None` when
    /// it would hide nothing.
    fn decode_mask<T: WithDTypeF, B: Backend>(&self, dev: &B) -> Result<Option<Tensor<T, B>>> {
        let filled = self.filled.max(self.write + 1);
        let seen = |s: usize| s == self.write || self.valid[s];
        if (0..filled).all(seen) {
            return Ok(None);
        }
        let data = (0..filled)
            .map(|s| T::from_f32(if seen(s) { 0.0 } else { f32::NEG_INFINITY }))
            .collect();
        Ok(Some(Tensor::from_vec(data, (1, filled), dev)?))
    }
}

impl<T: WithDTypeF, B: Backend> StreamingMHAState<T, B> {
    /// Copy the filled rows without replacing the destination buffers. Recorded
    /// graphs keep their addresses, while a new session owns fresh storage.
    pub(crate) fn copy_prefix_from(&mut self, src: &Self) -> Result<()> {
        let used = src.current_end;
        if used > 0 {
            let full = used == src.k_cache.dim(1usize)?;
            for (dst, rows) in [(&self.k_cache, &src.k_cache), (&self.v_cache, &src.v_cache)] {
                if full {
                    dst.slice_set(rows, 1usize, 0)?;
                } else {
                    dst.slice_set(&rows.narrow(1, 0..used)?.contiguous()?, 1usize, 0)?;
                }
            }
        }
        self.current_end = used;
        Ok(())
    }

    pub fn device(&self) -> &B {
        self.k_cache.device()
    }

    #[allow(clippy::type_complexity)]
    pub fn complete_kv(
        &mut self,
        k: &Tensor<T, B>,
        v: &Tensor<T, B>,
    ) -> Result<(TensorView<T, B>, TensorView<T, B>)> {
        let t = k.dim(1usize)?;
        if let Some(ring) = self.ring.as_mut() {
            if t != 1 {
                xn::bail!("a ring cache takes one row at a time, not {t}")
            }
            if ring.valid[ring.write] {
                xn::bail!("ring slot {} still holds a row, evict it first", ring.write)
            }
            self.k_cache.slice_set(k, 1usize, ring.write)?;
            self.v_cache.slice_set(v, 1usize, ring.write)?;
            ring.valid[ring.write] = true;
            ring.filled = ring.filled.max(ring.write + 1);
            self.current_end += 1;
            let keys = self.k_cache.narrow(1, 0..ring.filled)?;
            let values = self.v_cache.narrow(1, 0..ring.filled)?;
            return Ok((keys, values));
        }

        self.k_cache.slice_set(k, 1usize, self.current_end)?;
        self.v_cache.slice_set(v, 1usize, self.current_end)?;

        self.current_end += t;
        let new_end = self.current_end;
        let keys = self.k_cache.narrow(1, 0..new_end)?;
        let values = self.v_cache.narrow(1, 0..new_end)?;
        Ok((keys, values))
    }

    pub fn materialize_causal_mask(&self, num_queries: usize) -> Result<Tensor<T, B>> {
        let num_keys = self.current_end + num_queries;
        // Upper-left triangular mask (causal)
        let mut data = Vec::with_capacity(num_queries * num_keys);
        for q in 0..num_queries {
            for k in 0..num_keys {
                if k <= q + self.current_end {
                    data.push(T::from_f32(0.0));
                } else {
                    data.push(T::from_f32(f32::NEG_INFINITY));
                }
            }
        }
        Tensor::from_vec(data, (num_queries, num_keys), self.k_cache.device())
    }
}

/// A single-token flow-LM step whose position lives on the device, so that its kernels take
/// no position argument and one recorded step replays at any position (a CUDA graph).
///
/// The keys and values are scattered to the position, the attention runs over the whole
/// cache with `mask` hiding the unfilled slots, and RoPE reads its row of a full-length table.
pub(crate) struct DeviceStep<T: WithDTypeF, B: Backend> {
    /// `[b, 1, h, d]`, every entry the position: the scatter index for the new key and value.
    kv_idx: Tensor<i64, B>,
    /// `[1, kv]`: `0` for the filled slots, the current one included, `-inf` for the others.
    mask: Tensor<T, B>,
    rope: RotaryEmbedding<T, B>,
}

impl<T: WithDTypeF, B: Backend> DeviceStep<T, B> {
    /// Records the per-step work: `pos` is `[1]`, `mask` the persistent `[1, kv]` mask (its
    /// slot at `pos` is opened here), `rope` the full-length table of the transformer.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn new(
        pos: &Tensor<i64, B>,
        mask: &Tensor<T, B>,
        rope: &RotaryEmbedding<T, B>,
        (b, h, d): (usize, usize, usize),
    ) -> Result<Self> {
        let kv_idx = pos.reshape((1, 1, 1, 1))?.broadcast_as((b, 1, h, d))?.contiguous()?;
        let zero = Tensor::zeros((1, 1), mask.device())?;
        mask.scatter_set(&pos.reshape((1, 1))?, &zero, 1)?;
        let rope = rope.rows(pos)?;
        Ok(Self { kv_idx, mask: mask.clone(), rope })
    }
}

/// Streaming multi-head attention (used by the flow LM transformer).
pub struct StreamingMultiheadAttention<Q: BackendQ> {
    in_proj: Q::LinearQ,
    out_proj: Q::LinearQ,
    pub embed_dim: usize,
    pub num_heads: usize,
    /// Width of the queries and of the attention output, see [`Kind::FlowLm`].
    pub attn_dim: usize,
    pub num_kv_heads: usize,
    device: Q::B,
}

impl<Q: BackendQ> StreamingMultiheadAttention<Q> {
    pub fn load(
        vb: &Path<Q::B>,
        embed_dim: usize,
        num_heads: usize,
        attn_dim: usize,
        num_kv_heads: usize,
    ) -> Result<Self> {
        let kv_dim = attn_dim / num_heads * num_kv_heads;
        let in_proj = Q::linear_load(vb.pp("in_proj"), embed_dim, attn_dim + 2 * kv_dim)?;
        let out_proj = Q::linear_load(vb.pp("out_proj"), attn_dim, embed_dim)?;
        let device = vb.device().clone();
        Ok(Self { in_proj, out_proj, embed_dim, num_heads, attn_dim, num_kv_heads, device })
    }

    pub fn init_state(
        &self,
        batch_size: usize,
        sequence_length: usize,
    ) -> Result<StreamingMHAState<Q::T, Q::B>> {
        let dim_per_head = self.attn_dim / self.num_heads;
        let shape = (batch_size, sequence_length, self.num_heads, dim_per_head);
        let dev = &self.device;
        let k_cache = Tensor::zeros(shape, dev)?;
        let v_cache = Tensor::zeros(shape, dev)?;
        Ok(StreamingMHAState { k_cache, v_cache, current_end: 0, ring: None })
    }

    /// The queries, keys and values of `norm(query)`, packed.
    fn project(
        &self,
        query: &Tensor<Q::T, Q::B>,
        norm: &LayerNorm<Q::T, Q::B>,
    ) -> Result<Tensor<Q::T, Q::B>> {
        self.in_proj.forward_around(query, &Around { norm: Some(norm), ..Default::default() })
    }

    /// Rotates the packed projection's queries and keys and appends its keys and values to the
    /// cache. Returns the queries and the cache's filled part.
    #[allow(clippy::type_complexity)]
    fn append_kv(
        &self,
        projected: &Tensor<Q::T, Q::B>,
        rope: &RotaryEmbedding<Q::T, Q::B>,
        state: &mut StreamingMHAState<Q::T, Q::B>,
        step: Option<&DeviceStep<Q::T, Q::B>>,
    ) -> Result<(Tensor<Q::T, Q::B>, TensorView<Q::T, Q::B>, TensorView<Q::T, Q::B>)> {
        let (b, t, _) = projected.dims3()?;
        let (h, kvh) = (self.num_heads, self.num_kv_heads);
        let d = self.attn_dim / h;
        // Fast fused path for standard MHA (no GQA, no CUDA-graph scatter, no ring buffer):
        // splits packed QKV, applies interleaved RoPE to Q and K, and writes K/V directly
        // into the cache in one pass.
        if kvh == h
            && step.is_none()
            && state.ring.is_none()
            && let Some(q) = projected.qkv_rope_cache(
                &state.k_cache,
                &state.v_cache,
                rope.cos(),
                rope.sin(),
                h,
                d,
                state.current_end,
                false,
            )?
        {
            state.current_end += t;
            let new_end = state.current_end;
            let keys = state.k_cache.narrow(1, 0..new_end)?;
            let values = state.v_cache.narrow(1, 0..new_end)?;
            Ok((q, keys, values))
        } else {
            // Split into q, k, v by narrowing on the last dimension
            let (ad, kd) = (self.attn_dim, kvh * d);
            let q = projected.narrow(2, 0..ad)?.contiguous()?.reshape((b, t, h, d))?;
            // Each k/v head serves h / kvh consecutive query heads (torch's `repeat_interleave`). The
            // cache holds them repeated, so attention below sees as many k/v heads as query heads.
            let heads = |x: Tensor<Q::T, Q::B>| {
                if kvh == h {
                    return x.reshape((b, t, h, d));
                }
                x.reshape((b, t, kvh, 1, d))?
                    .broadcast_as((b, t, kvh, h / kvh, d))?
                    .contiguous()?
                    .reshape((b, t, h, d))
            };
            let k = heads(projected.narrow(2, ad..ad + kd)?.contiguous()?)?;
            let v = heads(projected.narrow(2, ad + kd..ad + 2 * kd)?.contiguous()?)?;

            // Apply RoPE: q, k are [b, t, h, d]
            let (q, k) = rope.forward(&q, &k)?;
            if let Some(step) = step {
                state.k_cache.scatter_set(&step.kv_idx, &k, 1)?;
                state.v_cache.scatter_set(&step.kv_idx, &v, 1)?;
                // The whole cache, as the views `sdpa_decode` takes; the mask hides what is unfilled.
                let kv = state.k_cache.dim(1usize)?;
                let keys = state.k_cache.narrow(1, 0..kv)?;
                let values = state.v_cache.narrow(1, 0..kv)?;
                return Ok((q, keys, values));
            }

            let (k, v) = state.complete_kv(&k, &v)?;
            Ok((q, k, v))
        }
    }

    /// `query + layer_scale(attention(norm(query)))`.
    #[tracing::instrument(name = "attn", skip_all)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        query: &Tensor<Q::T, Q::B>,
        norm: &LayerNorm<Q::T, Q::B>,
        layer_scale: Option<&LayerScale<Q::T, Q::B>>,
        rope: &RotaryEmbedding<Q::T, Q::B>,
        state: &mut StreamingMHAState<Q::T, Q::B>,
        mask: Option<&Tensor<Q::T, Q::B>>,
        step: Option<&DeviceStep<Q::T, Q::B>>,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let (b, t, _) = query.dims3()?;
        let projected = self.project(query, norm)?;
        let (h, d) = (self.num_heads, self.attn_dim / self.num_heads);
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        let mask = step.map(|s| &s.mask).or(mask);
        // A plain decode step, in one pass where the backend has one.
        if t == 1
            && self.num_kv_heads == h
            && mask.is_none()
            && state.ring.is_none()
            && let Some(x) = projected.qkv_sdpa_decode(
                &state.k_cache,
                &state.v_cache,
                rope.cos(),
                rope.sin(),
                h,
                d,
                state.current_end,
                inv_sqrt_d,
            )?
        {
            state.current_end += 1;
            return add_projected(query, &self.out_proj, &x, layer_scale);
        }
        let (q, k, v) = self.append_kv(&projected, rope, state, step)?;
        let x = if t == 1 {
            q.sdpa_decode(&k, &v, mask, inv_sqrt_d)?
        } else {
            // Transpose to [b, h, t, d] for attention
            let q = q.transpose(1, 2)?;
            let k = k.transpose(1, 2)?;
            let v = v.transpose(1, 2)?;

            // Scaled dot-product attention
            let scale = Q::T::from_f32(inv_sqrt_d);
            let attn = q.matmul_t(&k)?.scale(scale)?;
            let attn = match mask {
                Some(m) => attn.broadcast_add(m)?,
                None => attn,
            };
            let attn = attn.softmax()?;
            let x = attn.matmul(&v)?;

            // Back to [b, t, h*d]
            x.transpose(1, 2)?.reshape((b, t, self.attn_dim))?.contiguous()?
        };
        add_projected(query, &self.out_proj, &x, layer_scale)
    }
}

/// `x + layer_scale(linear(ys))`.
fn add_projected<L: ModuleT>(
    x: &Tensor<L::T, L::B>,
    linear: &L,
    ys: &Tensor<L::T, L::B>,
    layer_scale: Option<&LayerScale<L::T, L::B>>,
) -> Result<Tensor<L::T, L::B>> {
    match layer_scale {
        None => linear.forward_around(ys, &Around { residual: Some(x), ..Default::default() }),
        Some(scale) => x.add(&scale.forward(&linear.forward(ys)?)?),
    }
}
// ---- KV Cache ----

/// Rolling pre-allocated KV cache with context window trimming.
///
/// Stores K and V in pre-allocated `[b, h, capacity, d]` buffers and returns narrowed views over
/// `start..end`, avoiding the per-frame `Tensor::cat` and `trim` allocations/copies. Compaction
/// happens only once the write cursor reaches `capacity`.
#[derive(Debug)]
pub struct KvCache<T: WithDTypeF, B: Backend> {
    k: Option<Tensor<T, B>>,
    v: Option<Tensor<T, B>>,
    start: usize,
    end: usize,
    capacity: usize,
    context: usize,
    absolute_offset: usize,
}

impl<T: WithDTypeF, B: Backend> Clone for KvCache<T, B> {
    fn clone(&self) -> Self {
        // Deep-copy buffers if already allocated so cloned caches never share mutable storage.
        let copy_opt = |t: &Option<Tensor<T, B>>| {
            t.as_ref().map(|src| src.copy().unwrap_or_else(|_| src.clone()))
        };
        Self {
            k: copy_opt(&self.k),
            v: copy_opt(&self.v),
            start: self.start,
            end: self.end,
            capacity: self.capacity,
            context: self.context,
            absolute_offset: self.absolute_offset,
        }
    }
}

impl<T: WithDTypeF, B: Backend> KvCache<T, B> {
    /// Extra headroom past `context` so compaction runs once every ~16 frames instead of every
    /// frame.
    const SLACK: usize = 256;

    pub fn new(context: usize) -> Self {
        Self { k: None, v: None, start: 0, end: 0, capacity: 0, context, absolute_offset: 0 }
    }

    pub fn current_seq_len(&self) -> Result<usize> {
        Ok(self.end - self.start)
    }

    /// Ensure space for `t` new positions (allocating or compacting if needed) and return the
    /// write offset into `self.k` / `self.v`.
    pub(crate) fn prepare_append(
        &mut self,
        b: usize,
        h: usize,
        t: usize,
        d: usize,
        dev: &B,
    ) -> Result<usize> {
        let active = self.end - self.start;
        let needed_after_compact = active + t;

        if self.k.is_none() || needed_after_compact > self.capacity {
            let new_cap = (self.context + Self::SLACK).max(needed_after_compact);
            let k_buf = Tensor::zeros((b, h, new_cap, d), dev)?;
            let v_buf = Tensor::zeros((b, h, new_cap, d), dev)?;
            if active > 0
                && let (Some(old_k), Some(old_v)) = (&self.k, &self.v)
            {
                let prev_k = old_k.narrow(2, self.start..self.end)?.contiguous()?;
                let prev_v = old_v.narrow(2, self.start..self.end)?.contiguous()?;
                k_buf.slice_set(&prev_k, 2usize, 0)?;
                v_buf.slice_set(&prev_v, 2usize, 0)?;
            }
            self.k = Some(k_buf);
            self.v = Some(v_buf);
            self.start = 0;
            self.end = active;
            self.capacity = new_cap;
        } else if self.end + t > self.capacity
            && let (Some(k_buf), Some(v_buf)) = (&self.k, &self.v)
        {
            // Compact active window down to index 0.
            if active > 0 {
                let prev_k = k_buf.narrow(2, self.start..self.end)?.contiguous()?;
                let prev_v = v_buf.narrow(2, self.start..self.end)?.contiguous()?;
                k_buf.slice_set(&prev_k, 2usize, 0)?;
                v_buf.slice_set(&prev_v, 2usize, 0)?;
            }
            self.start = 0;
            self.end = active;
        }
        Ok(self.end)
    }

    /// Advance the cursor by `t` after writing directly at the offset returned by
    /// [`Self::prepare_append`], returning views of the active window `(k, v)`.
    #[allow(clippy::type_complexity)]
    pub(crate) fn finish_append(
        &mut self,
        t: usize,
    ) -> Result<(TensorView<T, B>, TensorView<T, B>)> {
        self.end += t;
        self.absolute_offset += t;
        let k_buf = self.k.as_ref().unwrap();
        let v_buf = self.v.as_ref().unwrap();
        let k_view = k_buf.narrow(2, self.start..self.end)?;
        let v_view = v_buf.narrow(2, self.start..self.end)?;
        Ok((k_view, v_view))
    }

    /// Append new k, v (shape `[b, h, t, d]`) and return views of the active window `(k, v)`.
    #[allow(clippy::type_complexity)]
    pub fn append(
        &mut self,
        new_k: &Tensor<T, B>,
        new_v: &Tensor<T, B>,
    ) -> Result<(TensorView<T, B>, TensorView<T, B>)> {
        let (b, h, t, d) = new_k.dims4()?;
        let pos = self.prepare_append(b, h, t, d, new_k.device())?;
        let k_buf = self.k.as_ref().unwrap();
        let v_buf = self.v.as_ref().unwrap();
        k_buf.slice_set(new_k, 2usize, pos)?;
        v_buf.slice_set(new_v, 2usize, pos)?;
        self.finish_append(t)
    }

    pub fn trim(&mut self) -> Result<()> {
        let active = self.end - self.start;
        // Keep `context - 1` positions: with the next query, a window of `context` (pocket-tts's
        // `delta < context`).
        let keep = self.context.saturating_sub(1);
        if active > keep {
            self.start = self.end - keep;
        }
        Ok(())
    }
}

// ---- State types ----

#[derive(Clone, Debug)]
pub enum LayerAttentionState<T: WithDTypeF, B: Backend> {
    Mimi(KvCache<T, B>),
    FlowLm(StreamingMHAState<T, B>),
}

#[derive(Clone, Debug)]
pub struct StreamingTransformerState<T: WithDTypeF, B: Backend> {
    pub layer_states: Vec<LayerAttentionState<T, B>>,
}

impl<T: WithDTypeF, B: Backend> StreamingTransformerState<T, B> {
    pub(crate) fn flow_cache(&self) -> Option<&StreamingMHAState<T, B>> {
        self.layer_states.iter().find_map(|layer| match layer {
            LayerAttentionState::FlowLm(mha) => Some(mha),
            LayerAttentionState::Mimi(_) => None,
        })
    }

    /// The next flow-LM position. All its layers advance together.
    pub fn flow_position(&self) -> usize {
        self.flow_cache().map_or(0, |mha| mha.current_end)
    }

    /// Count `n` more filled positions in every flow-LM layer, after a step that wrote them
    /// without moving the host-side position (see [`DeviceStep`]).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn advance(&mut self, n: usize) {
        for layer in self.layer_states.iter_mut() {
            if let LayerAttentionState::FlowLm(mha) = layer {
                mha.current_end += n;
            }
        }
    }

    /// A fresh state with room for `seq_budget` positions, holding a copy of the filled prefix.
    ///
    /// Use this rather than `Clone`: cloning an `xn` tensor shares its storage, so two
    /// generations started from one clone would write into the same KV buffers. Mimi caches are
    /// fixed-context ring buffers and are cloned as-is.
    pub fn with_seq_budget(&self, seq_budget: usize) -> Result<Self> {
        let mut layer_states = Vec::with_capacity(self.layer_states.len());
        for layer in self.layer_states.iter() {
            let copied = match layer {
                LayerAttentionState::Mimi(kv) => LayerAttentionState::Mimi(kv.clone()),
                LayerAttentionState::FlowLm(mha) => {
                    if mha.ring.is_some() {
                        xn::bail!("a ring cache cannot be resized")
                    }
                    let used = mha.current_end;
                    if used > seq_budget {
                        xn::bail!(
                            "cannot fit {used} filled KV positions into a budget of {seq_budget}"
                        )
                    }
                    let (b, _, h, d) = mha.k_cache.dims4()?;
                    let dev = mha.device();
                    let shape = (b, seq_budget, h, d);
                    let mut dst = StreamingMHAState {
                        k_cache: Tensor::zeros(shape, dev)?,
                        v_cache: Tensor::zeros(shape, dev)?,
                        current_end: 0,
                        ring: None,
                    };
                    dst.copy_prefix_from(mha)?;
                    LayerAttentionState::FlowLm(dst)
                }
            };
            layer_states.push(copied);
        }
        Ok(Self { layer_states })
    }
}

// ---- MimiStreamingMultiheadAttention ----
// Uses KV cache with context window.

// On native ARM, xn can dispatch up to 64 query rows to a NEON dot
// kernel with a different summation order. Keep each split above that
// limit, including the last one. Accelerate has no such cutoff.
const MIMI_QUERY_BLOCK: usize = if cfg!(feature = "accelerate") { 64 } else { 80 };

fn block_mimi_attention<T: WithDTypeF, B: Backend>(queries: usize) -> bool {
    use std::any::TypeId;
    // Other GEMM kernels can change summation order when the key range shrinks.
    cfg!(all(
        target_arch = "aarch64",
        any(
            all(target_os = "macos", feature = "accelerate"),
            all(target_os = "linux", not(feature = "kai")),
        )
    )) && TypeId::of::<(T, B)>() == TypeId::of::<(f32, xn::CpuDevice)>()
        && queries > 64
        && queries.is_multiple_of(16)
}

/// Skip keys masked for every query in a block. The cache views can start partway
/// through their backing tensors, so narrow them relative to the active window.
fn mimi_window_attention<T: WithDTypeF, B: Backend>(
    q: &Tensor<T, B>,
    k: &TensorView<T, B>,
    v: &TensorView<T, B>,
    context: usize,
    scale: f32,
) -> Result<Tensor<T, B>> {
    let queries = q.dim(2usize)?;
    let keys = k.dims()[2];
    let past = keys - queries;
    let mut parts = Vec::with_capacity(queries.div_ceil(MIMI_QUERY_BLOCK));
    let mut start = 0;
    while start < queries {
        let end = if !cfg!(feature = "accelerate") && queries - start < 2 * MIMI_QUERY_BLOCK {
            queries
        } else {
            (start + MIMI_QUERY_BLOCK).min(queries)
        };
        // xn sums softmax in groups of 16, then handles a short tail separately.
        // Drop only whole groups of zeros. Keep the original tail length after
        // the last visible group or its sum can round differently.
        let lo = (past + start + 1).saturating_sub(context) / 16 * 16;
        let hi = ((past + end).next_multiple_of(16) + keys % 16).min(keys);
        let scores = q.narrow(2, start..end)?.matmul_t(&k.narrow(2, lo..hi)?)?;
        {
            // The product is fresh. Scale its visible entries and mask the two
            // edges directly, avoiding a dense mask and two more score tensors.
            let mut storage = scores.storage_mut()?;
            let Some(data) = (&mut *storage as &mut dyn std::any::Any).downcast_mut::<Vec<f32>>()
            else {
                xn::bail!("blocked Mimi attention requires f32 CPU storage")
            };
            for (i, row) in data.chunks_exact_mut(hi - lo).enumerate() {
                let right = past + start + i % (end - start) + 1 - lo;
                let left = right.saturating_sub(context);
                row[..left].fill(f32::NEG_INFINITY);
                for x in &mut row[left..right] {
                    *x *= scale;
                }
                row[right..].fill(f32::NEG_INFINITY);
            }
        }
        let output = scores.softmax()?.matmul(&v.narrow(2, lo..hi)?)?;
        if start == 0 && end == queries {
            return Ok(output);
        }
        parts.push(output);
        start = end;
    }
    Tensor::cat(&parts.iter().collect::<Vec<_>>(), 2)
}

pub struct MimiStreamingMultiheadAttention<T: WithDTypeF, B: Backend> {
    in_proj: Linear<T, B>,
    out_proj: Linear<T, B>,
    /// q8_0 versions of `in_proj` and `out_proj`, used instead when set.
    q8: Option<(Q8Linear, Q8Linear)>,
    embed_dim: usize,
    num_heads: usize,
    context: usize,
}

impl<T: WithDTypeF, B: Backend> MimiStreamingMultiheadAttention<T, B> {
    pub fn load(vb: &Path<B>, embed_dim: usize, num_heads: usize, context: usize) -> Result<Self> {
        let out_dim = 3 * embed_dim;
        let in_proj = Linear::load(vb.pp("in_proj"), embed_dim, out_dim)?;
        let out_proj = Linear::load(vb.pp("out_proj"), embed_dim, embed_dim)?;
        Ok(Self { in_proj, out_proj, q8: None, embed_dim, num_heads, context })
    }

    pub fn init_state(&self) -> Result<KvCache<T, B>> {
        Ok(KvCache::new(self.context))
    }

    pub(crate) fn forward(
        &self,
        query: &Tensor<T, B>,
        rope: &RotaryEmbedding<T, B>,
        state: &mut KvCache<T, B>,
        mask: Option<&Tensor<T, B>>,
    ) -> Result<Tensor<T, B>> {
        let (b, t, _) = query.dims3()?;
        let d = self.embed_dim / self.num_heads;

        let projected = match &self.q8 {
            Some((in_proj, _)) => in_proj.forward(query)?,
            None => self.in_proj.forward(query)?,
        };
        let write_pos = state.prepare_append(b, self.num_heads, t, d, projected.device())?;
        let (q, k, v) = if let Some(q) = projected.qkv_rope_cache(
            state.k.as_ref().unwrap(),
            state.v.as_ref().unwrap(),
            rope.cos(),
            rope.sin(),
            self.num_heads,
            d,
            write_pos,
            true,
        )? {
            let (k, v) = state.finish_append(t)?;
            (q, k, v)
        } else {
            let packed = projected.reshape((b, t, 3, self.num_heads, d))?;
            // Split and move directly into [b, h, t, d] once, so RoPE and attention avoid the
            // [b, t, h, d] -> [b, h, t, d] -> [b, t, h, d] -> [b, h, t, d] round-trip.
            let q = packed
                .narrow(2, 0..1)?
                .reshape((b, t, self.num_heads, d))?
                .transpose(1, 2)?
                .contiguous()?;
            let k = packed
                .narrow(2, 1..2)?
                .reshape((b, t, self.num_heads, d))?
                .transpose(1, 2)?
                .contiguous()?;
            let v = packed
                .narrow(2, 2..3)?
                .reshape((b, t, self.num_heads, d))?
                .transpose(1, 2)?
                .contiguous()?;

            // RoPE directly on [b, h, t, d]
            let (q, k) = rope.forward_bhtd(&q, &k)?;

            // KV cache with context trimming (returns strided views; matmul consumes them directly)
            let (k, v) = state.append(&k, &v)?;
            (q, k, v)
        };

        // Attention with causal mask
        let scale = 1.0 / (d as f32).sqrt();
        let x = if mask.is_none() && block_mimi_attention::<T, B>(t) {
            mimi_window_attention(&q, &k, &v, self.context, scale)?
        } else {
            let attn = q.matmul_t(&k)?.scale(T::from_f32(scale))?;
            let attn = match mask {
                Some(m) => attn.broadcast_add(m)?,
                None => attn,
            };
            attn.softmax()?.matmul(&v)?
        };

        state.trim()?;

        let x = x.transpose(1, 2)?.reshape((b, t, self.embed_dim))?;
        match &self.q8 {
            Some((_, out_proj)) => out_proj.forward(&x.contiguous()?),
            None => self.out_proj.forward(&x),
        }
    }
}

// ---- StreamingTransformerLayer ----

enum AttentionKind<Q: BackendQ> {
    Mimi(MimiStreamingMultiheadAttention<Q::T, Q::B>),
    FlowLm(StreamingMultiheadAttention<Q>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Mimi,
    /// Queries and the attention output are `attn_dim` wide, and keys and values have
    /// `num_kv_heads` heads, each shared by `num_heads / num_kv_heads` query heads (grouped-query
    /// attention). `d_model` and `num_heads` give the usual attention.
    FlowLm {
        attn_dim: usize,
        num_kv_heads: usize,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Attention {
    kind: Kind,
    d_model: usize,
    num_heads: usize,
    head_dim: usize,
}

impl Kind {
    pub(crate) fn validate(self, d_model: usize, num_heads: usize) -> Result<Attention> {
        if d_model == 0 {
            xn::bail!("d_model must be positive")
        }
        let (attn_dim, num_kv_heads) = match self {
            Kind::Mimi => (d_model, num_heads),
            Kind::FlowLm { attn_dim, num_kv_heads } => (attn_dim, num_kv_heads),
        };
        if attn_dim == 0 || num_heads == 0 || !attn_dim.is_multiple_of(num_heads) {
            xn::bail!("the config's {num_heads} attention heads do not divide its width {attn_dim}")
        }
        if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
            xn::bail!(
                "the config's {num_kv_heads} key/value heads do not divide its {num_heads} \
                 attention heads"
            )
        }
        let head_dim = attn_dim / num_heads;
        if !head_dim.is_multiple_of(2) {
            xn::bail!("rotary embeddings need an even head dimension, got {head_dim}")
        }
        Ok(Attention { kind: self, d_model, num_heads, head_dim })
    }
}

/// FFN activation. `erf` is the exact GELU; Pocket TTS uses `gelu(approximate="tanh")`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Gelu {
    Tanh,
    #[default]
    Erf,
}

impl Gelu {
    fn forward<T: WithDTypeF, B: Backend>(self, x: &Tensor<T, B>) -> Result<Tensor<T, B>> {
        match self {
            Gelu::Tanh => gelu_tanh(x),
            Gelu::Erf => x.gelu_erf(),
        }
    }
}

/// The tanh GELU, `0.5 x (1 + tanh(u))` with `u = sqrt(2 / pi) (x + 0.044715 x^3)`, computed as
/// `x sigmoid(2u)`: the same function, and faster on CPU than xn's `tanh` or its `gelu_erf`.
fn gelu_tanh<T: WithDTypeF, B: Backend>(x: &Tensor<T, B>) -> Result<Tensor<T, B>> {
    let u2 =
        x.sqr()?.scale_add(T::from_f32(0.071_354_82), T::from_f32(1.595_769))?.broadcast_mul(x)?;
    u2.sigmoid()?.broadcast_mul(x)
}

pub struct StreamingTransformerLayer<Q: BackendQ> {
    self_attn: AttentionKind<Q>,
    norm1: LayerNorm<Q::T, Q::B>,
    norm2: LayerNorm<Q::T, Q::B>,
    linear1: Q::LinearQ,
    linear2: Q::LinearQ,
    /// q8_0 versions of `linear1` and `linear2`, used instead when set.
    q8: Option<(Q8Linear, Q8Linear)>,
    layer_scale_1: Option<LayerScale<Q::T, Q::B>>,
    layer_scale_2: Option<LayerScale<Q::T, Q::B>>,
    pub gelu: Gelu,
}

impl<Q: BackendQ> StreamingTransformerLayer<Q> {
    pub fn load(
        vb: &Path<Q::B>,
        d_model: usize,
        num_heads: usize,
        dim_feedforward: usize,
        context: Option<usize>,
        layer_scale: Option<f64>,
        kind: Kind,
    ) -> Result<Self> {
        let self_attn = match kind {
            Kind::Mimi => AttentionKind::Mimi(MimiStreamingMultiheadAttention::load(
                &vb.pp("self_attn"),
                d_model,
                num_heads,
                context.unwrap_or(250),
            )?),
            Kind::FlowLm { attn_dim, num_kv_heads } => {
                AttentionKind::FlowLm(StreamingMultiheadAttention::load(
                    &vb.pp("self_attn"),
                    d_model,
                    num_heads,
                    attn_dim,
                    num_kv_heads,
                )?)
            }
        };

        let norm1 = LayerNorm::load(vb.pp("norm1"), d_model, 1e-5)?;
        let norm2 = LayerNorm::load(vb.pp("norm2"), d_model, 1e-5)?;
        let linear1 = Q::linear_load(vb.pp("linear1"), d_model, dim_feedforward)?;
        let linear2 = Q::linear_load(vb.pp("linear2"), dim_feedforward, d_model)?;

        let layer_scale_1 = if layer_scale.is_some() {
            Some(LayerScale::load(&vb.pp("layer_scale_1"), d_model)?)
        } else {
            None
        };
        let layer_scale_2 = if layer_scale.is_some() {
            Some(LayerScale::load(&vb.pp("layer_scale_2"), d_model)?)
        } else {
            None
        };

        Ok(Self {
            self_attn,
            norm1,
            norm2,
            linear1,
            linear2,
            q8: None,
            layer_scale_1,
            layer_scale_2,
            gelu: Gelu::default(),
        })
    }

    pub fn init_state(
        &self,
        batch_size: usize,
        sequence_length: usize,
    ) -> Result<LayerAttentionState<Q::T, Q::B>> {
        let s = match &self.self_attn {
            AttentionKind::Mimi(attn) => LayerAttentionState::Mimi(attn.init_state()?),
            AttentionKind::FlowLm(attn) => {
                LayerAttentionState::FlowLm(attn.init_state(batch_size, sequence_length)?)
            }
        };
        Ok(s)
    }

    #[tracing::instrument(name = "transformer-layer", skip_all)]
    pub(crate) fn forward(
        &self,
        x: &Tensor<Q::T, Q::B>,
        rope: &RotaryEmbedding<Q::T, Q::B>,
        state: &mut LayerAttentionState<Q::T, Q::B>,
        mask: Option<&Tensor<Q::T, Q::B>>,
        step: Option<&DeviceStep<Q::T, Q::B>>,
    ) -> Result<Tensor<Q::T, Q::B>> {
        // Self-attention block: x + layer_scale_1(attn(norm1(x)))
        let x = match (&self.self_attn, state) {
            (AttentionKind::Mimi(_), _) if step.is_some() => {
                xn::bail!("a device-position step runs only flow-LM attention, not Mimi's")
            }
            (AttentionKind::Mimi(attn), LayerAttentionState::Mimi(cache)) => {
                let out = attn.forward(&self.norm1.forward(x)?, rope, cache, mask)?;
                match &self.layer_scale_1 {
                    Some(scale) => x.add(&scale.forward(&out)?)?,
                    None => x.add(&out)?,
                }
            }
            (AttentionKind::FlowLm(attn), LayerAttentionState::FlowLm(state)) => {
                let scale = self.layer_scale_1.as_ref();
                attn.forward(x, &self.norm1, scale, rope, state, mask, step)?
            }
            _ => xn::bail!("attention kind and state type mismatch"),
        };

        // FF block: x + layer_scale_2(ff(norm2(x)))
        let scale = self.layer_scale_2.as_ref();
        if let Some((linear1, linear2)) = &self.q8 {
            let ys = self.gelu.forward(&linear1.forward(&self.norm2.forward(&x)?)?)?;
            let ys = linear2.forward(&ys)?;
            return match scale {
                Some(scale) => x.add(&scale.forward(&ys)?),
                None => x.add(&ys),
            };
        }
        let ys = match self.gelu {
            Gelu::Erf => {
                let activation = Some(UnaryOp::GeluErf);
                let around = Around { norm: Some(&self.norm2), activation, ..Default::default() };
                self.linear1.forward_around(&x, &around)?
            }
            Gelu::Tanh => {
                let around = Around { norm: Some(&self.norm2), ..Default::default() };
                gelu_tanh(&self.linear1.forward_around(&x, &around)?)?
            }
        };
        add_projected(&x, &self.linear2, &ys, scale)
    }
}

/// The q8_0 copies of one Mimi layer's matmuls: attention in and out, then feed-forward.
pub(crate) struct LayerQ8 {
    attn: (Q8Linear, Q8Linear),
    ff: (Q8Linear, Q8Linear),
}

impl<B: Backend> StreamingTransformerLayer<Unquantized<f32, B>> {
    fn prepare_q8(&self) -> Result<LayerQ8> {
        let AttentionKind::Mimi(attn) = &self.self_attn else {
            xn::bail!("only a Mimi transformer can be quantized this way")
        };
        Ok(LayerQ8 {
            attn: (Q8Linear::from_linear(&attn.in_proj)?, Q8Linear::from_linear(&attn.out_proj)?),
            ff: (Q8Linear::from_linear(&self.linear1)?, Q8Linear::from_linear(&self.linear2)?),
        })
    }

    fn apply_q8(&mut self, q8: LayerQ8) {
        if let AttentionKind::Mimi(attn) = &mut self.self_attn {
            attn.q8 = Some(q8.attn);
        }
        self.q8 = Some(q8.ff);
    }
}

impl<B: Backend> StreamingTransformer<Unquantized<f32, B>> {
    /// The q8_0 copies of every layer's matmuls, for [`Self::apply_q8`]. Changes nothing, so a
    /// failure leaves the transformer as it was. CPU only.
    pub(crate) fn prepare_q8(&self) -> Result<Vec<LayerQ8>> {
        self.layers.iter().map(|l| l.prepare_q8()).collect()
    }

    pub(crate) fn apply_q8(&mut self, q8: Vec<LayerQ8>) {
        self.layers.iter_mut().zip(q8).for_each(|(l, q)| l.apply_q8(q));
    }
}

// ---- StreamingTransformer ----

pub struct StreamingTransformer<Q: BackendQ> {
    pub layers: Vec<StreamingTransformerLayer<Q>>,
    max_period: f32,
    head_dim: usize,
    inv_freq: Vec<f32>,
}

impl<Q: BackendQ> StreamingTransformer<Q> {
    pub fn set_gelu(&mut self, gelu: Gelu) {
        self.layers.iter_mut().for_each(|l| l.gelu = gelu);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        vb: &Path<Q::B>,
        d_model: usize,
        num_heads: usize,
        num_layers: usize,
        layer_scale: Option<f64>,
        dim_feedforward: usize,
        context: Option<usize>,
        max_period: f32,
        kind: Kind,
    ) -> Result<Self> {
        let attention = kind.validate(d_model, num_heads)?;
        Self::load_validated(
            vb,
            attention,
            num_layers,
            layer_scale,
            dim_feedforward,
            context,
            max_period,
        )
    }

    pub(crate) fn load_validated(
        vb: &Path<Q::B>,
        attention: Attention,
        num_layers: usize,
        layer_scale: Option<f64>,
        dim_feedforward: usize,
        context: Option<usize>,
        max_period: f32,
    ) -> Result<Self> {
        let Attention { kind, d_model, num_heads, head_dim } = attention;
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(StreamingTransformerLayer::load(
                &vb.pp("layers").pp(i),
                d_model,
                num_heads,
                dim_feedforward,
                context,
                layer_scale,
                kind,
            )?);
        }

        let inv_freq = RotaryEmbedding::<Q::T, Q::B>::inv_freq(head_dim, max_period);
        Ok(Self { layers, head_dim, max_period, inv_freq })
    }

    pub fn init_state(
        &self,
        batch_size: usize,
        sequence_length: usize,
    ) -> Result<StreamingTransformerState<Q::T, Q::B>> {
        let layer_states = self
            .layers
            .iter()
            .map(|l| l.init_state(batch_size, sequence_length))
            .collect::<Result<Vec<_>>>()?;
        Ok(StreamingTransformerState { layer_states })
    }

    pub fn forward(
        &self,
        x: &Tensor<Q::T, Q::B>,
        state: &mut StreamingTransformerState<Q::T, Q::B>,
    ) -> Result<Tensor<Q::T, Q::B>> {
        self.run(x, state, false)
    }

    /// Only the KV entries survive a standalone voice or text prompt. The last layer's
    /// attention output and feed-forward block cannot affect them.
    pub(crate) fn prefill(
        &self,
        x: &Tensor<Q::T, Q::B>,
        state: &mut StreamingTransformerState<Q::T, Q::B>,
    ) -> Result<()> {
        self.run(x, state, true)?;
        Ok(())
    }

    fn run(
        &self,
        x: &Tensor<Q::T, Q::B>,
        state: &mut StreamingTransformerState<Q::T, Q::B>,
        cache_only: bool,
    ) -> Result<Tensor<Q::T, Q::B>> {
        let mut x = x.clone();
        let (_, seq_len, _) = x.dims3()?;
        // At single-token decode every cached key is visible, so the causal mask is identically
        // zero: the FlowLm branch masks nothing at all, and the Mimi branch trims its cache to
        // `context - 1` before this point, which makes its window condition vacuous too. Building
        // that mask means filling a Vec on the host, uploading it and adding it per layer, all
        // to add zero.
        let mask = if seq_len == 1 {
            // A ring hides the slots of dropped rows until new rows take them.
            match state.layer_states.first() {
                Some(LayerAttentionState::FlowLm(StreamingMHAState { ring: Some(r), .. })) => {
                    r.decode_mask(x.device())?
                }
                _ => None,
            }
        } else {
            match state.layer_states.first() {
                // The blocked CPU path applies the causal window inside each tile.
                Some(LayerAttentionState::Mimi(_))
                    if block_mimi_attention::<Q::T, Q::B>(seq_len) =>
                {
                    None
                }
                Some(LayerAttentionState::Mimi(kv_cache)) => {
                    let kv_seq_len = kv_cache.current_seq_len()?;
                    let context = kv_cache.context;
                    // Causal mask of shape (1, 1, seq_len, kv_seq_len + seq_len) with -inf in upper triangle
                    let mask_data = (0..seq_len)
                        .flat_map(|seq_idx| {
                            let seq_idx = seq_idx + kv_seq_len;
                            (0..kv_seq_len + seq_len).map(move |attn_idx| {
                                // delta = seq_idx - attn_idx in 0..context
                                if attn_idx <= seq_idx && seq_idx < attn_idx + context {
                                    Q::T::from_f32(0.0)
                                } else {
                                    Q::T::from_f32(f32::NEG_INFINITY)
                                }
                            })
                        })
                        .collect::<Vec<_>>();
                    let mask = Tensor::from_vec(
                        mask_data,
                        (1, 1, seq_len, kv_seq_len + seq_len),
                        x.device(),
                    )?;
                    Some(mask)
                }
                Some(LayerAttentionState::FlowLm(kv_cache)) => {
                    Some(kv_cache.materialize_causal_mask(seq_len)?)
                }
                _ => None,
            }
        };
        let offset = state
            .layer_states
            .first()
            .map(|s| match s {
                LayerAttentionState::Mimi(kv_cache) => kv_cache.absolute_offset,
                LayerAttentionState::FlowLm(mha_state) => mha_state.current_end,
            })
            .unwrap_or(0);
        let rope = RotaryEmbedding::from_inv_freq(&self.inv_freq, offset, seq_len, x.device())?;
        for (i, (layer, layer_state)) in self.layers.iter().zip(&mut state.layer_states).enumerate()
        {
            if cache_only
                && i + 1 == self.layers.len()
                && let (AttentionKind::FlowLm(attn), LayerAttentionState::FlowLm(cache)) =
                    (&layer.self_attn, &mut *layer_state)
            {
                attn.append_kv(&attn.project(&x, &layer.norm1)?, &rope, cache, None)?;
                break;
            }
            x = layer.forward(&x, &rope, layer_state, mask.as_ref(), None)?;
        }
        Ok(x)
    }

    /// The RoPE table for positions `0..len`, for [`DeviceStep::new`].
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn rope_table(
        &self,
        len: usize,
        device: &Q::B,
    ) -> Result<RotaryEmbedding<Q::T, Q::B>> {
        RotaryEmbedding::from_inv_freq(&self.inv_freq, 0, len, device)
    }

    /// One token at the position `step` holds, see [`DeviceStep`]. Leaves the host-side
    /// position alone: the caller advances it.
    pub(crate) fn forward_step(
        &self,
        x: &Tensor<Q::T, Q::B>,
        state: &mut StreamingTransformerState<Q::T, Q::B>,
        step: &DeviceStep<Q::T, Q::B>,
    ) -> Result<Tensor<Q::T, Q::B>> {
        if let Some(LayerAttentionState::FlowLm(StreamingMHAState { ring: Some(_), .. })) =
            state.layer_states.first()
        {
            xn::bail!("a ring cache steps on the host, not through a device step")
        }
        let mut x = x.clone();
        for (layer, layer_state) in self.layers.iter().zip(state.layer_states.iter_mut()) {
            x = layer.forward(&x, &step.rope, layer_state, None, Some(step))?;
        }
        Ok(x)
    }

    /// Makes the flow-LM cache a ring of its slots: rows stay where they are written, and
    /// [`Self::set_ring_slot`] picks the slot of the next one. The rows cached so far stay.
    pub fn start_ring(&self, state: &mut StreamingTransformerState<Q::T, Q::B>) -> Result<()> {
        for layer in state.layer_states.iter_mut() {
            let LayerAttentionState::FlowLm(mha) = layer else {
                xn::bail!("only a flow-LM cache can be a ring")
            };
            let (slots, used) = (mha.k_cache.dim(1usize)?, mha.current_end);
            let valid = (0..slots).map(|s| s < used).collect();
            mha.ring = Some(RingSlots { valid, write: used, filled: used });
        }
        Ok(())
    }

    /// The slot of a ring cache's next row.
    pub fn set_ring_slot(
        &self,
        state: &mut StreamingTransformerState<Q::T, Q::B>,
        slot: usize,
    ) -> Result<()> {
        for layer in state.layer_states.iter_mut() {
            let LayerAttentionState::FlowLm(StreamingMHAState { ring: Some(ring), .. }) = layer
            else {
                xn::bail!("not a ring cache, see start_ring")
            };
            if slot >= ring.valid.len() {
                xn::bail!("slot {slot} of a {}-slot ring", ring.valid.len())
            }
            ring.write = slot;
        }
        Ok(())
    }

    /// Drops the rows in `slots` from a ring cache without moving anything: they are hidden from
    /// attention until new rows take their slots, and every other row past the first `prefix`
    /// slots has its key rotated back by `slots.len()` positions where it lies, so the next
    /// position is that much lower and every distance between kept rows is unchanged. The kept
    /// keys and values were computed with the dropped rows in view, so this is a sliding window,
    /// not the state a sequence without them would have reached.
    pub fn evict(
        &self,
        state: &mut StreamingTransformerState<Q::T, Q::B>,
        prefix: usize,
        slots: &[usize],
    ) -> Result<()> {
        let count = slots.len();
        for layer in state.layer_states.iter_mut() {
            let LayerAttentionState::FlowLm(mha) = layer else {
                xn::bail!("only a flow-LM cache can evict")
            };
            let Some(ring) = mha.ring.as_mut() else {
                xn::bail!("not a ring cache, see start_ring")
            };
            if count > mha.current_end {
                xn::bail!("cannot evict {count} of {} positions", mha.current_end)
            }
            // Every slot is checked before any changes, so a refused call leaves the cache as is.
            for &s in slots {
                if s < prefix || !ring.valid.get(s).copied().unwrap_or(false) {
                    xn::bail!("slot {s} holds no row past the prefix")
                }
            }
            for &s in slots {
                ring.valid[s] = false;
            }
            // The kept rows, a run of consecutive slots at a time.
            let mut s = prefix;
            while s < ring.filled {
                if !ring.valid[s] {
                    s += 1;
                    continue;
                }
                let start = s;
                while s < ring.filled && ring.valid[s] {
                    s += 1;
                }
                let rope = RotaryEmbedding::shift_back(
                    self.head_dim,
                    count,
                    s - start,
                    self.max_period,
                    mha.k_cache.device(),
                )?;
                let k = mha.k_cache.narrow(1, start..s)?.contiguous()?;
                mha.k_cache.slice_set(&rope.rotate(&k)?, 1usize, start)?;
            }
            mha.current_end -= count;
        }
        Ok(())
    }
}

// ---- ProjectedTransformer ----

pub struct ProjectedTransformer<Q: BackendQ> {
    pub transformer: StreamingTransformer<Q>,
    input_proj: Option<Linear<Q::T, Q::B>>,
    output_projs: Vec<Option<Linear<Q::T, Q::B>>>,
}

impl<Q: BackendQ> ProjectedTransformer<Q> {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        vb: &Path<Q::B>,
        input_dimension: usize,
        output_dimensions: &[usize],
        d_model: usize,
        num_heads: usize,
        num_layers: usize,
        layer_scale: Option<f64>,
        context: usize,
        max_period: f32,
        dim_feedforward: usize,
    ) -> Result<Self> {
        let transformer = StreamingTransformer::load(
            &vb.pp("transformer"),
            d_model,
            num_heads,
            num_layers,
            layer_scale,
            dim_feedforward,
            Some(context),
            max_period,
            Kind::Mimi,
        )?;

        Self::with_projections(vb, transformer, d_model, input_dimension, output_dimensions)
    }

    pub(crate) fn with_projections(
        vb: &Path<Q::B>,
        transformer: StreamingTransformer<Q>,
        d_model: usize,
        input_dimension: usize,
        output_dimensions: &[usize],
    ) -> Result<Self> {
        let input_proj = if d_model != input_dimension {
            Some(Linear::load(vb.pp("input_proj"), input_dimension, d_model)?)
        } else {
            None
        };

        let mut output_projs = Vec::new();
        for (i, &out_dim) in output_dimensions.iter().enumerate() {
            if d_model == out_dim {
                output_projs.push(None);
            } else {
                let proj = Linear::load(vb.pp("output_proj").pp(i), d_model, out_dim)?;
                output_projs.push(Some(proj));
            }
        }

        Ok(Self { transformer, input_proj, output_projs })
    }

    pub fn init_state(
        &self,
        batch_size: usize,
        sequence_length: usize,
    ) -> Result<StreamingTransformerState<Q::T, Q::B>> {
        self.transformer.init_state(batch_size, sequence_length)
    }

    /// Forward pass. Input x is [B, C, T] (conv layout).
    #[tracing::instrument(name = "transformer", skip_all)]
    pub fn forward(
        &self,
        x: &Tensor<Q::T, Q::B>,
        state: &mut StreamingTransformerState<Q::T, Q::B>,
    ) -> Result<Vec<Tensor<Q::T, Q::B>>> {
        // [B, C, T] -> [B, T, C]
        let x = x.transpose(1, 2)?.contiguous()?;

        let x = match &self.input_proj {
            Some(proj) => proj.forward(&x)?,
            None => x,
        };

        let z = self.transformer.forward(&x, state)?;

        let mut ys = Vec::with_capacity(self.output_projs.len());
        for proj in &self.output_projs {
            let y = match proj {
                Some(p) => p.forward(&z)?,
                None => z.clone(),
            };
            ys.push(y.transpose(1, 2)?.contiguous()?);
        }
        Ok(ys)
    }
}

#[cfg(all(
    test,
    target_arch = "aarch64",
    any(
        all(target_os = "macos", feature = "accelerate"),
        all(target_os = "linux", not(feature = "kai")),
    )
))]
#[test]
fn blocked_mimi_matches_dense_attention_with_cache_and_partial_groups() -> Result<()> {
    use xn::CpuDevice;
    let tensor = |len, phase: f32| {
        let data: Vec<f32> = (0..2 * len * 64).map(|i| (i as f32 * phase).sin()).collect();
        Tensor::from_vec(data, (1, 2, len, 64), &CpuDevice)
    };
    for (past, t, context) in [
        (0, 80, 250),
        (16, 128, 250),
        (249, 256, 250),
        (249, 160, 250),
        (249, 208, 250),
        (249, 112, 250),
        (32, 96, 33),
    ] {
        let n = past + t;
        let q = tensor(t, 0.07)?;
        let k = tensor(n + 23, 0.017)?.narrow(2, 7..7 + n)?;
        let v = tensor(n + 23, 0.41)?.narrow(2, 7..7 + n)?;
        let mask = (past..n)
            .flat_map(|i| {
                (0..n).map(move |j| if j <= i && i - j < context { 0.0 } else { f32::NEG_INFINITY })
            })
            .collect();
        let mask = Tensor::from_vec(mask, (1, 1, t, n), &CpuDevice)?;
        let want = q.matmul_t(&k)?.scale(0.125)?.broadcast_add(&mask)?.softmax()?.matmul(&v)?;
        let got = mimi_window_attention(&q, &k, &v, context, 0.125)?;
        assert_eq!(got.to_vec()?, want.to_vec()?, "{past} cached keys, {t} queries");
    }
    Ok(())
}

#[cfg(test)]
mod with_seq_budget_tests {
    use super::*;
    use xn::CpuDevice;

    fn filled_state(seq: usize, used: usize) -> StreamingTransformerState<f32, CpuDevice> {
        // k[b, s, h, d] = s + 100*h so a copied prefix is recognisable, and the
        // never-written tail stays zero.
        let (b, h, d) = (1, 2, 3);
        let data: Vec<f32> = (0..b * seq * h * d)
            .map(|i| {
                let s_ = (i / (h * d)) % seq;
                let h_ = (i / d) % h;
                (s_ + 100 * h_) as f32
            })
            .collect();
        let k = Tensor::from_vec(data.clone(), (b, seq, h, d), &CpuDevice).unwrap();
        let v = Tensor::from_vec(data.iter().map(|x| -x).collect(), (b, seq, h, d), &CpuDevice)
            .unwrap();
        StreamingTransformerState {
            layer_states: vec![LayerAttentionState::FlowLm(StreamingMHAState {
                k_cache: k,
                v_cache: v,
                current_end: used,
                ring: None,
            })],
        }
    }

    fn flat(t: &Tensor<f32, CpuDevice>) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    #[test]
    fn copies_the_used_prefix_and_zero_fills_the_rest() {
        let small = filled_state(4, 3);
        let big = small.with_seq_budget(10).unwrap();
        let LayerAttentionState::FlowLm(mha) = &big.layer_states[0] else { panic!() };
        assert_eq!(big.flow_position(), 3);
        assert_eq!(mha.k_cache.dims(), &[1, 10, 2, 3]);
        let k = flat(&mha.k_cache);
        for pos in 0..3 {
            for h in 0..2 {
                for d in 0..3 {
                    assert_eq!(k[(pos * 2 + h) * 3 + d], (pos + 100 * h) as f32, "pos {pos} h {h}");
                }
            }
        }
        assert!(k[3 * 6..].iter().all(|x| *x == 0.0));
        assert_eq!(
            flat(&mha.v_cache)[0..18],
            flat(&{
                let LayerAttentionState::FlowLm(m) = &small.layer_states[0] else { panic!() };
                m.v_cache.narrow(1, 0..3).unwrap().contiguous().unwrap()
            })[..]
        );
    }

    #[test]
    fn reloading_a_shorter_prefix_resets_the_cursor_in_place() {
        let mut dst = filled_state(6, 5);
        let src = filled_state(4, 2);
        let LayerAttentionState::FlowLm(cache) = &mut dst.layer_states[0] else { panic!() };
        let original = cache.k_cache.clone();
        let zero = Tensor::zeros((1, 2, 2, 3), &CpuDevice).unwrap();
        original.slice_set(&zero, 1usize, 0).unwrap();
        cache.copy_prefix_from(src.flow_cache().unwrap()).unwrap();
        assert_eq!(dst.flow_position(), 2);
        assert_eq!(flat(&original)[3], 100.0);
    }

    #[test]
    fn the_copy_does_not_share_storage_with_the_source() {
        // The whole reason this exists rather than `Clone`.
        let small = filled_state(2, 2);
        let big = small.with_seq_budget(8).unwrap();
        let LayerAttentionState::FlowLm(dst) = &big.layer_states[0] else { panic!() };
        let LayerAttentionState::FlowLm(src) = &small.layer_states[0] else { panic!() };
        let poison = Tensor::from_vec(vec![9e9f32; 6], (1, 1, 2, 3), &CpuDevice).unwrap();
        dst.k_cache.slice_set(&poison, 1usize, 0).unwrap();
        // Index 3 is (pos 0, head 1) = 100.0 in the pattern, so this also fails if the source
        // were zeros all along.
        assert_eq!(flat(&src.k_cache)[3], 100.0, "writing the copy must not reach the source");
    }

    #[test]
    fn a_budget_smaller_than_the_prefix_is_refused() {
        let err = filled_state(4, 3).with_seq_budget(2).unwrap_err().to_string();
        assert!(err.contains("3") && err.contains("2"), "{err}");
        assert!(filled_state(4, 3).with_seq_budget(3).is_ok());
    }
}

#[cfg(test)]
mod grouped_query_tests {
    use super::*;
    use xn::CpuDevice;

    type Q = xn::Unquantized<f32, CpuDevice>;

    /// The norm in front of the attention, plain and without weights.
    fn norm(dim: usize) -> Result<LayerNorm<f32, CpuDevice>> {
        let ones = Tensor::from_vec(vec![1.0; dim], dim, &CpuDevice)?;
        LayerNorm::new(ones, Tensor::zeros(dim, &CpuDevice)?, 1e-5)
    }

    /// Grouped-query attention, here also wider than the model, is the usual attention with each
    /// k/v head's projection rows repeated for the query heads that share it: same outputs over
    /// a prompt and then single steps.
    #[test]
    fn grouped_query_attention_is_attention_with_repeated_kv_heads() -> Result<()> {
        let (embed, h, kvh, d) = (6, 4, 2, 2);
        let (attn, group) = (h * d, h / kvh);
        let mut seed = 1u64;
        let mut rand = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                })
                .collect()
        };
        let (q_w, k_w, v_w) = (rand(attn * embed), rand(kvh * d * embed), rand(kvh * d * embed));
        let (o_w, x) = (rand(embed * attn), rand(5 * embed));
        let repeat = |w: &[f32]| -> Vec<f32> {
            (0..h)
                .flat_map(|j| w[j / group * d * embed..(j / group + 1) * d * embed].to_vec())
                .collect()
        };
        let attention = |num_kv_heads, k: Vec<f32>, v: Vec<f32>| -> Result<_> {
            let in_w = [q_w.clone(), k, v].concat();
            let rows = in_w.len() / embed;
            Ok(StreamingMultiheadAttention::<Q> {
                in_proj: Linear::new(Tensor::from_vec(in_w, (rows, embed), &CpuDevice)?),
                out_proj: Linear::new(Tensor::from_vec(o_w.clone(), (embed, attn), &CpuDevice)?),
                embed_dim: embed,
                num_heads: h,
                attn_dim: attn,
                num_kv_heads,
                device: CpuDevice,
            })
        };
        let norm = norm(embed)?;
        let run = |m: StreamingMultiheadAttention<Q>| -> Result<Vec<f32>> {
            let mut state = m.init_state(1, 8)?;
            let mut out = Vec::new();
            for (start, len) in [(0, 3), (3, 1), (4, 1)] {
                let xs = x[start * embed..(start + len) * embed].to_vec();
                let xs = Tensor::from_vec(xs, (1, len, embed), &CpuDevice)?;
                let mask = (len > 1).then(|| state.materialize_causal_mask(len)).transpose()?;
                let rope = RotaryEmbedding::new(d, start, len, 10_000., &CpuDevice)?;
                out.extend(
                    m.forward(&xs, &norm, None, &rope, &mut state, mask.as_ref(), None)?
                        .to_vec()?,
                );
            }
            Ok(out)
        };
        let grouped = run(attention(kvh, k_w.clone(), v_w.clone())?)?;
        let full = run(attention(h, repeat(&k_w), repeat(&v_w))?)?;
        assert_eq!(grouped.len(), 5 * embed);
        for (a, b) in grouped.iter().zip(&full) {
            assert!((a - b).abs() < 1e-6, "{grouped:?}\n{full:?}");
        }
        Ok(())
    }

    /// A step that keeps its position on the device ([`DeviceStep`], the step a CUDA graph
    /// replays) gives what the host-side step gives at the same position, over grouped k/v
    /// heads: the scatter, the mask over the whole cache and the RoPE row agree with the rest.
    #[test]
    fn a_device_step_is_the_host_step() -> Result<()> {
        let (embed, h, kvh, d, kv) = (6, 4, 2, 2, 8);
        let mut seed = 7u64;
        let mut rand = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                })
                .collect()
        };
        let in_w = rand((h + 2 * kvh) * d * embed);
        let m = StreamingMultiheadAttention::<Q> {
            in_proj: Linear::new(Tensor::from_vec(in_w, ((h + 2 * kvh) * d, embed), &CpuDevice)?),
            out_proj: Linear::new(Tensor::from_vec(
                rand(embed * h * d),
                (embed, h * d),
                &CpuDevice,
            )?),
            embed_dim: embed,
            num_heads: h,
            attn_dim: h * d,
            num_kv_heads: kvh,
            device: CpuDevice,
        };
        let x = rand(5 * embed);
        let token = |p: usize| {
            Tensor::from_vec(x[p * embed..(p + 1) * embed].to_vec(), (1, 1, embed), &CpuDevice)
        };

        let norm = norm(embed)?;
        // Both caches hold the same three-token prompt, written the usual way.
        let (mut host, mut device) = (m.init_state(1, kv)?, m.init_state(1, kv)?);
        let prompt = Tensor::from_vec(x[..3 * embed].to_vec(), (1, 3, embed), &CpuDevice)?;
        for state in [&mut host, &mut device] {
            let mask = state.materialize_causal_mask(3)?;
            let rope = RotaryEmbedding::new(d, 0, 3, 10_000., &CpuDevice)?;
            m.forward(&prompt, &norm, None, &rope, state, Some(&mask), None)?;
        }

        let table = RotaryEmbedding::new(d, 0, kv, 10_000., &CpuDevice)?;
        let mask = (0..kv).map(|j| if j < 3 { 0. } else { f32::NEG_INFINITY }).collect();
        let mask = Tensor::from_vec(mask, (1, kv), &CpuDevice)?;
        for p in 3..5 {
            let rope = RotaryEmbedding::new(d, p, 1, 10_000., &CpuDevice)?;
            let want =
                m.forward(&token(p)?, &norm, None, &rope, &mut host, None, None)?.to_vec()?;
            let pos = Tensor::from_vec(vec![p as i64], 1, &CpuDevice)?;
            let step = DeviceStep::new(&pos, &mask, &table, (1, h, d))?;
            let got =
                m.forward(&token(p)?, &norm, None, &step.rope, &mut device, None, Some(&step))?;
            let got = got.to_vec()?;
            device.current_end += 1;
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-6, "position {p}:\n{got:?}\n{want:?}");
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod bad_config_tests {
    use super::*;
    use xn::CpuDevice;
    use xn::nn::VB;

    fn load(d_model: usize, num_heads: usize, num_kv_heads: usize) -> Result<()> {
        // An empty safetensors file: the check runs before any weight is read.
        let empty = [2u64.to_le_bytes().as_slice(), b"{}"].concat();
        let vb = VB::from_bytes(vec![empty], CpuDevice)?.root();
        StreamingTransformer::<xn::Unquantized<f32, CpuDevice>>::load(
            &vb,
            d_model,
            num_heads,
            1,
            None,
            4,
            None,
            10_000.,
            Kind::FlowLm { attn_dim: d_model, num_kv_heads },
        )
        .map(drop)
    }

    #[test]
    fn heads_that_do_not_divide_the_width_are_an_error() {
        for heads in [0, 3] {
            let err = load(8, heads, 1).err().unwrap_or_else(|| panic!("{heads} heads for 8 wide"));
            assert!(err.to_string().contains("heads"), "{err}");
        }
    }

    #[test]
    fn kv_heads_that_do_not_divide_the_heads_are_an_error() {
        for kv_heads in [0, 3] {
            let err = load(8, 4, kv_heads).err().unwrap_or_else(|| panic!("{kv_heads} kv heads"));
            assert!(err.to_string().contains("key/value heads"), "{err}");
        }
    }
}

#[cfg(test)]
mod q8_tests {
    use super::*;
    use xn::CpuDevice;
    use xn::nn::VB;

    type F32 = xn::Unquantized<f32, CpuDevice>;
    const D: usize = 64;
    const FF: usize = 128;

    /// A one-layer transformer of `kind` with random weights.
    pub(super) fn transformer(kind: Kind) -> StreamingTransformer<F32> {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(0);
        let p = "layers.0";
        let mut tensors: Vec<(String, Vec<usize>, f32)> = vec![
            (format!("{p}.self_attn.in_proj.weight"), vec![3 * D, D], 0.2),
            (format!("{p}.self_attn.out_proj.weight"), vec![D, D], 0.2),
            (format!("{p}.linear1.weight"), vec![FF, D], 0.2),
            (format!("{p}.linear2.weight"), vec![D, FF], 0.2),
            (format!("{p}.norm1.weight"), vec![D], 1.0),
            (format!("{p}.norm1.bias"), vec![D], 0.1),
            (format!("{p}.norm2.weight"), vec![D], 1.0),
            (format!("{p}.norm2.bias"), vec![D], 0.1),
        ];
        if kind == Kind::Mimi {
            tensors.push((format!("{p}.layer_scale_1.scale"), vec![D], 1.0));
            tensors.push((format!("{p}.layer_scale_2.scale"), vec![D], 1.0));
        }
        let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
        for (name, shape, scale) in tensors {
            let start = data.len();
            for _ in 0..shape.iter().product::<usize>() {
                data.extend(rng.random_range(-scale..scale).to_le_bytes());
            }
            header.insert(
                name,
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
            );
        }
        let header = serde_json::to_vec(&header).unwrap();
        let bytes = [(header.len() as u64).to_le_bytes().as_slice(), &header, &data].concat();
        let vb = VB::from_bytes(vec![bytes], CpuDevice).unwrap().root();
        let layer_scale = (kind == Kind::Mimi).then_some(0.01);
        StreamingTransformer::load(&vb, D, 4, 1, layer_scale, FF, Some(250), 10_000., kind).unwrap()
    }

    fn run(t: &StreamingTransformer<F32>, x: &Tensor<f32, CpuDevice>) -> Vec<f32> {
        let mut state = t.init_state(1, 0).unwrap();
        t.forward(x, &mut state).unwrap().to_vec().unwrap()
    }

    #[test]
    fn cache_only_prompt_preserves_subsequent_outputs() -> Result<()> {
        let t = transformer(Kind::FlowLm { attn_dim: D, num_kv_heads: 4 });
        let input = |n| {
            Tensor::from_vec(
                (0..n * D).map(|i| (i as f32 * 0.37).sin()).collect(),
                (1, n, D),
                &CpuDevice,
            )
        };
        // CPU kernels can round the same calculation differently. Compare the values
        // with the same f32 tolerance as the attention tests, and positions exactly.
        let assert_close = |part: &str, want: Vec<f32>, got: Vec<f32>| {
            assert_eq!(want.len(), got.len(), "{part}");
            for (i, (want, got)) in want.iter().zip(&got).enumerate() {
                assert!((want - got).abs() < 1e-6, "{part}[{i}]: expected {want}, got {got}");
            }
        };
        let mut reference = t.init_state(1, 16)?;
        let mut cached = t.init_state(1, 16)?;
        let mut position = 0;
        for n in [5, 1] {
            let x = input(n)?;
            t.forward(&x, &mut reference)?;
            t.prefill(&x, &mut cached)?;
            position += n;
            let want = reference.flow_cache().unwrap();
            let got = cached.flow_cache().unwrap();
            assert_eq!(want.current_end, position);
            assert_eq!(got.current_end, position);
            for (part, want, got) in
                [("keys", &want.k_cache, &got.k_cache), ("values", &want.v_cache, &got.v_cache)]
            {
                assert_close(
                    part,
                    want.narrow(1, 0..position)?.contiguous()?.to_vec()?,
                    got.narrow(1, 0..position)?.contiguous()?.to_vec()?,
                );
            }
        }
        for n in [3, 1] {
            let x = input(n)?;
            assert_close(
                "output",
                t.forward(&x, &mut reference)?.to_vec()?,
                t.forward(&x, &mut cached)?.to_vec()?,
            );
        }
        Ok(())
    }

    #[test]
    fn a_q8_mimi_transformer_matches_the_f32_one() {
        let mut t = transformer(Kind::Mimi);
        let x = Tensor::from_vec(
            (0..16 * D).map(|i| (i as f32 * 0.37).sin()).collect(),
            (1, 16, D),
            &CpuDevice,
        )
        .unwrap();
        let want = run(&t, &x);
        let q8 = t.prepare_q8().unwrap();
        t.apply_q8(q8);
        let got = run(&t, &x);
        let num: f32 = got.iter().zip(&want).map(|(a, b)| (a - b) * (a - b)).sum();
        let den: f32 = want.iter().map(|b| b * b).sum();
        let err = (num / den).sqrt();
        assert!(err > 0.0 && err < 0.01, "{err}");
    }

    #[test]
    fn a_flow_lm_transformer_is_not_quantized_this_way() {
        let kind = Kind::FlowLm { attn_dim: D, num_kv_heads: 4 };
        let err = transformer(kind).prepare_q8().err().expect("a flow LM layer was quantized");
        assert!(err.to_string().contains("Mimi"), "{err}");
    }
}

#[cfg(test)]
mod ring_tests {
    use super::*;
    use xn::CpuDevice;

    fn rows(n: usize, phase: f32) -> Tensor<f32, CpuDevice> {
        let d = 64;
        let data = (0..n * d).map(|i| (i as f32 * 0.37 + phase).sin()).collect();
        Tensor::from_vec(data, (1, n, d), &CpuDevice).unwrap()
    }

    #[test]
    fn evicting_leaves_the_cache_of_a_sequence_without_them() {
        // A 5-row prompt and 6 frame slots, whose oldest 3 frames go whenever they are full, as
        // a session drops them: three evictions over 15 frames, the later ones wrapping round
        // the ring so the kept frames lie in two runs. In a single layer a row's key and value
        // depend on its own input and position alone, so every frame must see what it would
        // have seen had the evicted frames never been there.
        let t = q8_tests::transformer(Kind::FlowLm { attn_dim: 64, num_kv_heads: 4 });
        let (prompt, frames) = (rows(5, 0.0), rows(15, 1.0));
        let frame = |i: usize| frames.narrow(1, i..i + 1).unwrap().contiguous().unwrap();
        let mut ring = t.init_state(1, 11).unwrap();
        t.forward(&prompt, &mut ring).unwrap();
        t.start_ring(&mut ring).unwrap();
        let mut in_view = 0;
        for i in 0..15 {
            if in_view == 6 {
                let oldest = i - in_view;
                let slots: Vec<usize> = (0..3).map(|j| 5 + (oldest + j) % 6).collect();
                t.evict(&mut ring, 5, &slots).unwrap();
                in_view -= 3;
                let LayerAttentionState::FlowLm(mha) = &ring.layer_states[0] else { panic!() };
                assert_eq!(mha.current_end, 5 + in_view);
            }
            t.set_ring_slot(&mut ring, 5 + i % 6).unwrap();
            let got: Vec<f32> = t.forward(&frame(i), &mut ring).unwrap().to_vec().unwrap();
            in_view += 1;

            let mut plain = t.init_state(1, 11).unwrap();
            t.forward(&prompt, &mut plain).unwrap();
            let mut want = Vec::new();
            for j in i + 1 - in_view..=i {
                want = t.forward(&frame(j), &mut plain).unwrap().to_vec().unwrap();
            }
            let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(err < 1e-4, "frame {i}: {err}");
        }
    }

    #[test]
    fn misuse_of_a_ring_is_refused() {
        let t = q8_tests::transformer(Kind::FlowLm { attn_dim: 64, num_kv_heads: 4 });
        let mut state = t.init_state(1, 8).unwrap();
        t.forward(&rows(4, 0.0), &mut state).unwrap();
        assert!(t.set_ring_slot(&mut state, 4).is_err());
        t.start_ring(&mut state).unwrap();
        assert!(state.with_seq_budget(10).is_err());
        t.set_ring_slot(&mut state, 4).unwrap();
        t.forward(&rows(1, 1.0), &mut state).unwrap();
        assert!(t.evict(&mut state, 4, &[2]).is_err());
        assert!(t.evict(&mut state, 4, &[5]).is_err());
        // Refused as a whole: slot 4 stays in the cache.
        assert!(t.evict(&mut state, 4, &[4, 5]).is_err());
        // Writing over a row still in the cache is refused too.
        t.set_ring_slot(&mut state, 4).unwrap();
        assert!(t.forward(&rows(1, 2.0), &mut state).is_err());
        assert!(t.evict(&mut state, 4, &[4]).is_ok());
        assert!(t.forward(&rows(1, 2.0), &mut state).is_ok());
    }

    #[test]
    fn kv_cache_rolling_compaction_and_clone_isolation() {
        // Context of 8 -> trim keeps 7, SLACK is 256, so 400 steps of 4 tokens crosses compaction
        // multiple times. Every returned window must match the last `min(total, context - 1 + 4)`
        // tokens written, and cloning must deep-copy storage so mutating the clone does not alter
        // the original.
        let mut cache = KvCache::<f32, CpuDevice>::new(8);
        let (b, h, d) = (1, 2, 4);
        let mut history: Vec<Vec<f32>> = Vec::new();
        for step in 0..80usize {
            let chunk: Vec<f32> =
                (0..b * h * 4 * d).map(|i| (step * 1000 + i) as f32 * 0.01).collect();
            let k = Tensor::from_vec(chunk.clone(), (b, h, 4, d), &CpuDevice).unwrap();
            let v = Tensor::from_vec(chunk.iter().map(|x| -x).collect(), (b, h, 4, d), &CpuDevice)
                .unwrap();
            let (kv_k, kv_v) = cache.append(&k, &v).unwrap();

            // Record per-token [h, d] slices in history.
            for t in 0..4 {
                let mut tok = Vec::with_capacity(h * d);
                for hi in 0..h {
                    let base = (hi * 4 + t) * d;
                    tok.extend_from_slice(&chunk[base..base + d]);
                }
                history.push(tok);
            }
            let expected_len = history.len().min(7 + 4);
            let got_k = kv_k.contiguous().unwrap().to_vec().unwrap();
            let got_v = kv_v.contiguous().unwrap().to_vec().unwrap();
            assert_eq!(kv_k.dims(), &[b, h, expected_len, d]);
            let window = &history[history.len() - expected_len..];
            for hi in 0..h {
                for (ti, tok) in window.iter().enumerate() {
                    let got_base = (hi * expected_len + ti) * d;
                    assert_eq!(&got_k[got_base..got_base + d], &tok[hi * d..(hi + 1) * d]);
                    for di in 0..d {
                        assert_eq!(got_v[got_base + di], -tok[hi * d + di]);
                    }
                }
            }
            cache.trim().unwrap();
            assert_eq!(cache.current_seq_len().unwrap(), history.len().min(7));
        }

        // Verify Clone deep-copies the backing buffers.
        let mut cloned = cache.clone();
        let probe =
            Tensor::from_vec(vec![999.0f32; b * h * 2 * d], (b, h, 2, d), &CpuDevice).unwrap();
        let _ = cloned.append(&probe, &probe).unwrap();
        let orig_next =
            Tensor::from_vec(vec![-42.0f32; b * h * d], (b, h, 1, d), &CpuDevice).unwrap();
        let (orig_k, _) = cache.append(&orig_next, &orig_next).unwrap();
        let orig_k_vec = orig_k.contiguous().unwrap().to_vec().unwrap();
        assert!(!orig_k_vec.contains(&999.0));
    }

    #[test]
    fn rope_bhtd_and_single_token_match_reference() {
        let (b, h, d) = (1, 4, 16);
        let inv = RotaryEmbedding::<f32, CpuDevice>::inv_freq(d, 10_000.0);
        // Multi-token BHTD vs forward([B, T, H, D])
        let rope_multi =
            RotaryEmbedding::<f32, CpuDevice>::from_inv_freq(&inv, 5, 3, &CpuDevice).unwrap();
        let q_data: Vec<f32> = (0..b * 3 * h * d).map(|i| (i as f32 * 0.13).sin()).collect();
        let k_data: Vec<f32> = (0..b * 3 * h * d).map(|i| (i as f32 * 0.29).cos()).collect();
        let q_bthd = Tensor::from_vec(q_data, (b, 3, h, d), &CpuDevice).unwrap();
        let k_bthd = Tensor::from_vec(k_data, (b, 3, h, d), &CpuDevice).unwrap();
        let (q_ref, k_ref) = rope_multi.forward(&q_bthd, &k_bthd).unwrap();
        let q_ref = q_ref.transpose(1, 2).unwrap().contiguous().unwrap().to_vec().unwrap();
        let k_ref = k_ref.transpose(1, 2).unwrap().contiguous().unwrap().to_vec().unwrap();

        let q_bhtd = q_bthd.transpose(1, 2).unwrap().contiguous().unwrap();
        let k_bhtd = k_bthd.transpose(1, 2).unwrap().contiguous().unwrap();
        let (q_got, k_got) = rope_multi.forward_bhtd(&q_bhtd, &k_bhtd).unwrap();
        assert_eq!(q_got.to_vec().unwrap(), q_ref);
        assert_eq!(k_got.to_vec().unwrap(), k_ref);

        // t == 1 fast path matches t > 1 slice at the same position.
        let rope_one =
            RotaryEmbedding::<f32, CpuDevice>::from_inv_freq(&inv, 6, 1, &CpuDevice).unwrap();
        let q1 = q_bthd.narrow(1, 1..2).unwrap().contiguous().unwrap();
        let k1 = k_bthd.narrow(1, 1..2).unwrap().contiguous().unwrap();
        let (q1_got, k1_got) = rope_one.forward(&q1, &k1).unwrap();
        let q1_got = q1_got.transpose(1, 2).unwrap().contiguous().unwrap().to_vec().unwrap();
        let k1_got = k1_got.transpose(1, 2).unwrap().contiguous().unwrap().to_vec().unwrap();
        for hi in 0..h {
            let ref_base = (hi * 3 + 1) * d;
            assert_eq!(&q1_got[hi * d..(hi + 1) * d], &q_ref[ref_base..ref_base + d]);
            assert_eq!(&k1_got[hi * d..(hi + 1) * d], &k_ref[ref_base..ref_base + d]);
        }
    }
}
