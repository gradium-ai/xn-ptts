//! Drive the CoreML graphs as one TTS pipeline.
//!
//! Voice conditioning runs once per voice and is kept as a snapshot of the KV cache. Each
//! utterance then restores that snapshot, pushes the text through the smallest matching batched
//! prefill graph, and decodes frames until the EOS head fires, with Mimi decoding on a persistent
//! worker thread (single-frame on frame 0 for minimum TTFA, then dynamically draining queued
//! frames in 1/2/4-frame batches while the flow LM runs ahead on the ANE).

use super::{flow_lm as fl, mimi};
use crate::run::{Array, BoundSession, Buf, Compute, Model};
use crate::weights::Weights;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// fp16 bit pattern for `-1e4` (attention mask for masked-out positions).
const MASK_NEG_F16: u16 = 0xF0E2; // half::f16::from_f32(-1e4).to_bits()
const MASK_ZERO_F16: u16 = 0x0000;

/// Max frames allowed in flight to the Mimi worker so the flow LM can feed 4-frame Mimi batches
/// without letting the queue grow unbounded.
const MAX_IN_FLIGHT: usize = 8;

pub struct Config {
    /// The flow LM's sizes, from the checkpoint's config.
    pub dims: fl::Dims,
    /// Slots of the flow LM's ring KV cache: voice, text and frames must fit.
    pub ctx: usize,
    /// Rows of the batched text prefill graph; a shorter prompt is padded and the padding
    /// masked out of every later step.
    pub prefill_len: usize,
    /// The Mimi decoder's sizes, from the checkpoint's config.
    pub mimi: mimi::Dims,
    /// Mimi's attention window, the reference's `transformer_context`: the positions each query
    /// sees, itself included.
    pub mimi_window: usize,
    pub max_frames: usize,
    pub eos_threshold: f32,
    /// Sampling temperature. The flow sampler wants noise drawn from `N(0, sqrt(temperature))`;
    /// the wrong distribution distorts the voice while leaving it intelligible.
    pub temperature: f32,
    pub seed: u64,
    /// Where the flow LM runs. Mimi is f32 and always runs on the CPU.
    pub flow_unit: Compute,
}

/// How one utterance went.
pub struct Timings {
    /// Frames generated.
    pub frames: usize,
    /// From the start of the text prefill to the first frame's audio being delivered.
    pub ttfa: Duration,
    pub total: Duration,
    pub samples: usize,
    /// Whether `on_frame` asked to stop.
    pub stopped: bool,
}

/// The flow LM's KV cache: stacked `[L, H, ctx, HD]` K and V in IOSurface buffers, in ring
/// order. The graph only reads it and returns each call's rows, which the host writes into slot
/// `written % ctx`. `valid` says which slots hold a real row: padding from the batched prefill
/// occupies slots but must never be attended to.
pub(super) struct Ring {
    pub(super) k: Buf,
    pub(super) v: Buf,
    pub(super) written: usize,
    pub(super) valid: Vec<bool>,
    /// Incremented whenever `valid` is modified outside a single-slot decode step, so a `Flow`
    /// graph knows whether it can update one mask slot incrementally or must resync the full mask.
    epoch: u64,
    outer: usize,
    hd: usize,
}

impl Ring {
    pub(super) fn new(dm: &fl::Dims, ctx: usize) -> Result<Self, String> {
        let shape = [dm.layers, dm.heads, ctx, dm.hd()];
        Ok(Ring {
            k: Buf::new(&shape)?,
            v: Buf::new(&shape)?,
            written: 0,
            valid: vec![false; ctx],
            epoch: 1,
            outer: dm.layers * dm.heads,
            hd: dm.hd(),
        })
    }

    pub(super) fn bump_epoch(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
    }

    pub(super) fn restore(&mut self, from: &Ring) {
        let ctx = self.valid.len();
        if from.written > 0 && from.written < ctx && from.valid[from.written..].iter().all(|&v| !v)
        {
            self.k.copy_prefix_rows(&from.k, self.outer, ctx, from.written, self.hd);
            self.v.copy_prefix_rows(&from.v, self.outer, ctx, from.written, self.hd);
        } else {
            self.k.copy_from(&from.k);
            self.v.copy_from(&from.v);
        }
        self.written = from.written;
        self.valid.clone_from(&from.valid);
        self.bump_epoch();
    }
}

/// Precomputed fp16 RoPE cos/sin table for positions `0..max_pos`.
struct RopeTable {
    half: usize,
    cos_f16: Vec<u16>,
    sin_f16: Vec<u16>,
}

impl RopeTable {
    fn new(max_pos: usize, hd: usize) -> Self {
        let half = hd / 2;
        let freqs: Vec<f32> = (0..half).map(|i| 10000f32.powf(i as f32 / half as f32)).collect();
        let mut cos_f16 = vec![0u16; max_pos * half];
        let mut sin_f16 = vec![0u16; max_pos * half];
        for p in 0..max_pos {
            let pos = p as f32;
            let row = p * half;
            for i in 0..half {
                let a = pos / freqs[i];
                cos_f16[row + i] = half::f16::from_f32(a.cos()).to_bits();
                sin_f16[row + i] = half::f16::from_f32(a.sin()).to_bits();
            }
        }
        Self { half, cos_f16, sin_f16 }
    }

    fn write(&self, start: usize, t: usize, cos_arr: &Array, sin_arr: &Array) {
        let half = self.half;
        let end = start + t;
        if end * half <= self.cos_f16.len() && cos_arr.is_fp16() && sin_arr.is_fp16() {
            cos_arr.write_f16(&self.cos_f16[start * half..end * half]);
            sin_arr.write_f16(&self.sin_f16[start * half..end * half]);
        } else {
            let (c, s) = rope(start, t, half * 2);
            cos_arr.write_f32(&c);
            sin_arr.write_f32(&s);
        }
    }
}

/// A flow LM graph for one row count, with its inputs and outputs pre-bound to the live ring.
/// Supports both full graphs (with `noise`, `next_latent`, `eos`) and lean prefill graphs
/// (which omit the unused heads and emit only `k_new` and `v_new`).
pub(super) struct Flow {
    model: Model,
    dm: fl::Dims,
    t: usize,
    ctx: usize,
    session: BoundSession,
    emb: Array,
    cos: Array,
    sin: Array,
    mask: Array,
    noise: Option<Array>,
    next_latent: Option<Array>,
    eos: Option<Array>,
    k_new: Array,
    v_new: Array,
    rope_table: RopeTable,
    synced_epoch: AtomicU64,
}

impl Flow {
    pub(super) fn new(
        model: Model,
        dm: fl::Dims,
        t: usize,
        ctx: usize,
        ring: &Ring,
    ) -> Result<Self, String> {
        debug_assert_eq!(MASK_NEG_F16, half::f16::from_f32(-1e4f32).to_bits());
        let emb = model.alloc_input("emb", &[1, t, dm.d])?;
        let cos = model.alloc_input("cos", &[1, 1, t, dm.hd() / 2])?;
        let sin = model.alloc_input("sin", &[1, 1, t, dm.hd() / 2])?;
        let mask = model.alloc_input("mask", &[1, 1, t, ctx + t])?;
        let noise = model
            .has_input("noise")
            .then(|| model.alloc_input("noise", &[1, dm.ldim]))
            .transpose()?;
        let next_latent = model
            .has_output("next_latent")
            .then(|| model.alloc_output("next_latent", &[1, dm.ldim]))
            .transpose()?;
        let eos =
            model.has_output("eos").then(|| model.alloc_output("eos", &[1, 1])).transpose()?;
        let k_new = model.alloc_output("k_new", &[dm.layers, dm.heads, t, dm.hd()])?;
        let v_new = model.alloc_output("v_new", &[dm.layers, dm.heads, t, dm.hd()])?;

        let mut ins: Vec<(&str, &Array)> =
            vec![("emb", &emb), ("cos", &cos), ("sin", &sin), ("mask", &mask)];
        if let Some(n) = noise.as_ref() {
            ins.push(("noise", n));
        }
        let mut outs: Vec<(&str, &Array)> = vec![("k_new", &k_new), ("v_new", &v_new)];
        if let Some(nl) = next_latent.as_ref() {
            outs.push(("next_latent", nl));
        }
        if let Some(e) = eos.as_ref() {
            outs.push(("eos", e));
        }

        let session = model.bind(&ins, &[("k_all_in", &ring.k), ("v_all_in", &ring.v)], &outs)?;
        let rope_table = RopeTable::new(ctx + t + 16, dm.hd());
        Ok(Flow {
            model,
            dm,
            t,
            ctx,
            session,
            emb,
            cos,
            sin,
            mask,
            noise,
            next_latent,
            eos,
            k_new,
            v_new,
            rope_table,
            synced_epoch: AtomicU64::new(0),
        })
    }

    fn write_mask(&self, valid: &[bool], epoch: u64) {
        let (t, ctx) = (self.t, self.ctx);
        let w = ctx + t;
        if t == 1 && self.synced_epoch.load(Ordering::Relaxed) == epoch {
            // Incremental path: mask was already updated in place by the previous decode step.
            return;
        }
        let wrote = self.mask.with_f16_slice_mut(|m| {
            // Fill row 0 from `valid` + causal position 0, then copy row 0 to all remaining rows
            // and open up the causal lower triangle.
            for (j, &ok) in valid.iter().enumerate() {
                m[j] = if ok { MASK_ZERO_F16 } else { MASK_NEG_F16 };
            }
            m[ctx] = MASK_ZERO_F16;
            for k in 1..t {
                m[ctx + k] = MASK_NEG_F16;
            }
            for q in 1..t {
                m.copy_within(0..w, q * w);
                for k in 1..=q {
                    m[q * w + ctx + k] = MASK_ZERO_F16;
                }
            }
        });
        if !wrote {
            let m = ring_mask(valid, t, ctx);
            self.mask.write_f32(&m);
        }
        self.synced_epoch.store(epoch, Ordering::Relaxed);
    }

    /// One call of `t` rows at rope position `pos`, whose real rows are marked in `rows_valid`.
    /// Writes the rows into the ring and returns `(next_latent, eos)`.
    pub(super) fn step(
        &self,
        ring: &mut Ring,
        pos: usize,
        emb: &[f32],
        noise: &[f32],
        rows_valid: &[bool],
    ) -> Result<(Vec<f32>, f32), String> {
        let (t, ctx) = (self.t, ring.valid.len());
        if ring.written + t > ctx {
            return Err(format!("sequence of {} does not fit ctx {ctx}", ring.written + t));
        }
        let mut out = Vec::with_capacity(self.dm.ldim);
        let eos = self.step_at_into(ring, pos, ring.written, emb, noise, rows_valid, &mut out)?;
        ring.written += t;
        Ok((out, eos))
    }

    /// Like [`Self::step`], reusing `next_out` to avoid per-step allocation.
    pub(super) fn step_into(
        &self,
        ring: &mut Ring,
        pos: usize,
        emb: &[f32],
        noise: &[f32],
        rows_valid: &[bool],
        next_out: &mut Vec<f32>,
    ) -> Result<f32, String> {
        let (t, ctx) = (self.t, ring.valid.len());
        if ring.written + t > ctx {
            return Err(format!("sequence of {} does not fit ctx {ctx}", ring.written + t));
        }
        let eos = self.step_at_into(ring, pos, ring.written, emb, noise, rows_valid, next_out)?;
        ring.written += t;
        Ok(eos)
    }

    /// [`Self::step`] writing its rows from ring slot `slot` on, wrapping at the end, and
    /// leaving `ring.written` alone: for a caller that manages the slots itself.
    pub(super) fn step_at(
        &self,
        ring: &mut Ring,
        pos: usize,
        slot: usize,
        emb: &[f32],
        noise: &[f32],
        rows_valid: &[bool],
    ) -> Result<(Vec<f32>, f32), String> {
        let mut out = Vec::with_capacity(self.dm.ldim);
        let eos = self.step_at_into(ring, pos, slot, emb, noise, rows_valid, &mut out)?;
        Ok((out, eos))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_at_into(
        &self,
        ring: &mut Ring,
        pos: usize,
        slot: usize,
        emb: &[f32],
        noise: &[f32],
        rows_valid: &[bool],
        next_out: &mut Vec<f32>,
    ) -> Result<f32, String> {
        let (t, ctx) = (self.t, ring.valid.len());
        if slot >= ctx || rows_valid.len() != t {
            return Err(format!("slot {slot} of {ctx} with {} rows for {t}", rows_valid.len()));
        }
        self.emb.write_f32(emb);
        self.rope_table.write(pos, t, &self.cos, &self.sin);
        self.write_mask(&ring.valid, ring.epoch);
        if let Some(n) = self.noise.as_ref() {
            n.write_f32(noise);
        }

        self.model.run(&self.session)?;

        let outer = self.dm.layers * self.dm.heads;
        let hd = self.dm.hd();
        if self.k_new.is_fp16() && self.v_new.is_fp16() {
            self.k_new.copy_f16_rows_to_ring(&ring.k, outer, t, hd, slot, ctx, rows_valid);
            self.v_new.copy_f16_rows_to_ring(&ring.v, outer, t, hd, slot, ctx, rows_valid);
        } else {
            let mut k = Vec::new();
            let mut v = Vec::new();
            self.k_new.read_f32_into(&mut k);
            self.v_new.read_f32_into(&mut v);
            ring_write(&self.dm, &ring.k, &k, slot, t, ctx);
            ring_write(&self.dm, &ring.v, &v, slot, t, ctx);
        }

        for (r, &ok) in rows_valid.iter().enumerate() {
            ring.valid[(slot + r) % ctx] = ok;
        }
        if t == 1 && self.mask.is_fp16() {
            // Update just the single written slot in our bound mask buffer, avoiding a full
            // `ctx`-wide rewrite on the next decode step.
            self.mask.set_f16(slot, if rows_valid[0] { MASK_ZERO_F16 } else { MASK_NEG_F16 });
        } else {
            ring.bump_epoch();
        }

        if let Some(nl) = self.next_latent.as_ref() {
            nl.read_f32_into(next_out);
        }
        let eos = self.eos.as_ref().map(Array::read_first_f32).unwrap_or(0.0);
        Ok(eos)
    }
}

/// Either a borrowed `Model` (for `s2s::Session`) or an owned one (for `MimiWorker`).
enum ModelRef<'a> {
    Borrowed(&'a Model),
    Owned(Model),
}

impl ModelRef<'_> {
    fn get(&self) -> &Model {
        match self {
            ModelRef::Borrowed(m) => m,
            ModelRef::Owned(m) => m,
        }
    }
}

/// One loaded Mimi function (`batch` frames per call) bound to shared ping-pong state arrays.
struct MimiBatchFn<'a> {
    batch: usize,
    model: ModelRef<'a>,
    sess_ab: BoundSession,
    sess_ba: BoundSession,
    latent: Array,
    cos: Array,
    sin: Array,
    mask: Array,
    pcm: Array,
    mask_steady: bool,
}

/// Mimi for one utterance: zero-copy ping-pong sessions over preallocated state arrays, supporting
/// both legacy single-function bundles and multi-function (`step`, `step2`, `step4`) bundles.
pub(super) struct MimiStream<'a> {
    /// Loaded batch functions, sorted descending by `batch` (e.g. `[4, 2, 1]` or `[1]`).
    fns: Vec<MimiBatchFn<'a>>,
    state_a: Vec<Array>,
    #[allow(dead_code)]
    state_b: Vec<Array>,
    parity: usize,
    half_rope: bool,
    freqs: Vec<f32>,
    dims: mimi::Dims,
    window: usize,
    lat_scratch: Vec<f32>,
}

impl<'a> MimiStream<'a> {
    fn from_models(
        models: Vec<(usize, ModelRef<'a>)>,
        dims: &mimi::Dims,
        window: usize,
    ) -> Result<Self, String> {
        let first = models[0].1.get();
        let (half_rope, kv_slots) = inspect_mimi_model(first, dims, window);
        let spec = dims.state_spec(kv_slots);
        let (state_a, state_b) = alloc_mimi_states(first, &spec)?;

        let mut fns = Vec::with_capacity(models.len());
        for (batch, model) in models {
            let (sess_ab, sess_ba, latent, cos, sin, mask, pcm) = bind_mimi_fn(
                model.get(),
                dims,
                window,
                batch,
                half_rope,
                &spec,
                &state_a,
                &state_b,
            )?;
            fns.push(MimiBatchFn {
                batch,
                model,
                sess_ab,
                sess_ba,
                latent,
                cos,
                sin,
                mask,
                pcm,
                mask_steady: false,
            });
        }
        // Largest batch first so selection simply takes the first with `batch <= count`.
        fns.sort_by_key(|f| std::cmp::Reverse(f.batch));
        let max_b = fns.first().map(|f| f.batch).unwrap_or(1);
        let half = dims.hd() / 2;
        let freqs = (0..half).map(|i| 10000f32.powf(i as f32 / half as f32)).collect();
        Ok(MimiStream {
            fns,
            state_a,
            state_b,
            parity: 0,
            half_rope,
            freqs,
            dims: dims.clone(),
            window,
            lat_scratch: Vec::with_capacity(max_b * dims.ldim),
        })
    }

    /// Borrowed single-frame stream (for `s2s::Session`).
    pub(super) fn new(model: &'a Model, dims: &mimi::Dims, window: usize) -> Result<Self, String> {
        Self::from_models(vec![(1, ModelRef::Borrowed(model))], dims, window)
    }

    /// Multi-function owned stream (for `Phonon`'s persistent `MimiWorker`), loading `step` plus
    /// any available `step2` / `step4` functions that share the same ping-pong state buffers.
    fn new_multi(dir: &Path, dims: &mimi::Dims, window: usize) -> Result<Self, String> {
        let pkg_name = dims.package_name(window);
        // Load default function (`step` on multi-function packages, `main` on legacy packages).
        let step_model = load(dir, &pkg_name, Compute::CpuOnly, None)?;
        let (_, kv_slots) = inspect_mimi_model(&step_model, dims, window);
        let mut models = vec![(1, ModelRef::Owned(step_model))];
        // Probe batched functions (`step2`, `step4`) when `kv_slots == window` (shared layout).
        if kv_slots == window {
            for &b in mimi::BATCH_SIZES {
                let fname = mimi::batch_fn_name(b);
                if let Ok(m) = load(dir, &pkg_name, Compute::CpuOnly, Some(&fname)) {
                    models.push((b, ModelRef::Owned(m)));
                }
            }
        }
        Self::from_models(models, dims, window)
    }

    pub(super) fn max_batch(&self) -> usize {
        self.fns.first().map(|f| f.batch).unwrap_or(1)
    }

    pub(super) fn reset(&mut self) {
        for a in &self.state_a {
            a.zero();
        }
        self.parity = 0;
        for f in &mut self.fns {
            f.mask_steady = false;
        }
    }

    /// Warm up every loaded batch function once at load time so first-utterance TTFA and
    /// throughput never pay CoreML's cold-start penalty.
    fn warmup_all(&mut self) -> Result<(), String> {
        let ldim = self.dims.ldim;
        for idx in 0..self.fns.len() {
            self.reset();
            let zeros = vec![0f32; self.fns[idx].batch * ldim];
            self.run_fn(idx, 0, &zeros)?;
        }
        self.reset();
        Ok(())
    }

    /// Frame `i`: single latent in, one frame of PCM out.
    pub(super) fn decode(&mut self, i: usize, latent: &[f32]) -> Result<Vec<f32>, String> {
        let idx =
            self.fns.iter().position(|f| f.batch == 1).ok_or("mimi has no batch=1 function")?;
        self.run_fn(idx, i, latent)
    }

    /// Decode `latents.len()` consecutive frames starting at frame index `start_idx`, using the
    /// largest available batch function (`step4` / `step2` / `step`). Returns `(consumed, pcm)`.
    fn decode_queued(
        &mut self,
        start_idx: usize,
        latents: &[Vec<f32>],
    ) -> Result<(usize, Vec<f32>), String> {
        let count = latents.len();
        let idx = self.fns.iter().position(|f| f.batch <= count).unwrap_or(self.fns.len() - 1);
        let chosen = self.fns[idx].batch;
        if chosen == 1 {
            return Ok((1, self.run_fn(idx, start_idx, &latents[0])?));
        }
        self.lat_scratch.clear();
        for l in &latents[..chosen] {
            self.lat_scratch.extend_from_slice(l);
        }
        let pcm = run_mimi_fn(
            &mut self.fns[idx],
            &mut self.parity,
            &self.freqs,
            self.half_rope,
            &self.dims,
            self.window,
            start_idx,
            &self.lat_scratch,
        )?;
        Ok((chosen, pcm))
    }

    fn run_fn(
        &mut self,
        idx: usize,
        start_idx: usize,
        latents_flat: &[f32],
    ) -> Result<Vec<f32>, String> {
        run_mimi_fn(
            &mut self.fns[idx],
            &mut self.parity,
            &self.freqs,
            self.half_rope,
            &self.dims,
            self.window,
            start_idx,
            latents_flat,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn run_mimi_fn(
    f: &mut MimiBatchFn<'_>,
    parity: &mut usize,
    freqs: &[f32],
    half_rope: bool,
    dims: &mimi::Dims,
    window: usize,
    start_idx: usize,
    latents_flat: &[f32],
) -> Result<Vec<f32>, String> {
    let steps = f.batch * dims.steps;
    let ctx = window + steps;
    let start_pos = start_idx * dims.steps;

    f.latent.write_f32(latents_flat);
    write_mimi_rope_arrays(freqs, steps, start_pos, half_rope, &f.cos, &f.sin);
    if !f.mask_steady {
        write_mimi_mask_array(steps, ctx, start_pos, window, &f.mask);
        if start_pos >= window {
            f.mask_steady = true;
        }
    }
    let sess = if *parity == 0 { &f.sess_ab } else { &f.sess_ba };
    f.model.get().run(sess)?;
    *parity ^= 1;

    let mut pcm = Vec::with_capacity(f.batch * dims.frame());
    f.pcm.read_f32_into(&mut pcm);
    Ok(pcm)
}

fn inspect_mimi_model(model: &Model, dims: &mimi::Dims, window: usize) -> (bool, usize) {
    let half_rope = model.input_shape("cos").and_then(|s| s.last().copied()) == Some(dims.hd() / 2);
    let kv_slots = model
        .input_shape("k0")
        .and_then(|s| s.get(2).copied())
        .unwrap_or_else(|| dims.cache_len(window));
    (half_rope, kv_slots)
}

fn alloc_mimi_states(
    model: &Model,
    spec: &[(String, Vec<usize>)],
) -> Result<(Vec<Array>, Vec<Array>), String> {
    let mut state_a = Vec::with_capacity(spec.len());
    let mut state_b = Vec::with_capacity(spec.len());
    for (name, sh) in spec {
        let a = model.alloc_input(name, sh)?;
        a.zero();
        let b = model.alloc_output(&format!("{name}_out"), sh)?;
        b.zero();
        state_a.push(a);
        state_b.push(b);
    }
    Ok((state_a, state_b))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn bind_mimi_fn(
    model: &Model,
    dims: &mimi::Dims,
    window: usize,
    batch: usize,
    half_rope: bool,
    spec: &[(String, Vec<usize>)],
    state_a: &[Array],
    state_b: &[Array],
) -> Result<(BoundSession, BoundSession, Array, Array, Array, Array, Array), String> {
    let steps = batch * dims.steps;
    let ctx = window + steps;
    let rope_w = if half_rope { dims.hd() / 2 } else { dims.hd() };
    let latent = model.alloc_input("latent", &[1, batch, dims.ldim])?;
    let cos = model.alloc_input("cos", &[1, 1, steps, rope_w])?;
    let sin = model.alloc_input("sin", &[1, 1, steps, rope_w])?;
    let mask = model.alloc_input("mask", &[1, 1, steps, ctx])?;
    let pcm = model.alloc_output("pcm", &[1, 1, batch * dims.frame()])?;

    let out_names: Vec<String> = spec.iter().map(|(name, _)| format!("{name}_out")).collect();
    let bind_dir = |in_st: &[Array], out_st: &[Array]| -> Result<BoundSession, String> {
        let mut ins: Vec<(&str, &Array)> =
            vec![("latent", &latent), ("cos", &cos), ("sin", &sin), ("mask", &mask)];
        ins.extend(spec.iter().zip(in_st).map(|((name, _), a)| (name.as_str(), a)));
        let mut outs: Vec<(&str, &Array)> = vec![("pcm", &pcm)];
        outs.extend(out_names.iter().zip(out_st).map(|(name, a)| (name.as_str(), a)));
        model.bind(&ins, &[], &outs)
    };
    let sess_ab = bind_dir(state_a, state_b)?;
    let sess_ba = bind_dir(state_b, state_a)?;
    Ok((sess_ab, sess_ba, latent, cos, sin, mask, pcm))
}

enum MimiCmd {
    Reset(QoS),
    Decode(usize, Vec<f32>),
    /// Decode any accumulated frames (< max_batch) at the end of an utterance.
    Flush,
    /// Drop any unstarted accumulated frames when the caller stopped early.
    Cancel,
    Shutdown,
}

/// Persistent worker thread owning a preallocated multi-function `MimiStream`, so utterances never
/// pay for Objective-C session allocation or OS thread creation on the TTFA path. Frame 0 decodes
/// immediately as `step` (1 frame) for minimum TTFA; subsequent frames accumulate to `max_batch`
/// (`step4`) so Mimi's 41 MB f32 weights are amortized over 4 frames while running in parallel
/// with the flow LM on the ANE.
struct MimiWorker {
    cmd_tx: Option<mpsc::Sender<MimiCmd>>,
    pcm_rx: mpsc::Receiver<Result<(usize, Vec<f32>), String>>,
    ready_rx: Option<mpsc::Receiver<Result<(), String>>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl MimiWorker {
    /// Start loading and warming up Mimi asynchronously; call [`Self::wait_ready`] before using.
    fn spawn(dir: &Path, dims: mimi::Dims, window: usize) -> Result<Self, String> {
        let dir = dir.to_path_buf();
        let (cmd_tx, cmd_rx) = mpsc::channel::<MimiCmd>();
        let (pcm_tx, pcm_rx) = mpsc::channel::<Result<(usize, Vec<f32>), String>>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);
        let handle = std::thread::Builder::new()
            .name("mimi".into())
            .spawn(move || {
                let mut stream =
                    match MimiStream::new_multi(&dir, &dims, window).and_then(|mut s| {
                        s.warmup_all()?;
                        Ok(s)
                    }) {
                        Ok(s) => {
                            let _ = ready_tx.send(Ok(()));
                            s
                        }
                        Err(e) => {
                            let _ = ready_tx.send(Err(e));
                            return;
                        }
                    };
                let max_batch = stream.max_batch();
                let mut pending_idx: Vec<usize> = Vec::with_capacity(max_batch);
                let mut pending_lat: Vec<Vec<f32>> = Vec::with_capacity(max_batch);

                let flush_pending = |stream: &mut MimiStream<'_>,
                                     p_idx: &mut Vec<usize>,
                                     p_lat: &mut Vec<Vec<f32>>|
                 -> bool {
                    while !p_lat.is_empty() {
                        let start_i = p_idx[0];
                        match stream.decode_queued(start_i, p_lat) {
                            Ok((consumed, pcm)) => {
                                p_idx.drain(..consumed);
                                p_lat.drain(..consumed);
                                if pcm_tx.send(Ok((consumed, pcm))).is_err() {
                                    return false;
                                }
                            }
                            Err(e) => {
                                p_idx.clear();
                                p_lat.clear();
                                let _ = pcm_tx.send(Err(e));
                                return true;
                            }
                        }
                    }
                    true
                };

                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        MimiCmd::Reset(qos) => {
                            qos.apply();
                            stream.reset();
                            pending_idx.clear();
                            pending_lat.clear();
                        }
                        MimiCmd::Shutdown => break,
                        MimiCmd::Cancel => {
                            let dropped = pending_lat.len();
                            pending_idx.clear();
                            pending_lat.clear();
                            if dropped > 0 && pcm_tx.send(Ok((dropped, Vec::new()))).is_err() {
                                break;
                            }
                        }
                        MimiCmd::Flush => {
                            if !flush_pending(&mut stream, &mut pending_idx, &mut pending_lat) {
                                break;
                            }
                        }
                        MimiCmd::Decode(idx, lat) => {
                            pending_idx.push(idx);
                            pending_lat.push(lat);
                            // Frame 0 always decodes immediately as batch=1 for minimum TTFA.
                            // Subsequent frames wait until `max_batch` (4) are ready or `Flush`
                            // arrives, keeping Mimi in its fastest 4-frame steady state.
                            if (idx == 0 || pending_lat.len() >= max_batch)
                                && !flush_pending(&mut stream, &mut pending_idx, &mut pending_lat)
                            {
                                break;
                            }
                        }
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Self { cmd_tx: Some(cmd_tx), pcm_rx, ready_rx: Some(ready_rx), handle: Some(handle) })
    }

    fn wait_ready(&mut self) -> Result<(), String> {
        if let Some(rx) = self.ready_rx.take() {
            rx.recv().map_err(|_| "mimi worker failed to start".to_string())??;
        }
        Ok(())
    }

    fn send(&self, cmd: MimiCmd) -> Result<(), String> {
        self.cmd_tx
            .as_ref()
            .ok_or("mimi worker shut down")?
            .send(cmd)
            .map_err(|_| "mimi worker died".to_string())
    }
}

impl Drop for MimiWorker {
    fn drop(&mut self) {
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(MimiCmd::Shutdown);
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub struct Phonon {
    decode: Flow,
    /// Prefill graphs sorted ascending by `t` (e.g. `[32, 64, 200]` or `[200]`).
    prefills: Vec<Flow>,
    mimi_worker: MimiWorker,
    ring: Ring,
    /// The ring just after voice conditioning, restored at the start of every utterance.
    voice_ring: Option<Ring>,
    /// `input_linear` weight, applied on the host so the graph always takes an embedding.
    il: Vec<f32>,
    /// What the flow LM adds to every frame's input: the checkpoint's conditioners summed, as
    /// the bundle was exported with them.
    conditions: Vec<f32>,
    bos: Vec<f32>,
    text_emb: Vec<f32>,
    voice: Voice,
    cfg: Config,
    /// Reusable scratch buffers to avoid per-utterance / per-frame heap allocations.
    temb_buf: Vec<f32>,
    emb_buf: Vec<f32>,
    noise_buf: Vec<f32>,
}

/// A speaker, as the exporter writes it into the bundle.
pub struct Voice {
    /// The voice prompt, `len` positions of `D`.
    pub emb: Vec<f32>,
    pub len: usize,
    /// What the flow LM adds to every frame's input for this voice, `D` wide, when the voice
    /// carries its own in place of the bundle's: those baked into the checkpoint do.
    pub conditions: Option<Vec<f32>>,
}

/// rope cos/sin for `n` positions from `start`, half width: the graph rotates the first `HD/2`
/// channels against the second half.
pub(super) fn rope(start: usize, n: usize, hd: usize) -> (Vec<f32>, Vec<f32>) {
    let half = hd / 2;
    let (mut c, mut s) = (vec![0f32; n * half], vec![0f32; n * half]);
    for t in 0..n {
        let pos = (start + t) as f32;
        for i in 0..half {
            let a = pos / 10000f32.powf(i as f32 / half as f32);
            c[t * half + i] = a.cos();
            s[t * half + i] = a.sin();
        }
    }
    (c, s)
}

fn write_mimi_rope_arrays(
    freqs: &[f32],
    steps: usize,
    start_pos: usize,
    half_rope: bool,
    cos_arr: &Array,
    sin_arr: &Array,
) {
    let fill = |cos: &mut [f32], sin: &mut [f32]| {
        let half = freqs.len();
        if half_rope {
            for t in 0..steps {
                let pos = (start_pos + t) as f32;
                let row = t * half;
                for (i, &freq) in freqs.iter().enumerate() {
                    let a = pos / freq;
                    cos[row + i] = a.cos();
                    sin[row + i] = a.sin();
                }
            }
        } else {
            let hd = half * 2;
            for t in 0..steps {
                let pos = (start_pos + t) as f32;
                let row = t * hd;
                for (i, &freq) in freqs.iter().enumerate() {
                    let a = pos / freq;
                    let (co, si) = (a.cos(), a.sin());
                    cos[row + 2 * i] = co;
                    cos[row + 2 * i + 1] = co;
                    sin[row + 2 * i] = si;
                    sin[row + 2 * i + 1] = si;
                }
            }
        }
    };
    let mut wrote = false;
    cos_arr.with_f32_slice_mut(|c| {
        wrote = sin_arr.with_f32_slice_mut(|s| fill(c, s));
    });
    if !wrote {
        let w = if half_rope { freqs.len() } else { freqs.len() * 2 };
        let mut c = vec![0f32; steps * w];
        let mut s = vec![0f32; steps * w];
        fill(&mut c, &mut s);
        cos_arr.write_f32(&c);
        sin_arr.write_f32(&s);
    }
}

/// Mask for `t` new rows against the ring, `[t, ctx + t]`: the ring's slots, valid or not, then
/// this call's rows, which attend causally among themselves.
fn ring_mask(valid: &[bool], t: usize, ctx: usize) -> Vec<f32> {
    let w = ctx + t;
    let mut m = vec![-1e4f32; t * w];
    for q in 0..t {
        for (j, ok) in valid.iter().enumerate() {
            if *ok {
                m[q * w + j] = 0.0;
            }
        }
        for k in 0..=q {
            m[q * w + ctx + k] = 0.0;
        }
    }
    m
}

/// Mimi's sliding window, as the reference applies it: the query at absolute position `p` sees
/// positions `p - window + 1 ..= p` and nothing older. The cache holds `window` past positions
/// and this call's `steps` rows, so slot `j` holds position `start - window + j`, and is empty
/// while that is negative.
fn write_mimi_mask(steps: usize, n: usize, start: usize, window: usize, m: &mut [f32]) {
    m.fill(-1e4f32);
    for q in 0..steps {
        for j in q + 1..=window + q {
            if start + j >= window {
                m[q * n + j] = 0.0;
            }
        }
    }
}

fn write_mimi_mask_array(steps: usize, n: usize, start: usize, window: usize, mask_arr: &Array) {
    if !mask_arr.with_f32_slice_mut(|m| write_mimi_mask(steps, n, start, window, m)) {
        let mut m = vec![0f32; steps * n];
        write_mimi_mask(steps, n, start, window, &mut m);
        mask_arr.write_f32(&m);
    }
}

#[cfg(test)]
fn mimi_mask(dm: &mimi::Dims, step: usize, window: usize) -> Vec<f32> {
    let (t, n) = (dm.steps, dm.cache_len(window));
    let mut m = vec![0f32; t * n];
    write_mimi_mask(t, n, step * t, window, &mut m);
    m
}

/// Write one call's rows, `[L, H, t, HD]` as f32, into the ring's slots as fp16.
fn ring_write(dm: &fl::Dims, buf: &Buf, rows: &[f32], written: usize, t: usize, ctx: usize) {
    let (layers, heads, hd) = (dm.layers, dm.heads, dm.hd());
    buf.with_bytes_mut(|p, n| {
        assert!(n >= layers * heads * ctx * hd * 2, "ring buffer is smaller than its shape");
        let dst = p as *mut half::f16;
        for i in 0..layers {
            for h in 0..heads {
                for r in 0..t {
                    let slot = (written + r) % ctx;
                    let src = &rows[((i * heads + h) * t + r) * hd..][..hd];
                    let base = ((i * heads + h) * ctx + slot) * hd;
                    for (k, v) in src.iter().enumerate() {
                        unsafe { *dst.add(base + k) = half::f16::from_f32(*v) };
                    }
                }
            }
        }
    });
}

pub(super) fn load(
    dir: &Path,
    name: &str,
    unit: Compute,
    function: Option<&str>,
) -> Result<Model, String> {
    let package = dir.join(format!("{name}.mlpackage"));
    Model::load(&package, &package.with_extension("mlmodelc"), unit, function)
}

/// The flow LM's step and prefill graphs: functions of one package (including optional shorter
/// prefill buckets `prefill_32`, `prefill_64`), or, in a bundle exported before that, two packages.
fn load_flow_lm(dir: &Path, cfg: &Config) -> Result<(Model, Vec<(usize, Model)>), String> {
    let (ctx, unit) = (cfg.ctx, cfg.flow_unit);
    let name = fl::package_name(ctx);
    if dir.join(format!("{name}.mlpackage")).exists()
        || dir.join(format!("{name}.mlmodelc")).exists()
    {
        let step = load(dir, &name, unit, Some(fl::STEP))?;
        let mut prefills = Vec::new();
        for &bt in fl::PREFILL_BUCKETS {
            if bt < cfg.prefill_len {
                let bname = fl::prefill_bucket_name(bt);
                if let Ok(m) = load(dir, &name, unit, Some(&bname)) {
                    prefills.push((bt, m));
                }
            }
        }
        prefills.push((cfg.prefill_len, load(dir, &name, unit, Some(fl::PREFILL))?));
        prefills.sort_by_key(|(t, _)| *t);
        return Ok((step, prefills));
    }
    let step = load(dir, &fl::legacy_package_name(ctx, 1), unit, None)?;
    let prefill = load(dir, &fl::legacy_package_name(ctx, cfg.prefill_len), unit, None)?;
    Ok((step, vec![(cfg.prefill_len, prefill)]))
}

impl Phonon {
    /// Load the graphs and host tensors from an exported bundle directory, speaking with
    /// `voice`.
    pub fn load(dir: &Path, cfg: Config, voice: Voice) -> Result<Self, String> {
        // Load and warm up Mimi on its worker thread concurrently with FlowLM load + voice
        // conditioning on the calling thread.
        let mimi_worker = MimiWorker::spawn(dir, cfg.mimi.clone(), cfg.mimi_window)?;
        let wt = Weights::open(&dir.join("host.safetensors"))?;
        let dm = cfg.dims;
        let ring = Ring::new(&dm, cfg.ctx)?;
        let (decode_m, prefill_ms) = load_flow_lm(dir, &cfg)?;
        let decode = Flow::new(decode_m, dm, 1, cfg.ctx, &ring)?;
        let mut prefills = Vec::with_capacity(prefill_ms.len());
        for (t, m) in prefill_ms {
            prefills.push(Flow::new(m, dm, t, cfg.ctx, &ring)?);
        }

        // Bundles exported before the conditioners came from the config call it `num_speakers`,
        // the one conditioner they knew.
        let conditions = wt
            .data("flow_lm.conditions")
            .or_else(|_| wt.data("flow_lm.num_speakers"))
            .map_err(|_| "host.safetensors has no `flow_lm.conditions`".to_string())?
            .to_vec();
        if conditions.len() != dm.d {
            let n = conditions.len();
            return Err(format!("the bundle's conditions are {n} wide, the model is {}", dm.d));
        }

        let prefill_len = cfg.prefill_len;
        let mut me = Self {
            decode,
            prefills,
            mimi_worker,
            ring,
            voice_ring: None,
            il: wt.data("flow_lm.input_linear.weight")?.to_vec(),
            conditions,
            bos: wt.data("flow_lm.bos_emb")?.to_vec(),
            text_emb: wt.data("flow_lm.conditioner.embed.weight")?.to_vec(),
            voice: Voice { emb: Vec::new(), len: 0, conditions: None },
            cfg,
            temb_buf: vec![0f32; prefill_len * dm.d],
            emb_buf: vec![0f32; dm.d],
            noise_buf: vec![0f32; dm.ldim],
        };
        me.set_voice(voice)?;
        // CoreML's first prediction on each function is slow, so pay it here rather than in the
        // first utterance. Conditioning has already warmed the decode graph, and `MimiWorker::new`
        // warmed Mimi's functions; the ring is restored before every utterance.
        let zero = vec![0f32; dm.ldim];
        let vlen = me.voice.len;
        for pf in &me.prefills {
            let t = pf.t;
            me.ring.written = vlen;
            pf.step(&mut me.ring, vlen, &vec![0f32; t * dm.d], &zero, &vec![false; t])?;
        }
        me.mimi_worker.wait_ready()?;
        Ok(me)
    }

    /// Sample at `temperature` from the next utterance on.
    pub fn set_temperature(&mut self, temperature: f32) {
        self.cfg.temperature = temperature;
    }

    /// Seed the sampling from the next utterance on.
    pub fn set_seed(&mut self, seed: u64) {
        self.cfg.seed = seed;
    }

    /// Swap the speaker, conditioning on it now (up to about 0.6 s on a phone) so the next
    /// utterance does not pay for it.
    pub fn set_voice(&mut self, voice: Voice) -> Result<(), String> {
        let budget = self.cfg.ctx.saturating_sub(self.cfg.prefill_len + self.cfg.max_frames);
        if voice.len > budget {
            return Err(format!("a {}-position voice does not fit: room for {budget}", voice.len));
        }
        let d = self.cfg.dims.d;
        if voice.emb.len() != voice.len * d {
            let n = voice.emb.len();
            return Err(format!("the voice has {n} values, not {} positions of {d}", voice.len));
        }
        if let Some(c) = voice.conditions.as_ref().filter(|c| c.len() != d) {
            return Err(format!("the voice's conditions are {} wide, the model is {d}", c.len()));
        }
        self.voice = voice;
        self.voice_ring = None;
        self.condition()
    }

    /// Longest prompt the prefill graph takes, in tokens.
    pub fn max_tokens(&self) -> usize {
        self.cfg.prefill_len
    }

    /// Condition on the voice and keep a snapshot of the result.
    fn condition(&mut self) -> Result<(), String> {
        let ring = &mut self.ring;
        ring.k.with_bytes_mut(|p, n| unsafe { std::ptr::write_bytes(p, 0, n) });
        ring.v.with_bytes_mut(|p, n| unsafe { std::ptr::write_bytes(p, 0, n) });
        ring.written = 0;
        ring.valid.fill(false);
        ring.bump_epoch();
        let (d, zero) = (self.cfg.dims.d, vec![0f32; self.cfg.dims.ldim]);
        let mut scratch = Vec::with_capacity(self.cfg.dims.ldim);
        // One position at a time. The prefill graph would take this from ~0.6 s to a few tens
        // of ms on the phone, but batching changes the attention's summation order and with it
        // every later frame, so conditioning stays exact and runs when the voice is set instead.
        for i in 0..self.voice.len {
            let emb = &self.voice.emb[i * d..(i + 1) * d];
            self.decode.step_into(ring, i, emb, &zero, &[true], &mut scratch)?;
        }
        let mut snap = Ring::new(&self.cfg.dims, self.cfg.ctx)?;
        snap.restore(ring);
        self.voice_ring = Some(snap);
        Ok(())
    }

    /// Speak `tokens`, handing each frame's 24 kHz PCM to `on_frame` as soon as it is decoded;
    /// `on_frame` returns false to stop there.
    /// Stops `frames_after_eos` frames after the EOS head fires, or after `max_frames` (capped
    /// at the bundle's budget).
    pub fn generate(
        &mut self,
        tokens: &[u32],
        frames_after_eos: usize,
        max_frames: usize,
        on_frame: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<Timings, String> {
        let prefill = self.prefills.iter().find(|p| p.t >= tokens.len()).ok_or_else(|| {
            format!(
                "{} tokens exceed the prefill graph's {} rows",
                tokens.len(),
                self.cfg.prefill_len
            )
        })?;
        let plen = prefill.t;

        // Reset Mimi's state on the worker thread concurrently with ring restore + text prefill.
        self.mimi_worker.send(MimiCmd::Reset(QoS::current()))?;
        self.ring.restore(self.voice_ring.as_ref().ok_or("no voice: set_voice failed")?);

        let t_start = Instant::now();
        // The text in one call, padded to the chosen bucket's rows; padding is masked from now on.
        let d = self.cfg.dims.d;
        let temb = &mut self.temb_buf[..plen * d];
        for (r, &tok) in tokens.iter().enumerate() {
            let o = tok as usize * d;
            let row = self.text_emb.get(o..o + d).ok_or("token outside the vocabulary")?;
            temb[r * d..(r + 1) * d].copy_from_slice(row);
        }
        temb[tokens.len() * d..].fill(0.0);
        let rows_valid: Vec<bool> = (0..plen).map(|r| r < tokens.len()).collect();
        self.noise_buf.fill(0.0);
        let mut next = Vec::with_capacity(self.cfg.dims.ldim);
        prefill.step_into(
            &mut self.ring,
            self.voice.len,
            temb,
            &self.noise_buf,
            &rows_valid,
            &mut next,
        )?;

        // Same generator and distribution as the reference implementation.
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(self.cfg.seed);
        let distr = rand_distr::Normal::new(0f32, self.cfg.temperature.max(0.0).sqrt())
            .map_err(|e| format!("noise distribution: {e}"))?;

        let conditions = self.voice.conditions.as_ref().unwrap_or(&self.conditions);
        let pos0 = self.voice.len + tokens.len();
        let mut lat = self.bos.clone();
        let (mut frames, mut samples, mut ttfa) = (0usize, 0usize, None);
        let stopped = std::cell::Cell::new(false);
        let mut in_flight = 0usize;
        let frame_len = self.cfg.mimi.frame();

        let mut deliver_batch = |pcm: &[f32]| {
            for chunk in pcm.chunks(frame_len) {
                if !stopped.get() {
                    ttfa.get_or_insert_with(|| t_start.elapsed());
                    samples += chunk.len();
                    stopped.set(!on_frame(chunk));
                }
            }
            !stopped.get()
        };

        let mut countdown: Option<usize> = None;
        let ldim = self.cfg.dims.ldim;
        let limit = max_frames.min(self.cfg.max_frames);
        for i in 0..limit {
            for n in &mut self.noise_buf {
                *n = rng.sample(distr);
            }
            // input_linear + conditions on the host: 32x512, microseconds, and it is what
            // lets one graph serve both prefill and decode.
            self.emb_buf.copy_from_slice(conditions);
            for (o, e) in self.emb_buf.iter_mut().enumerate() {
                let row = &self.il[o * ldim..(o + 1) * ldim];
                *e += row.iter().zip(lat.iter()).map(|(a, b)| a * b).sum::<f32>();
            }
            let eos = match self.decode.step_into(
                &mut self.ring,
                pos0 + i,
                &self.emb_buf,
                &self.noise_buf,
                &[true],
                &mut next,
            ) {
                Ok(e) => e,
                Err(err) => {
                    let _ = self.mimi_worker.send(MimiCmd::Cancel);
                    while in_flight > 0 {
                        match self.mimi_worker.pcm_rx.recv() {
                            Ok(Ok((n, _))) => in_flight = in_flight.saturating_sub(n),
                            _ => break,
                        }
                    }
                    return Err(err);
                }
            };
            self.mimi_worker.send(MimiCmd::Decode(i, next.clone()))?;
            in_flight += 1;

            // On i == 1, wait for frame 0 immediately so TTFA is never delayed behind later steps.
            if i == 1 {
                let (n, pcm) = self.mimi_worker.pcm_rx.recv().map_err(|_| "mimi worker died")??;
                in_flight -= n;
                if !deliver_batch(&pcm) {
                    break;
                }
            } else if i > 1 {
                // Non-blockingly deliver any completed batches; only block if the queue is full.
                while let Ok(r) = self.mimi_worker.pcm_rx.try_recv() {
                    let (n, pcm) = r?;
                    in_flight -= n;
                    if !deliver_batch(&pcm) {
                        break;
                    }
                }
                if stopped.get() {
                    break;
                }
                while in_flight >= MAX_IN_FLIGHT {
                    let (n, pcm) =
                        self.mimi_worker.pcm_rx.recv().map_err(|_| "mimi worker died")??;
                    in_flight -= n;
                    if !deliver_batch(&pcm) {
                        break;
                    }
                }
                if stopped.get() {
                    break;
                }
            }

            frames += 1;
            if eos > self.cfg.eos_threshold && countdown.is_none() {
                countdown = Some(frames_after_eos);
            }
            if let Some(c) = countdown.as_mut() {
                if *c == 0 {
                    break;
                }
                *c -= 1;
            }
            std::mem::swap(&mut lat, &mut next);
        }

        // Flush any accumulated tail frames (or cancel them if the caller asked to stop) and
        // drain everything still in flight so the worker is clean for the next utterance.
        if in_flight > 0 {
            self.mimi_worker.send(if stopped.get() { MimiCmd::Cancel } else { MimiCmd::Flush })?;
        }
        while in_flight > 0 {
            let (n, pcm) = self.mimi_worker.pcm_rx.recv().map_err(|_| "mimi worker died")??;
            in_flight -= n;
            if !pcm.is_empty() {
                deliver_batch(&pcm);
            }
        }

        Ok(Timings {
            frames,
            ttfa: ttfa.unwrap_or_default(),
            total: t_start.elapsed(),
            samples,
            stopped: stopped.get(),
        })
    }
}

/// A thread's quality-of-service class and its relative priority. A new thread starts at the
/// default class whatever its creator's, so a worker the caller waits on must be given the
/// caller's, or the waiting thread is held back behind a lower class (a priority inversion).
#[derive(Clone, Copy)]
struct QoS(libc::qos_class_t, libc::c_int);

impl QoS {
    fn current() -> Self {
        let mut class = libc::qos_class_t::QOS_CLASS_UNSPECIFIED;
        let mut priority = 0;
        // SAFETY: both pointers are to live locals, and `pthread_self` is the calling thread.
        unsafe { libc::pthread_get_qos_class_np(libc::pthread_self(), &mut class, &mut priority) };
        Self(class, priority)
    }

    /// Give the calling thread this class. Best effort: a failure leaves it at the default.
    fn apply(self) {
        if !matches!(self.0, libc::qos_class_t::QOS_CLASS_UNSPECIFIED) {
            // SAFETY: changes only the calling thread's scheduling class.
            let rc = unsafe { libc::pthread_set_qos_class_self_np(self.0, self.1) };
            debug_assert_eq!(rc, 0, "pthread_set_qos_class_self_np failed");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mimi_mask_shows_each_query_the_window_ending_at_itself() {
        let dm = mimi::Dims::default();
        for window in [5, 50, 250] {
            let n = dm.cache_len(window);
            for step in 0..window / dm.steps + 3 {
                let start = step * dm.steps;
                let mask = mimi_mask(&dm, step, window);
                for q in 0..dm.steps {
                    let p = start + q;
                    let seen: Vec<usize> = (0..n)
                        .filter(|&j| mask[q * n + j] == 0.0)
                        .map(|j| start + j - window)
                        .collect();
                    let want: Vec<usize> = (p.saturating_sub(window - 1)..=p).collect();
                    assert_eq!(seen, want, "window {window}, step {step}, query {q}");
                }
            }
        }
    }

    #[test]
    fn a_worker_takes_its_callers_qos() {
        fn class(q: QoS) -> u32 {
            q.0 as u32
        }
        let user_initiated = libc::qos_class_t::QOS_CLASS_USER_INITIATED as u32;
        std::thread::spawn(move || {
            QoS(libc::qos_class_t::QOS_CLASS_USER_INITIATED, 0).apply();
            let caller = QoS::current();
            assert_eq!(class(caller), user_initiated);
            let plain = std::thread::spawn(|| class(QoS::current())).join().unwrap();
            assert_ne!(plain, user_initiated, "a new thread should not inherit the class");
            let worker = std::thread::spawn(move || {
                caller.apply();
                class(QoS::current())
            });
            assert_eq!(worker.join().unwrap(), user_initiated);
        })
        .join()
        .unwrap();
    }
}
