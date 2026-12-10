//! Drive the three CoreML graphs as one TTS pipeline.
//!
//! Voice conditioning runs once per voice and is kept as a snapshot of the KV cache. Each
//! utterance then restores that snapshot, pushes the text through the batched prefill graph,
//! and decodes frames until the EOS head fires, with Mimi decoding frame N on a worker thread
//! while the flow LM runs frame N+1.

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
    noise: Array,
    next_latent: Array,
    eos: Array,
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
        let noise = model.alloc_input("noise", &[1, dm.ldim])?;
        let next_latent = model.alloc_output("next_latent", &[1, dm.ldim])?;
        let eos = model.alloc_output("eos", &[1, 1])?;
        let k_new = model.alloc_output("k_new", &[dm.layers, dm.heads, t, dm.hd()])?;
        let v_new = model.alloc_output("v_new", &[dm.layers, dm.heads, t, dm.hd()])?;

        let session = model.bind(
            &[("emb", &emb), ("cos", &cos), ("sin", &sin), ("mask", &mask), ("noise", &noise)],
            &[("k_all_in", &ring.k), ("v_all_in", &ring.v)],
            &[("next_latent", &next_latent), ("eos", &eos), ("k_new", &k_new), ("v_new", &v_new)],
        )?;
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
        self.noise.write_f32(noise);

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

        self.next_latent.read_f32_into(next_out);
        let eos = self.eos.read_first_f32();
        Ok(eos)
    }
}

enum MimiCmd {
    Reset(QoS),
    Decode(usize, Vec<f32>),
    Shutdown,
}

/// Persistent worker thread owning a preallocated `MimiStream`, so utterances never pay for
/// Objective-C session allocation or OS thread creation on the TTFA path.
struct MimiWorker {
    cmd_tx: Option<mpsc::Sender<MimiCmd>>,
    pcm_rx: mpsc::Receiver<Result<Vec<f32>, String>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl MimiWorker {
    fn new(model: Model, dims: mimi::Dims, window: usize) -> Result<Self, String> {
        let (cmd_tx, cmd_rx) = mpsc::channel::<MimiCmd>();
        let (pcm_tx, pcm_rx) = mpsc::channel::<Result<Vec<f32>, String>>();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(1);
        let handle = std::thread::Builder::new()
            .name("mimi".into())
            .spawn(move || {
                let mut stream = match MimiStream::new_owned(model, &dims, window) {
                    Ok(s) => {
                        let _ = ready_tx.send(Ok(()));
                        s
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        MimiCmd::Reset(qos) => {
                            qos.apply();
                            stream.reset();
                        }
                        MimiCmd::Decode(i, lat) => {
                            let r = stream.decode(i, &lat);
                            if pcm_tx.send(r).is_err() {
                                break;
                            }
                        }
                        MimiCmd::Shutdown => break,
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        ready_rx.recv().map_err(|_| "mimi worker failed to start".to_string())??;
        Ok(Self { cmd_tx: Some(cmd_tx), pcm_rx, handle: Some(handle) })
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
    prefill: Flow,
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

/// Mimi rotates adjacent channel pairs rather than halves, so it needs one entry per channel
/// with each angle repeated across its pair. Writes directly into `cos`/`sin`.
fn write_rope_mimi(freqs: &[f32], steps: usize, step: usize, cos: &mut [f32], sin: &mut [f32]) {
    let half = freqs.len();
    let hd = half * 2;
    let start = step * steps;
    for t in 0..steps {
        let pos = (start + t) as f32;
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
fn write_mimi_mask(steps: usize, n: usize, step: usize, window: usize, m: &mut [f32]) {
    let start = step * steps;
    m.fill(-1e4f32);
    for q in 0..steps {
        for j in q + 1..=window + q {
            if start + j >= window {
                m[q * n + j] = 0.0;
            }
        }
    }
}

#[cfg(test)]
fn mimi_mask(dm: &mimi::Dims, step: usize, window: usize) -> Vec<f32> {
    let (t, n) = (dm.steps, dm.cache_len(window));
    let mut m = vec![0f32; t * n];
    write_mimi_mask(t, n, step, window, &mut m);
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

/// The flow LM's step and prefill graphs: two functions of one package, or, in a bundle exported
/// before that, two packages.
fn load_flow_lm(dir: &Path, cfg: &Config) -> Result<(Model, Model), String> {
    let (ctx, unit) = (cfg.ctx, cfg.flow_unit);
    let name = fl::package_name(ctx);
    if dir.join(format!("{name}.mlpackage")).exists()
        || dir.join(format!("{name}.mlmodelc")).exists()
    {
        let step = load(dir, &name, unit, Some(fl::STEP))?;
        return Ok((step, load(dir, &name, unit, Some(fl::PREFILL))?));
    }
    let step = load(dir, &fl::legacy_package_name(ctx, 1), unit, None)?;
    Ok((step, load(dir, &fl::legacy_package_name(ctx, cfg.prefill_len), unit, None)?))
}

/// Mimi for one utterance: zero-copy ping-pong sessions over preallocated state arrays.
enum MimiModel<'a> {
    Borrowed(&'a Model),
    Owned(Model),
}

impl MimiModel<'_> {
    fn get(&self) -> &Model {
        match self {
            MimiModel::Borrowed(m) => m,
            MimiModel::Owned(m) => m,
        }
    }
}

pub(super) struct MimiStream<'a> {
    model: MimiModel<'a>,
    sess_ab: BoundSession,
    sess_ba: BoundSession,
    latent: Array,
    cos: Array,
    sin: Array,
    mask: Array,
    pcm: Array,
    state_a: Vec<Array>,
    #[allow(dead_code)]
    state_b: Vec<Array>,
    parity: usize,
    mask_steady: bool,
    inv_freq: Vec<f32>,
    dims: mimi::Dims,
    window: usize,
    cache_len: usize,
}

impl<'a> MimiStream<'a> {
    pub(super) fn new(model: &'a Model, dims: &mimi::Dims, window: usize) -> Result<Self, String> {
        Self::build(MimiModel::Borrowed(model), dims, window)
    }

    pub(super) fn new_owned(
        model: Model,
        dims: &mimi::Dims,
        window: usize,
    ) -> Result<Self, String> {
        Self::build(MimiModel::Owned(model), dims, window)
    }

    fn build(model: MimiModel<'a>, dims: &mimi::Dims, window: usize) -> Result<Self, String> {
        let m = model.get();
        let n = dims.cache_len(window);
        let spec = dims.state_spec(n);
        let latent = m.alloc_input("latent", &[1, 1, dims.ldim])?;
        let cos = m.alloc_input("cos", &[1, 1, dims.steps, dims.hd()])?;
        let sin = m.alloc_input("sin", &[1, 1, dims.steps, dims.hd()])?;
        let mask = m.alloc_input("mask", &[1, 1, dims.steps, n])?;
        let pcm = m.alloc_output("pcm", &[1, 1, dims.frame()])?;

        let mut state_a = Vec::with_capacity(spec.len());
        let mut state_b = Vec::with_capacity(spec.len());
        for (name, sh) in &spec {
            let a = m.alloc_input(name, sh)?;
            a.zero();
            let b = m.alloc_output(&format!("{name}_out"), sh)?;
            b.zero();
            state_a.push(a);
            state_b.push(b);
        }

        let out_names: Vec<String> = spec.iter().map(|(name, _)| format!("{name}_out")).collect();
        let bind_dir = |in_st: &[Array], out_st: &[Array]| -> Result<BoundSession, String> {
            let mut ins: Vec<(&str, &Array)> =
                vec![("latent", &latent), ("cos", &cos), ("sin", &sin), ("mask", &mask)];
            ins.extend(spec.iter().zip(in_st).map(|((name, _), a)| (name.as_str(), a)));
            let mut outs: Vec<(&str, &Array)> = vec![("pcm", &pcm)];
            outs.extend(out_names.iter().zip(out_st).map(|(name, a)| (name.as_str(), a)));
            m.bind(&ins, &[], &outs)
        };
        let sess_ab = bind_dir(&state_a, &state_b)?;
        let sess_ba = bind_dir(&state_b, &state_a)?;

        let half = dims.hd() / 2;
        let inv_freq = (0..half).map(|i| 10000f32.powf(i as f32 / half as f32)).collect();
        Ok(MimiStream {
            model,
            sess_ab,
            sess_ba,
            latent,
            cos,
            sin,
            mask,
            pcm,
            state_a,
            state_b,
            parity: 0,
            mask_steady: false,
            inv_freq,
            dims: dims.clone(),
            window,
            cache_len: n,
        })
    }

    pub(super) fn reset(&mut self) {
        for a in &self.state_a {
            a.zero();
        }
        self.parity = 0;
        self.mask_steady = false;
    }

    /// Frame `i`: latent in, one frame of PCM out, streaming state advanced in-place via
    /// ping-pong output backings (zero host state copies).
    pub(super) fn decode(&mut self, i: usize, latent: &[f32]) -> Result<Vec<f32>, String> {
        self.latent.write_f32(latent);
        let mut wrote_rope = false;
        self.cos.with_f32_slice_mut(|c| {
            wrote_rope = self.sin.with_f32_slice_mut(|s| {
                write_rope_mimi(&self.inv_freq, self.dims.steps, i, c, s);
            });
        });
        if !wrote_rope {
            let mut c = vec![0f32; self.dims.steps * self.dims.hd()];
            let mut s = vec![0f32; self.dims.steps * self.dims.hd()];
            write_rope_mimi(&self.inv_freq, self.dims.steps, i, &mut c, &mut s);
            self.cos.write_f32(&c);
            self.sin.write_f32(&s);
        }

        if !self.mask_steady {
            if !self.mask.with_f32_slice_mut(|m| {
                write_mimi_mask(self.dims.steps, self.cache_len, i, self.window, m);
            }) {
                let mut m = vec![0f32; self.dims.steps * self.cache_len];
                write_mimi_mask(self.dims.steps, self.cache_len, i, self.window, &mut m);
                self.mask.write_f32(&m);
            }
            if i * self.dims.steps >= self.window {
                self.mask_steady = true;
            }
        }

        let sess = if self.parity == 0 { &self.sess_ab } else { &self.sess_ba };
        self.model.get().run(sess)?;
        self.parity ^= 1;

        let mut pcm = Vec::with_capacity(self.dims.frame());
        self.pcm.read_f32_into(&mut pcm);
        Ok(pcm)
    }
}

impl Phonon {
    /// Load the graphs and host tensors from an exported bundle directory, speaking with
    /// `voice`.
    pub fn load(dir: &Path, cfg: Config, voice: Voice) -> Result<Self, String> {
        let wt = Weights::open(&dir.join("host.safetensors"))?;
        let dm = cfg.dims;
        let ring = Ring::new(&dm, cfg.ctx)?;
        let (decode, prefill) = load_flow_lm(dir, &cfg)?;
        let decode = Flow::new(decode, dm, 1, cfg.ctx, &ring)?;
        let prefill = Flow::new(prefill, dm, cfg.prefill_len, cfg.ctx, &ring)?;
        let mimi = load(dir, &cfg.mimi.package_name(cfg.mimi_window), Compute::CpuOnly, None)?;
        let mimi_worker = MimiWorker::new(mimi, cfg.mimi.clone(), cfg.mimi_window)?;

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
            prefill,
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
        // CoreML's first prediction on a model is slow (on the CPU, ~160 ms for these two), so
        // pay it here rather than in the first utterance. Conditioning has already warmed the
        // decode graph; the ring is restored from the voice snapshot before every utterance, so
        // what this writes into it is never read.
        let zero = vec![0f32; dm.ldim];
        let (plen, vlen) = (me.cfg.prefill_len, me.voice.len);
        me.prefill.step(&mut me.ring, vlen, &vec![0f32; plen * dm.d], &zero, &vec![false; plen])?;
        me.mimi_worker.send(MimiCmd::Reset(QoS::current()))?;
        me.mimi_worker.send(MimiCmd::Decode(0, zero))?;
        me.mimi_worker.pcm_rx.recv().map_err(|_| "mimi worker died".to_string())??;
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
        let plen = self.cfg.prefill_len;
        if tokens.len() > plen {
            return Err(format!("{} tokens exceed the prefill graph's {plen} rows", tokens.len()));
        }
        // Reset Mimi's state on the worker thread concurrently with ring restore + text prefill.
        self.mimi_worker.send(MimiCmd::Reset(QoS::current()))?;
        self.ring.restore(self.voice_ring.as_ref().ok_or("no voice: set_voice failed")?);

        let t_start = Instant::now();
        // The text in one call, padded to the graph's rows; the padding is masked from now on.
        let d = self.cfg.dims.d;
        self.temb_buf.resize(plen * d, 0.0);
        for (r, &tok) in tokens.iter().enumerate() {
            let o = tok as usize * d;
            let row = self.text_emb.get(o..o + d).ok_or("token outside the vocabulary")?;
            self.temb_buf[r * d..(r + 1) * d].copy_from_slice(row);
        }
        self.temb_buf[tokens.len() * d..].fill(0.0);
        let rows_valid: Vec<bool> = (0..plen).map(|r| r < tokens.len()).collect();
        self.noise_buf.fill(0.0);
        let mut next = Vec::with_capacity(self.cfg.dims.ldim);
        self.prefill.step_into(
            &mut self.ring,
            self.voice.len,
            &self.temb_buf,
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
        let mut stopped = false;
        let mut in_flight = 0usize;

        let mut deliver = |pcm: Vec<f32>| {
            if !stopped {
                ttfa.get_or_insert_with(|| t_start.elapsed());
                samples += pcm.len();
                stopped = !on_frame(&pcm);
            }
            !stopped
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
                    while in_flight > 0 {
                        let _ = self.mimi_worker.pcm_rx.recv();
                        in_flight -= 1;
                    }
                    return Err(err);
                }
            };
            self.mimi_worker.send(MimiCmd::Decode(i, next.clone()))?;
            in_flight += 1;
            // Stay one frame ahead: collect frame i-1 so the queue cannot run away.
            if i > 0 {
                let pcm = self.mimi_worker.pcm_rx.recv().map_err(|_| "mimi worker died")??;
                in_flight -= 1;
                if !deliver(pcm) {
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

        // Drain any frames still in flight so the worker is clean for the next utterance.
        while in_flight > 0 {
            let pcm = self.mimi_worker.pcm_rx.recv().map_err(|_| "mimi worker died")??;
            in_flight -= 1;
            deliver(pcm);
        }

        Ok(Timings {
            frames,
            ttfa: ttfa.unwrap_or_default(),
            total: t_start.elapsed(),
            samples,
            stopped,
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
