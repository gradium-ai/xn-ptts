// The Mimi decoder on the GPU: latents to 24 kHz PCM in chunks of C frames (1, 2, 4 or 8),
// each chunk one fixed dispatch list. See engine.js for where it sits.
//
//   codecIn   the latent denormalization, the quantizer's projection and the depthwise upsample
//             to 200 Hz (16 rows per frame), 512 channels, into the transformer's residual rows,
//             or, for a narrower transformer, into rows its input projection (one more GEMM)
//             takes to its width. The upsample's overlap needs only the previous frame's
//             latent, which is still in the latents buffer, so it keeps no state.
//   layers    of the windowed attention transformer with layer scale: LayerNorm, GEMMs, RoPE
//             and an f32 ring of keys and values at the absolute 200 Hz position.
//   SEANet    every convolution is a GEMM whose A rows are read straight from a stage buffer:
//             a stage holds `ctx` rows of left context then the chunk's rows, so output row m of
//             a k-tap convolution reads the k * cin contiguous floats from input row m. A
//             transposed convolution with stride s and kernel 2s is s GEMMs (one per output
//             phase) over the row pairs [t - 1, t]. ELU is applied as A is loaded, so the stages
//             hold pre-activation values, which the residual adds need.
//   shift     each stage's last `ctx` rows move to its front for the next chunk.
//
// Widths come from the config (support.js lists the shapes): the transformer's D, and the
// SEANet's from its filters, 8 n_filters after the first convolution, halving at each upsample.
//
// The chunk's first frame is `st.cpos`, which the host writes before the submit. Every kernel
// but the shift skips rows beyond the last latent the LM actually wrote.
// All convolutions are causal. A partial chunk is terminal, so no later
// chunk needs its shifted context before reset.

import * as K from './kernels.js';
import { encode } from './dispatch.js';

export const CHUNKS = [1, 2, 4, 8];
const C_MAX = 8;
/** Samples per 80 ms frame. */
export const FRAME = 1920;
/** Samples the start of each chunk fades in over: 20 ms, as `ptts::plan::FadeIn`. */
export const FADE_IN = 480;
/** Channels of the upsampled latents (`mimi.dimension`). */
const DIN = 512;
const RING = K.CODEC_RING;

export class GpuCodec {
  /**
   * @param {import('./lm.js').GpuLM} lm the LM, whose device, weights, state and latents it shares
   * @param {object} cw `buildWeights(...).codec`
   * @param {{ subgroups: boolean, mimi: object }} o `mimi` is the config's section, already
   *   checked by support.js.
   */
  constructor(lm, cw, { subgroups, mimi }) {
    this.lm = lm;
    this.cw = cw;
    this.subgroups = subgroups;
    const { device } = lm;
    /** The transformer's width, heads and feed-forward width; the SEANet's filters. */
    const D = this.D = mimi.transformer_d_model;
    this.heads = mimi.transformer_num_heads;
    this.FF_DIM = mimi.transformer_dim_feedforward;
    const nf = this.nf = mimi.n_filters;
    this.k0 = mimi.kernel_size;
    this.kRes = mimi.residual_kernel_size;
    this.kLast = mimi.last_kernel_size;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const T = 16 * C_MAX;
    const stage = (name, ctx, rate, ch) => ({ name, ctx, rate, ch, buf: device.createBuffer({ size: (ctx + rate * T) * ch * 4, usage, label: name }) });
    // The stages that keep left context, in the shift kernel's binding order, then the rest.
    // A k-tap convolution reads k - 1 rows of context, a transposed one the previous row.
    this.tr = stage('tr', this.k0 - 1, 1, D);
    this.s0 = stage('s0', 1, 1, 8 * nf);
    this.s1 = stage('s1', this.kRes - 1, 6, 4 * nf);
    this.s1r = stage('s1r', 1, 6, 4 * nf);
    this.s2 = stage('s2', this.kRes - 1, 30, 2 * nf);
    this.s2r = stage('s2r', 1, 30, 2 * nf);
    this.s3 = stage('s3', this.kRes - 1, 120, nf);
    this.s3r = stage('s3r', this.kLast - 1, 120, nf);
    this.ctxStages = [this.tr, this.s0, this.s1, this.s1r, this.s2, this.s2r, this.s3, this.s3r];
    this.s1h = stage('s1h', 0, 6, 2 * nf);
    this.s2h = stage('s2h', 0, 30, nf);
    this.s3h = stage('s3h', 0, 120, nf / 2);
    const f = (n, label) => device.createBuffer({ size: n * 4, usage, label });
    // The upsampled latents, when an input projection takes them to the transformer's width.
    this.UP = cw.inProj ? f(T * DIN, 'codec-up') : null;
    this.H = f(T * D, 'codec-h'); this.QKV = f(T * 3 * D, 'codec-qkv'); this.Q = f(T * D, 'codec-q');
    this.ATT = f(T * D, 'codec-att'); this.FF = f(T * this.FF_DIM, 'codec-ff');
    this.KR = f(cw.layers.length * RING * D, 'codec-kring'); this.VR = f(cw.layers.length * RING * D, 'codec-vring');
    this.audio = f(C_MAX * FRAME, 'audio');
  }

  /** Registers one list per chunk size with `b`. */
  addLists(b) {
    const { lm, cw } = this;
    const sg = this.subgroups;
    const L = {
      gemm: b.layout('gemm', ['ro', 'ro', 'rw', 'ro', 'ro']),
      ln: b.layout('ln', ['ro', 'ro', 'rw', 'ro']),
      cin: b.layout('cin', ['ro', 'ro', 'rw', 'ro']),
      rope: b.layout('rope', ['ro', 'rw', 'rw', 'rw', 'ro']),
      attn: b.layout('cattn', ['ro', 'ro', 'ro', 'rw', 'ro']),
      shift: b.layout('shift', this.ctxStages.map(() => 'rw')),
    };
    const { W, st } = lm;
    const dummy = lm.DR;
    const pickTile = (M, N, K, phases = 1) => {
      if (N <= 4) return 'thin';
      if (N <= 32 || K === 32) return '32x32';
      if (M <= 16) return '16x16';
      if (M >= 256 && N >= 64 && phases > 1) return '64x64';
      return '32x32';
    };
    const g = (o) => b.pipe(`codec-gemm-${JSON.stringify(o)}`, L.gemm, K.gemm({ gate: true, wmode: o.N === 1 ? 'f16' : 'f16x4', ...o }));
    const { D, FF_DIM: FFD, nf } = this;
    const pLN = b.pipe('codec-ln', L.ln, K.layerNorm({ sg, gate: true, D }));
    const pIN = b.pipe('codec-in', L.cin, K.codecIn());
    const pROPE = b.pipe('codec-rope', L.rope, K.ringRope({ D }));
    const pATT = b.pipe('codec-attn', L.attn, K.ringAttention({ sg, D }));
    const tiles = (M, N, tile) => {
      const [bm, bn] = K.gemmTileDims(tile);
      return [Math.ceil(N / bn), Math.ceil(M / bm)];
    };
    for (const C of CHUNKS) {
      const T = 16 * C;
      const list = `codec${C}`;
      const addGemm = (M, o, params, bind) => {
        const staged = pickTile(M, o.N, o.K, o.phases ?? 1);
        // Keep the unrolled one-slab kernel. Switching the K=32 residual
        // projection to the direct loop changes PCM bits on Apple WebGPU.
        const direct = lm.o?.apple && !sg && staged === '32x32' && o.K !== 32;
        const tile = direct ? 'direct' : staged;
        const grid = tiles(M, o.N, tile);
        if (o.phases > 1) grid.push(o.phases);
        b.add(list, g({ ...o, tile }), grid, { ...params, rowsPerFrame: M / C }, bind);
      };
      const trX = this.tr.ctx * D; // the residual rows inside the transformer's stage
      const inP = cw.inProj;
      b.add(list, pIN, [Math.ceil(T * DIN / 256)], { M: T, wo: cw.quant.wo, lg: cw.embStd, lb: cw.embMean, bo: cw.up, yb: inP ? 0 : trX }, [lm.LATS, W, inP ? this.UP : this.tr.buf, st]);
      if (inP) {
        const bias = inP.bo !== null;
        addGemm(T, { K: DIN, N: D, bias }, { arow: DIN, wo: inP.wo, ...(bias ? { bo: inP.bo } : {}), yb: trX }, [this.UP, W, this.tr.buf, dummy, st]);
      }
      cw.layers.forEach((Ly, l) => {
        const ko = l * RING * D;
        b.add(list, pLN, [T], { ab: trX, lg: Ly.n1w, lb: Ly.n1b }, [this.tr.buf, W, this.H, st]);
        addGemm(T, { K: D, N: 3 * D }, { arow: D, wo: Ly.qkv.wo }, [this.H, W, this.QKV, dummy, st]);
        b.add(list, pROPE, [T], { M: T, ko }, [this.QKV, this.Q, this.KR, this.VR, st]);
        b.add(list, pATT, [T, this.heads], { ko }, [this.Q, this.KR, this.VR, this.ATT, st]);
        addGemm(T, { K: D, N: D, res: 'ls' }, { arow: D, wo: Ly.out.wo, yb: trX, lso: Ly.ls1 }, [this.ATT, W, this.tr.buf, dummy, st]);
        b.add(list, pLN, [T], { ab: trX, lg: Ly.n2w, lb: Ly.n2b }, [this.tr.buf, W, this.H, st]);
        addGemm(T, { K: D, N: FFD, act: 'gelu' }, { arow: D, wo: Ly.fc1.wo }, [this.H, W, this.FF, dummy, st]);
        addGemm(T, { K: FFD, N: D, res: 'ls' }, { arow: FFD, wo: Ly.fc2.wo, yb: trX, lso: Ly.ls2 }, [this.FF, W, this.tr.buf, dummy, st]);
      });
      const audio = { buf: this.audio, ctx: 0 };
      const conv = (src, dst, cv, { cin, cout, k, elu, eluY = false, res }) => {
        const M = (dst === audio ? src.rate : dst.rate) * T;
        addGemm(M, { K: k * cin, N: cout, eluA: elu, eluY, bias: true, res: res ? 'add' : 'none' },
          { ab: (src.ctx - (k - 1)) * cin, arow: cin, wo: cv.wo, bo: cv.bo, yb: dst.ctx * cout, rb: res ? res.ctx * cout : 0 },
          [src.buf, W, dst.buf, res ? res.buf : dummy, st]);
      };
      const convT = (src, dst, cv, { cin, cout, s, elu = false }) => {
        const M = src.rate * T;
        addGemm(M, { K: 2 * cin, N: cout, phases: s, eluA: elu, bias: true },
          { ab: (src.ctx - 1) * cin, arow: cin, wo: cv.wo, wph: cv.wph, bo: cv.bo, yb: dst.ctx * cout },
          [src.buf, W, dst.buf, dummy, st]);
      };
      const S = cw.seanet;
      const kr = this.kRes;
      // Stages not used as residual skips (s0, s*h, s*r) store post-ELU values directly: since
      // elu(0) == 0, cleared left context stays exact, and downstream k-tap / s-phase convs skip
      // redundant exp() calls (up to 12x fewer ELUs per element).
      conv(this.tr, this.s0, S.init, { cin: D, cout: 8 * nf, k: this.k0, elu: false, eluY: true });
      convT(this.s0, this.s1, S.up[0], { cin: 8 * nf, cout: 4 * nf, s: 6, elu: false });
      conv(this.s1, this.s1h, S.res[0][0], { cin: 4 * nf, cout: 2 * nf, k: kr, elu: true, eluY: true });
      conv(this.s1h, this.s1r, S.res[0][1], { cin: 2 * nf, cout: 4 * nf, k: 1, elu: false, eluY: true, res: this.s1 });
      convT(this.s1r, this.s2, S.up[1], { cin: 4 * nf, cout: 2 * nf, s: 5, elu: false });
      conv(this.s2, this.s2h, S.res[1][0], { cin: 2 * nf, cout: nf, k: kr, elu: true, eluY: true });
      conv(this.s2h, this.s2r, S.res[1][1], { cin: nf, cout: 2 * nf, k: 1, elu: false, eluY: true, res: this.s2 });
      convT(this.s2r, this.s3, S.up[2], { cin: 2 * nf, cout: nf, s: 4, elu: false });
      conv(this.s3, this.s3h, S.res[2][0], { cin: nf, cout: nf / 2, k: kr, elu: true, eluY: true });
      conv(this.s3h, this.s3r, S.res[2][1], { cin: nf / 2, cout: nf, k: 1, elu: false, eluY: true, res: this.s3 });
      conv(this.s3r, audio, S.final, { cin: nf, cout: 1, k: this.kLast, elu: false });
      const pSH = b.pipe(`codec-shift${C}`, L.shift, K.shift(this.ctxStages, T));
      b.add(list, pSH, [Math.ceil(Math.max(...this.ctxStages.map((s) => s.ctx * s.ch)) / 256)], {}, this.ctxStages.map((s) => s.buf));
    }
  }

  setLists(lists) {
    this.lists = Object.fromEntries(CHUNKS.map((C) => [C, lists[`codec${C}`]]));
  }

  /** Before a text's first chunk: no left context (zeros, as the CPU's constant padding). */
  reset(enc) {
    for (const s of this.ctxStages) enc.clearBuffer(s.buf, 0, s.ctx * s.ch * 4);
  }

  /** Records the decode of a C-frame chunk (its first frame is st.cpos, written by the host). */
  encode(pass, C) { encode(pass, this.lists[C]); }

  dispatchesPerChunk(C) { return this.lists[C].length; }
}

/**
 * Fades in the start of a chunk, as `ptts::plan::FadeIn` does: the decoder starts each chunk from
 * a blank state, and the first few milliseconds it decodes from it hold a short burst, a click in
 * the silence before each sentence. `pcm` is the chunk's audio from sample `offset` on.
 * @param {Float32Array} pcm
 * @param {number} offset
 */
export function fadeIn(pcm, offset) {
  for (let i = 0; i < pcm.length && offset + i < FADE_IN; i++) {
    pcm[i] *= 0.5 - 0.5 * Math.cos((Math.PI * (offset + i)) / FADE_IN);
  }
}
