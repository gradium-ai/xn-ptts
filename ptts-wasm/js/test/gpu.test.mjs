// The WebGPU engine's host-side logic, without a browser or a GPU: which checkpoints it takes,
// which reductions it picks, the GGUF reading, the weight conversions and the WGSL generators.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { chooseReductions, seed32, unsupportedConfig, unsupportedWeights } from '../gpu/support.js';
import { GGML, parseGguf, safetensorsOf, tensorBytes } from '../gpu/gguf.js';
import { fromHalf, packCodecMatrix, tensorF32, textTable, toHalf } from '../gpu/weights.js';
import { GpuLM } from '../gpu/lm.js';
import * as K from '../gpu/kernels.js';
import { CHUNKS, FADE_IN, GpuCodec, fadeIn } from '../gpu/codec.js';
import { settleDevice } from '../device.js';

/** The parts of `gradium/phonon-31m-en`'s config.json the engine reads. */
const PHONON_31M = {
  model_id: { sig: '5f0a2aab', epoch: 200, mimi_sig: 'b77c7ffa', mimi_epoch: 150 },
  lsd_decode_steps: 1,
  eos_threshold: 4.0,
  flow_lm: {
    d_model: 512, num_heads: 8, num_layers: 6, dim_feedforward: 2048, max_period: 10000.0, n_bins: 4000,
    lut_dim: 512, flow_dim: 512, flow_depth: 6, ldim: 32, time_rms_norm: 'rms', gelu: 'erf',
  },
  mimi: {
    channels: 1, sample_rate: 24000, frame_rate: 12.5, dimension: 512, quantizer_dimension: 32,
    quantizer_output_dimension: 512, n_filters: 64, n_residual_layers: 1, ratios: [6, 5, 4], kernel_size: 7,
    last_kernel_size: 3, residual_kernel_size: 3, dilation_base: 2, compress: 2, transformer_d_model: 512,
    transformer_num_heads: 8, transformer_num_layers: 2, transformer_layer_scale: 0.01, transformer_context: 250,
    transformer_max_period: 10000.0, transformer_dim_feedforward: 2048, gelu: 'erf',
  },
};
const with_ = (patch) => {
  const c = structuredClone(PHONON_31M);
  patch(c);
  return c;
};

test('the published Phonon checkpoints run on WebGPU', () => {
  assert.equal(unsupportedConfig(PHONON_31M), null);
  // The 40M models differ only in depth.
  assert.equal(unsupportedConfig(with_((c) => { c.flow_lm.num_layers = 9; })), null);
  // The smaller ones: a narrower flow LM and a 192-wide drifting flow head of depth 4.
  for (const d of [256, 384, 512]) {
    const small = with_((c) => {
      Object.assign(c.flow_lm, { d_model: d, num_heads: d / 64, dim_feedforward: 4 * d, lut_dim: d, flow_dim: 192, flow_depth: 4, flow_type: 'drifting' });
    });
    assert.equal(unsupportedConfig(small), null, `d_model ${d}`);
  }
});

/** The small Mimi decoder: a 128-wide, 12-layer transformer behind an input projection, and a
 *  SEANet of 32 filters with a first kernel of 3. */
const smallMimi = (c) => Object.assign(c.mimi, {
  n_filters: 32, kernel_size: 3, transformer_d_model: 128, transformer_num_heads: 2, transformer_num_layers: 12,
  transformer_dim_feedforward: 384, decoder_dimension: 128,
});

test('the small Mimi decoder and a low-rank text table run on WebGPU', () => {
  // The 7m and 14m: drifting heads over 256- and 384-wide LMs.
  for (const d of [256, 384]) {
    const c = with_((c) => {
      Object.assign(c.flow_lm, { d_model: d, num_heads: d / 64, dim_feedforward: 4 * d, lut_dim: d, flow_dim: 192, flow_depth: 4, flow_type: 'drifting' });
      smallMimi(c);
    });
    assert.equal(unsupportedConfig(c), null, `d_model ${d}`);
  }
  // The 5m: an LSD head, a feed-forward of 480 and a 64-wide text table.
  const c = with_((c) => {
    Object.assign(c.flow_lm, { d_model: 256, num_heads: 4, dim_feedforward: 480, lut_dim: 64, flow_dim: 192, flow_depth: 4 });
    smallMimi(c);
  });
  assert.equal(unsupportedConfig(c), null);
});

test('configs the kernels do not cover are refused, naming what is missing', () => {
  const cases = [
    [(c) => { c.lsd_decode_steps = 2; }, /lsd_decode_steps 2/],
    [(c) => { c.flow_lm.flow_type = 'pointwise'; }, /pointwise flow head/],
    [(c) => { c.flow_lm.num_heads = 4; }, /4 attention heads/],
    [(c) => { c.flow_lm.dim_feedforward = 1000; }, /feed-forward width of 1000/],
    [(c) => { c.flow_lm.flow_dim = 200; }, /flow net of width 200/],
    [(c) => { c.flow_lm.flow_dim = 768; }, /flow net of width 768/],
    [(c) => { c.flow_lm.num_kv_heads = 2; }, /grouped-query attention/],
    [(c) => { c.flow_lm.gelu = 'tanh'; }, /flow LM's tanh GELU/],
    // A pocket-tts export: no model_id, so tanh by default, as TTSConfig::default_gelu says.
    [(c) => { delete c.model_id; delete c.flow_lm.gelu; }, /flow LM's tanh GELU/],
    [(c) => { c.mimi.gelu = 'tanh'; }, /Mimi decoder's tanh GELU/],
    [(c) => { c.flow_lm.z_dim = 32; }, /z_proj/],
    [(c) => { c.flow_lm.attn_dim = 256; }, /attn_dim 256/],
    [(c) => { c.flow_lm.d_model = 768; }, /width of 768|width 768/],
    [(c) => { c.flow_lm.lut_dim = 0; }, /text table of width 0/],
    [(c) => { c.prefix_sinks = [['speaker_wavs', {}]]; }, /prefix sinks/],
    [(c) => { c.audio_delay = 2; }, /audio delay/],
    [(c) => { c.voices = [{ name: 'a' }]; }, /baked-in voices/],
    [(c) => { c.mimi.decoder_dimension = 256; }, /Mimi decoder of width 256 behind a 512-wide transformer/],
    [(c) => { smallMimi(c); c.mimi.decoder_dimension = 512; }, /Mimi decoder of width 512 behind a 128-wide transformer/],
    [(c) => { c.mimi.ratios = [8, 6, 5, 4]; }, /Mimi ratios/],
    [(c) => { c.mimi.transformer_d_model = 192; }, /Mimi transformer of width 192/],
    [(c) => { smallMimi(c); c.mimi.transformer_num_heads = 4; }, /4 attention heads of a 128-wide Mimi transformer/],
    [(c) => { smallMimi(c); c.mimi.transformer_dim_feedforward = 400; }, /Mimi feed-forward width of 400/],
    [(c) => { c.mimi.n_filters = 48; }, /SEANet of 48 filters/],
    [(c) => { c.mimi.kernel_size = 5; }, /SEANet first kernel of 5/],
    [(c) => { c.mimi.residual_kernel_size = 5; }, /residual_kernel_size 5/],
    [(c) => { c.mimi.transformer_context = 500; }, /transformer_context 500/],
  ];
  for (const [patch, re] of cases) {
    const why = unsupportedConfig(with_(patch));
    assert.ok(why, `expected a refusal for ${patch}`);
    assert.match(why, re);
    assert.match(why, /^the WebGPU engine does not run /);
  }
  assert.match(unsupportedConfig({}), /no flow_lm or mimi/);
});

test('the transformer linears must be q8_0', () => {
  const tensors = new Map();
  for (let l = 0; l < 6; l++) {
    for (const w of ['self_attn.in_proj', 'self_attn.out_proj', 'linear1', 'linear2']) {
      tensors.set(`flow_lm.transformer.layers.${l}.${w}.weight`, { type: GGML.Q8_0 });
    }
  }
  assert.equal(unsupportedWeights({ tensors }, PHONON_31M), null);
  tensors.set('flow_lm.transformer.layers.3.linear1.weight', { type: 12 }); // q4_K
  assert.match(unsupportedWeights({ tensors }, PHONON_31M), /reads q8_0 weights, and flow_lm.transformer.layers.3.linear1.weight has ggml type 12/);
  tensors.delete('flow_lm.transformer.layers.0.linear2.weight');
  assert.match(unsupportedWeights({ tensors }, PHONON_31M), /no tensor flow_lm.transformer.layers.0.linear2.weight/);
});

test('subgroup kernels only on 32-wide subgroups', () => {
  const adapter = (features, info) => ({ features: new Set(features), info });
  assert.deepEqual(chooseReductions(adapter(['subgroups'], { subgroupMinSize: 32, subgroupMaxSize: 32 })), { subgroups: true, reason: '32-wide subgroups' });
  assert.equal(chooseReductions(adapter([], { subgroupMinSize: 32, subgroupMaxSize: 32 })).subgroups, false);
  // SwiftShader reports 4; AMD can run 32 or 64; Intel 8 to 32; older Chrome says nothing.
  for (const info of [{ subgroupMinSize: 4, subgroupMaxSize: 4 }, { subgroupMinSize: 32, subgroupMaxSize: 64 }, { subgroupMinSize: 8, subgroupMaxSize: 32 }, {}, undefined]) {
    const r = chooseReductions(adapter(['subgroups'], info));
    assert.equal(r.subgroups, false);
    assert.match(r.reason, /wide, not 32/);
  }
});

test('prompt processing stops after the last cache write and advances the position once', (t) => {
  if (!globalThis.GPUBufferUsage) {
    globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4 };
    t.after(() => { delete globalThis.GPUBufferUsage; });
  }
  const layer = { qkv: {}, out: {}, fc1: {}, fc2: {} };
  const flow = { ada: { rows: 4096 }, cond: {}, inproj: {}, blocks: [], final: {} };
  const w = { layers: [layer, layer], flow, top: { inLinear: {} } };
  const lm = new GpuLM({ createBuffer: spec => spec }, w, null, { flowLm: { ...PHONON_31M.flow_lm, num_layers: 2 } });
  const prompt = [];
  lm.addLists({
    layout: name => name,
    pipe: name => name,
    add(list, name) { if (list === 'prompt') prompt.push(name); },
  });
  assert.deepEqual(prompt, [
    'lm-pln', 'lm-pqkv', 'lm-prope', 'lm-pattn', 'lm-pout', 'lm-pln', 'lm-pfc1', 'lm-pfc2',
    'lm-pln', 'lm-pqkv', 'lm-prope', 'lm-padv',
  ]);
});

test('seed32 folds a u64 into the 32 bits the noise hash takes', () => {
  assert.equal(seed32(0n), 0);
  assert.equal(seed32(1n), 1);
  assert.equal(seed32(1n << 32n), 1);
  assert.equal(seed32(4242424242424242n), seed32(4242424242424242n));
  assert.notEqual(seed32(4242424242424242n), seed32(4242424242424243n));
  assert.ok(seed32((1n << 64n) - 1n) >= 0);
});

test('settleDevice: a refusal is an error under webgpu, the CPU with a warning under auto', () => {
  const choice = { device: 'webgpu', reason: 'requested' };
  assert.deepEqual(settleDevice({ requested: 'webgpu', choice, unsupported: null }), choice);
  assert.deepEqual(settleDevice({ requested: 'webgpu', choice, unsupported: 'the WebGPU engine does not run x' }), { error: 'the WebGPU engine does not run x' });
  const auto = { device: 'webgpu', reason: "'auto', and the browser has a WebGPU adapter" };
  assert.deepEqual(settleDevice({ requested: 'auto', choice: auto, unsupported: 'the WebGPU engine does not run x' }), {
    device: 'cpu', reason: 'the WebGPU engine does not run x', warning: 'the WebGPU engine does not run x; generating on the CPU instead',
  });
  const cpu = { device: 'cpu', reason: 'default' };
  assert.equal(settleDevice({ requested: undefined, choice: cpu, unsupported: 'x' }), cpu);
});

/** A GGUF v3 file holding `tensors` ([name, dims (fastest first), type, bytes]). */
function gguf(tensors) {
  const enc = new TextEncoder();
  const parts = [];
  const u32 = (v) => { const b = new Uint8Array(4); new DataView(b.buffer).setUint32(0, v, true); parts.push(b); };
  const u64 = (v) => { const b = new Uint8Array(8); new DataView(b.buffer).setBigUint64(0, BigInt(v), true); parts.push(b); };
  const str = (s) => { const b = enc.encode(s); u64(b.length); parts.push(b); };
  u32(0x46554747); u32(3); u64(tensors.length); u64(1);
  str('general.alignment'); u32(4); u32(32);
  let off = 0;
  const offsets = [];
  for (const [name, dims, type, bytes] of tensors) {
    str(name); u32(dims.length); for (const d of dims) u64(d); u32(type); u64(off);
    offsets.push(off);
    off += Math.ceil(bytes.length / 32) * 32;
  }
  const head = parts.reduce((n, p) => n + p.length, 0);
  const start = Math.ceil(head / 32) * 32;
  const out = new Uint8Array(start + off);
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  tensors.forEach(([, , , bytes], i) => out.set(bytes, start + offsets[i]));
  return out;
}

const bf16 = (values) => {
  const f = new Float32Array(values);
  const u = new Uint32Array(f.buffer);
  return new Uint8Array(Uint16Array.from(u, (x) => x >>> 16).buffer);
};

test('codec weights keep tap order and pack four output channels per vector', () => {
  // Read the words as the shader does, independently of the source tensor layout.
  for (const [dims, phases] of [[[8, 8], 1], [[3, 8, 8], 1], [[6, 8, 4], 3], [[3, 8, 1], 1]]) {
    const up = phases > 1;
    const [k, a, b] = dims.length === 2 ? [1, ...dims] : dims;
    const [cin, cout] = up ? [b, a] : [a, b];
    const K = k * cin / phases;
    const values = Float32Array.from({ length: k * a * b }, (_, i) => (i - 20) / 7);
    for (const [type, bytes] of [
      [GGML.BF16, bf16(values)],
      [GGML.F32, new Uint8Array(values.buffer)],
      [GGML.F16, new Uint8Array(Uint16Array.from(values, toHalf).buffer)],
    ]) {
      const g = parseGguf(gguf([['w', dims, type, bytes]]));
      const src = tensorF32(g, 'w');
      const packed = new Uint16Array(packCodecMatrix(g, 'w', phases).buffer);
      assert.equal(packed.length, src.length);
      for (let ph = 0; ph < phases; ph++) for (let o = 0; o < cout; o++) for (let i = 0; i < K; i++) {
        const c = i % cin;
        const tap = up ? ph + (i < cin ? phases : 0) : Math.floor(i / cin);
        const value = src[(up ? c * cout + o : o * cin + c) * k + tap];
        const row = (o & ~3) + (i & 3);
        const col = (i & ~3) + (o & 3);
        assert.equal(packed[cout === 1 ? i : (ph * cout + row) * K + col], toHalf(value));
      }
    }
  }
});

test('parseGguf reads dims, types and data; tensorF32 widens bf16', () => {
  const w = [1, -2, 0.5, 3.25, 7, -8];
  const g = parseGguf(gguf([
    ['flow_lm.condition_provider.conditioners.num_speakers.embed.weight', [3, 2], GGML.BF16, bf16(w)],
    ['flow_lm.emb_mean', [2], GGML.F32, new Uint8Array(new Float32Array([0.25, -1]).buffer)],
  ]));
  const t = g.tensors.get('flow_lm.condition_provider.conditioners.num_speakers.embed.weight');
  assert.deepEqual(t.dims, [3, 2]);
  assert.equal(t.type, GGML.BF16);
  assert.deepEqual([...tensorF32(g, 'flow_lm.condition_provider.conditioners.num_speakers.embed.weight')], w);
  assert.deepEqual([...tensorF32(g, 'flow_lm.emb_mean')], [0.25, -1]);
  assert.equal(tensorBytes(g, 'flow_lm.emb_mean').length, 8);
  assert.throws(() => parseGguf(new TextEncoder().encode('{"__metadata__":1}')), /not a GGUF file/);
});

test('safetensorsOf hands Rust only the tensors asked for, with row-major shapes', () => {
  const g = parseGguf(gguf([
    ['flow_lm.condition_provider.conditioners.speaker_wavs.output_proj.weight', [2, 3], GGML.BF16, bf16([1, 2, 3, 4, 5, 6])],
    ['flow_lm.condition_provider.conditioners.transcript_in_segment.embed.weight', [2, 2], GGML.BF16, bf16([1, 2, 3, 4])],
    ['flow_lm.transformer.layers.0.linear1.weight', [32, 1], GGML.F32, new Uint8Array(128)],
  ]));
  const prefix = 'flow_lm.condition_provider.conditioners.';
  const st = safetensorsOf(g, [prefix], [`${prefix}transcript_in_segment.`]);
  const n = Number(new DataView(st.buffer).getBigUint64(0, true));
  assert.equal(n % 8, 0);
  const header = JSON.parse(new TextDecoder().decode(st.subarray(8, 8 + n)));
  assert.deepEqual(Object.keys(header), ['flow_lm.condition_provider.conditioners.speaker_wavs.output_proj.weight']);
  const t = header['flow_lm.condition_provider.conditioners.speaker_wavs.output_proj.weight'];
  assert.deepEqual(t, { dtype: 'BF16', shape: [3, 2], data_offsets: [0, 12] });
  assert.equal(st.length, 8 + n + 12);
});

test('a low-rank text table is projected to the model width once, on the host', () => {
  const p = 'flow_lm.condition_provider.conditioners.transcript_in_segment';
  // 3 rows of 2, projected to 4 by W [4][2] (no bias, as the checkpoints have it).
  const embed = [1, 2, 3, 4, -1, 0.5];
  const w = [1, 0, 0, 1, 1, 1, 2, -1];
  const g = parseGguf(gguf([
    [`${p}.embed.weight`, [2, 3], GGML.BF16, bf16(embed)],
    [`${p}.output_proj.weight`, [2, 4], GGML.BF16, bf16(w)],
  ]));
  assert.deepEqual([...textTable(g, 4)], [1, 2, 3, 0, 3, 4, 7, 2, -1, 0.5, -0.5, -2.5]);
  // A table as wide as the model is used as it is.
  const full = parseGguf(gguf([[`${p}.embed.weight`, [2, 3], GGML.BF16, bf16(embed)]]));
  assert.deepEqual([...textTable(full, 2)], embed);
});

test('f16 conversion rounds to nearest and keeps bf16 values exact', () => {
  for (const v of [0, 1, -1, 0.5, 65504, -2.5, 1e-5, 6.1e-5, 3.14159]) {
    const back = fromHalf(toHalf(v));
    assert.ok(Math.abs(back - v) <= Math.abs(v) * 2 ** -11 + 6e-8, `${v} -> ${back}`);
  }
  assert.equal(fromHalf(toHalf(1e6)), Infinity);
  // bf16 values in f16's range keep every mantissa bit: 8 of them against f16's 11.
  const u = new Uint32Array(1);
  const f = new Float32Array(u.buffer);
  for (const bits of [0x3f80, 0xbf81, 0x3c23, 0x4120, 0x38d1]) {
    u[0] = bits << 16;
    assert.equal(fromHalf(toHalf(f[0])), f[0]);
  }
});

test('every kernel generates for both reduction styles', () => {
  for (const sg of [true, false]) {
    const shaders = [
      K.gemv({ sg, K: 512, N: 1536, wmode: 'q8', pro: 'ln', affine: true }),
      K.gemv({ sg, K: 512, N: 512, wmode: 'q8', pro: 'combine', res: 'add' }),
      K.gemv({ sg, K: 2048, N: 512, wmode: 'q8', res: 'add' }),
      K.gemv({ sg, K: 512, N: 512, wmode: 'f16', pro: 'ln', modulate: true, bias: true, res: 'gate' }),
      // Rows shorter than a lane round: the narrower LMs and flow nets.
      K.gemv({ sg, K: 256, N: 768, wmode: 'q8', pro: 'ln', affine: true }),
      K.gemv({ sg, K: 384, N: 384, wmode: 'q8', pro: 'combine', res: 'add' }),
      K.gemv({ sg, K: 384, N: 192, wmode: 'f16', pro: 'ln', affine: true, store: true, bias: true, actv: 'silu' }),
      K.gemv({ sg, K: 192, N: 192, wmode: 'f16', pro: 'ln', modulate: true, bias: true, res: 'gate' }),
      K.attention({ sg }),
      K.attention({ sg, D: 384 }),
      K.finish({ sg }),
      K.finish({ sg, D: 384, F: 192, noise: false }),
      K.layerNorm({ sg }),
      K.layerNorm({ sg, D: 256 }),
      K.promptAttention({ sg }),
      K.ringAttention({ sg }),
      K.ringAttention({ sg, D: 128 }),
      K.layerNorm({ sg, gate: true, D: 128 }),
    ];
    for (const s of shaders) {
      assert.equal(s.includes('enable subgroups;'), sg);
      assert.equal(/subgroup(Add|Max)\(/.test(s), sg);
    }
  }
  for (const s of [
    K.gemm({ K: 512, N: 1536, wmode: 'q8', tile: '32x32', rowsFromState: true }),
    K.gemm({ K: 2048, N: 512, wmode: 'q8', tile: '32x16', res: 'addy', rowsFromState: true }),
    K.gemm({ K: 512, N: 512, tile: '16x16', gate: true }),
    K.gemm({ K: 32, N: 64, tile: '32x32', eluY: true, bias: true, res: 'add', gate: true }),
    K.gemm({ K: 1024, N: 256, wmode: 'f16x4', tile: '64x64', phases: 6, eluA: true, bias: true, gate: true }),
    K.gemm({ K: 192, N: 1, tile: 'thin', bias: true, gate: true }),
    // The small Mimi decoder: its input projection, and a 1x1 convolution from 16 channels.
    K.gemm({ K: 512, N: 128, tile: '32x32', gate: true }),
    K.gemm({ K: 16, N: 32, tile: '32x32', eluY: true, bias: true, res: 'add', gate: true }),
    K.inproj(), K.inproj({ F: 192 }), K.codecIn(), K.ringRope(), K.ringRope({ D: 128 }), K.promptRope(), K.promptRope({ D: 384 }), K.promptAdvance(),
  ]) {
    assert.ok(!s.includes('subgroup'));
    // No language extension is required: the int8 unpack uses shifts unless dp4a is opted into.
    assert.ok(!s.includes('requires'));
    assert.ok(!s.includes('unpack4xI8'));
  }
  assert.ok(K.gemv({ sg: true, dp4a: true, K: 512, N: 1536, wmode: 'q8' }).includes('unpack4xI8('));
  assert.ok(K.gemm({ K: 512, N: 1536, wmode: 'q8', dp4a: true, tile: '32x32' }).includes('unpack4xI8('));
  assert.throws(() => K.gemv({ sg: true, K: 48, N: 8, wmode: 'q8' }), /whole number/);
  const tile = { K: 512, N: 512, tile: '16x16', gate: true };
  assert.match(K.gemm({ ...tile, wmode: 'f16x4' }), /let t0 = w0;/);
  assert.match(K.gemm(tile), /let t0 = vec4<f32>/);
  // f16 rows need whole pairs of 16-byte words, q8 rows whole scale groups.
  assert.throws(() => K.gemm({ K: 8, N: 32, tile: '32x32' }), /K = 8 is not a multiple of 16/);
  assert.throws(() => K.gemm({ K: 16, N: 32, wmode: 'q8', tile: '32x32' }), /K = 16 is not a multiple of 32/);
  // Mimi's RoPE runs one invocation per pair of a row; the 512-wide one is unchanged.
  assert.match(K.ringRope({ D: 128 }), /@workgroup_size\(64\)/);
  assert.equal(K.ringRope({ D: 512 }), K.ringRope());
});

test('wide Apple steps without subgroups merge attention once into the idle output buffer', (t) => {
  if (!globalThis.GPUBufferUsage) {
    globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4 };
    t.after(() => { delete globalThis.GPUBufferUsage; });
  }
  const device = { createBuffer: spec => spec };
  const flow = { ada: { rows: 4096 }, cond: {}, inproj: {}, blocks: [], final: {} };
  const layer = { qkv: {}, out: {}, fc1: {}, fc2: {} };
  const w = { layers: [layer], flow, top: { inLinear: {} } };
  for (const [D, apple, subgroups, separate] of [
    [256, true, false, false], [384, true, false, true], [512, true, false, true],
    [512, true, true, false], [512, false, false, false],
  ]) {
    const flowLm = { ...PHONON_31M.flow_lm, d_model: D, num_heads: D / 64 };
    const lm = new GpuLM(device, w, null, { flowLm, apple, subgroups });
    const steps = [];
    lm.addLists({
      layout: name => name,
      pipe: name => name,
      add(list, name, grid, params, buffers) {
        if (list === 'step') steps.push({ name, grid, buffers });
      },
    });
    const out = steps.findIndex(x => x.name === 'lm-out');
    if (separate) {
      assert.equal(steps[out - 2].name, 'lm-attn');
      assert.deepEqual(steps[out - 1], { name: 'lm-merge', grid: [1], buffers: [lm.PART, lm.TOUT, lm.st] });
      assert.equal(steps[out].buffers[0], lm.TOUT);
      const shader = K.mergeAttention(D);
      assert.match(shader, /if \(st\[ST_STOP\]/);
      assert.ok(shader.includes(`e < ${D / 4}u`));
    } else {
      assert.equal(steps[out - 1].name, 'lm-attn');
      assert.equal(steps[out].buffers[4], lm.PART);
    }
  }
});

test('direct packed tiles cover the same grid without staging weights', () => {
  assert.deepEqual(K.gemmTileDims('direct'), K.gemmTileDims('32x32'));
  for (const [N, width] of [[16, 32], [32, 64], [128, 64]]) {
    const options = { K: 128, N, wmode: 'f16x4', gate: true, phases: 4, bias: true };
    const direct = K.gemm({ ...options, tile: 'direct' });
    const staged = K.gemm({ ...options, tile: '32x32' });
    assert.ok(direct.includes(`@workgroup_size(${width})`));
    assert.doesNotMatch(direct, /workgroupBarrier|var<workgroup>/);
    assert.match(direct, /m >= M \|\| n >= N/);
    assert.match(direct, /ldW\(n \+ 3u, k, ph\)/);
    assert.match(direct, /put\(m \+ 24u, ph, n, c3\)/);
    assert.equal(direct.match(/c0 = fma.*;/)[0], staged.match(/c0 = fma.*;/)[0]);
  }
  for (const wmode of ['q8', 'f16']) {
    assert.throws(() => K.gemm({ K: 128, N: 128, wmode, tile: 'direct' }), /packed/);
  }
});

test('partial codec chunks use live input rows at every upsampling rate', (t) => {
  const usage = globalThis.GPUBufferUsage;
  if (!usage) {
    globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4 };
    t.after(() => { delete globalThis.GPUBufferUsage; });
  }
  const lm = { device: { createBuffer: ({ label }) => label } };
  const layer = { qkv: {}, out: {}, fc1: {}, fc2: {} };
  const seanet = { init: {}, up: [{}, {}, {}], res: [[{}, {}], [{}, {}], [{}, {}]], final: {} };
  const cw = { layers: [layer], quant: {}, seanet };
  const codec = new GpuCodec(lm, cw, { subgroups: false, mimi: PHONON_31M.mimi });
  const rates = new Map(CHUNKS.map(c => [`codec${c}`, []]));
  codec.addLists({
    layout: name => name,
    pipe: (_, layout, shader) => {
      if (layout === 'gemm') {
        assert.match(shader, /if \(st\[ST_FRAME\] <= st\[ST_CPOS\]\) \{ return; \}/);
        assert.match(shader, /p\.rowsPerFrame \* \(st\[ST_FRAME\] - st\[ST_CPOS\]\)/);
      }
      return layout;
    },
    add: (list, layout, grid, params) => {
      if (layout === 'gemm') rates.get(list).push(params.rowsPerFrame);
    },
  });
  // A transposed convolution reads the previous rate and emits all phases.
  for (const rows of rates.values()) {
    assert.deepEqual(rows, [16, 16, 16, 16, 16, 16, 96, 96, 96, 480, 480, 480, 1920, 1920, 1920]);
  }
});

test('only Apple without subgroups uses direct Mimi tiles and keeps K=32 staged', (t) => {
  if (!globalThis.GPUBufferUsage) {
    globalThis.GPUBufferUsage = { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4 };
    t.after(() => { delete globalThis.GPUBufferUsage; });
  }
  const device = { createBuffer: ({ label }) => label };
  const seanet = { init: {}, up: [{}, {}, {}], res: [[{}, {}], [{}, {}], [{}, {}]], final: {} };
  const cw = { layers: [], quant: {}, seanet };
  for (const n_filters of [32, 64]) {
    for (const [apple, subgroups] of [[true, false], [true, true], [false, false]]) {
      const mimi = { ...PHONON_31M.mimi, n_filters };
      const codec = new GpuCodec({ device, o: { apple } }, cw, { subgroups, mimi });
      let direct = 0, single = 0;
      codec.addLists({
        layout: name => name,
        pipe(name, layout, shader) {
          if (layout === 'gemm') {
            const { K, tile } = JSON.parse(name.slice('codec-gemm-'.length));
            if (tile === 'direct') direct++;
            if (K === 32) {
              single++;
              assert.equal(tile, '32x32');
            }
          }
          return layout;
        },
        add() {},
      });
      assert.equal(direct > 0, apple && !subgroups);
      assert.equal(single, CHUNKS.length);
    }
  }
});

test('each chunk fades in over its first 20 ms, in any number of pieces, and no further', () => {
  const whole = new Float32Array(FADE_IN + 100).fill(1);
  fadeIn(whole, 0);
  assert.equal(whole[0], 0);
  assert.ok(whole.subarray(0, FADE_IN).every((v, i, a) => i === 0 || a[i - 1] <= v));
  assert.ok(whole[FADE_IN - 1] > 0.99);
  assert.ok(whole.subarray(FADE_IN).every((v) => v === 1));

  const pieces = new Float32Array(FADE_IN + 100).fill(1);
  fadeIn(pieces.subarray(0, 7), 0);
  fadeIn(pieces.subarray(7), 7);
  assert.deepEqual(pieces, whole);
});

