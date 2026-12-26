// The WGSL kernels of the WebGPU engine, as generators: each export returns the source of one
// compute shader for one configuration, with its sizes, flags and epsilons baked in as
// constants. dispatch.js compiles them with entry point `main` and an explicit layout of bind
// group 0: the storage bindings in the order lm.js and codec.js list them, then the uniform
// block `P` (one 256-byte slot per dispatch, fields in `P_FIELDS` order).
//
// Units. The weight blob (weights.js) is read as 16-byte words: `wo` counts 16-byte words, and
// every other blob offset (`so`, `bo`, `lg`, `lb`, `lso`, `finish`'s `sh`) counts u32 words.
// int8 weights are unpacked with shifts and f16 with unpack2x16float, so no optional feature
// but subgroups is ever needed. Activations are f32 throughout; the LM's KV cache holds f16
// pairs, one u32 word per pair of channels.
//
// Reductions. With `sg` (subgroups exactly 32 wide, support.js) a 32-invocation group sums with
// subgroupAdd / subgroupMax, taking `local_invocation_index >> 5` as its subgroup. Without it,
// the same groups exchange through workgroup memory, with a barrier between every write and
// the reads of it, so any subgroup width works.
//
// Workgroup memory on Apple GPUs. A write of one component of a workgroup vector may be done as
// a read-modify-write of the whole vector there, so every workgroup array element here is
// written whole, by one invocation, between two barriers: vec4 tiles are filled one whole vec4
// per invocation, and arrays that invocations fill a word each are declared with scalar
// elements. Storage writes follow the same rule (an f16 pair is packed by one invocation).
//
//   gemv        the LM step's matrix-vector products: each 32-invocation group owns one to four
//               output rows (gemvShape), each invocation streaming 16-byte words of a row
//               (adjacent invocations, adjacent words) against input values it holds in
//               registers. The LayerNorm prologue is computed in registers by every group, so
//               it needs no barrier; the attention merge (`combine`) goes through workgroup
//               memory once.
//   attention   split-KV decode attention: workgroup (split, head) scores up to 256 keys at
//               once, one per invocation, then sums values with each invocation owning 8
//               channels of 8 keys; the partials are merged in the out-projection's prologue.
//               The prompt's attention works the same way; Mimi's, over 256-byte f32 keys,
//               gives each key to 8 invocations instead (attentionBySlice).
//   gemm        tiled matrix products stage A and W in workgroup memory, or read packed
//               rows directly into registers. The final convolution splits K four ways.

/** Word indices of the state buffer `st` (engine.js describes each slot). */
export const ST = { pos: 0, frame: 1, end: 2, stop: 3, seed: 4, scale: 5, after: 6, limit: 7, cpos: 8, rows: 9 };
/** Length of the state buffer in u32 words. */
export const ST_WORDS = 16;
/** The uniform block: one u32 per field, in this order (`a0` holds the bits of an f32). */
export const P_FIELDS = ['wo', 'so', 'bo', 'lg', 'lb', 'sh', 'sc', 'ga', 'xo', 'yo', 'ko', 'a0', 'M', 'ab', 'arow', 'wph', 'yb', 'rb', 'lso', 'rowsPerFrame'];
/** Bytes of the uniform binding. */
export const P_BYTES = P_FIELDS.length * 4;
/** Key ranges one head's decode attention is cut into: it runs on [SPLITS, 8] workgroups. */
export const SPLITS = 4;
/** Floats per (head, split) partial: 64 unnormalized output sums, the running max, the sum of
 *  the weights, and two of padding so that every partial starts on 16 bytes. */
export const PART_STRIDE = 68;
/** Positions in each Mimi layer's key and value rings. */
export const CODEC_RING = 512;

// ---------------------------------------------------------------------------------------------
// WGSL shared by the kernels

const PARAMS = `struct Params {\n  ${P_FIELDS.map((f) => `${f}: u32,`).join(' ')}\n}`;
const STATE = Object.entries(ST).map(([k, v]) => `const ST_${k.toUpperCase()} = ${v}u;`).join('\n');

/**
 * The top of a shader: the enable, the uniform struct, the state slots and the bindings.
 * `binds` lists the storage bindings in layout order as [kind, name, element type]; a null name
 * leaves that binding undeclared. The uniform block follows them.
 */
function header(sg, binds) {
  const out = sg ? ['enable subgroups;'] : [];
  out.push(PARAMS, STATE, '// "No key yet": finite, so that subtracting it never meets an infinity.', 'const SENT = -3.0e38;');
  binds.forEach(([kind, name, type], i) => {
    if (name) out.push(`@group(0) @binding(${i}) var<storage, ${kind === 'ro' ? 'read' : 'read_write'}> ${name}: array<${type}>;`);
  });
  out.push(`@group(0) @binding(${binds.length}) var<uniform> p: Params;`);
  return out.join('\n');
}

// The blob, bound as `W: array<vec4<u32>>`: a word, an f32, four f32 from a 16-byte boundary,
// and the f16 with half index i.
const BLOB = `
fn bw(i: u32) -> u32 { return W[i >> 2u][i & 3u]; }
fn bf(i: u32) -> f32 { return bitcast<f32>(W[i >> 2u][i & 3u]); }
fn bf4(i: u32) -> vec4<f32> { return bitcast<vec4<f32>>(W[i >> 2u]); }
fn bh(i: u32) -> f32 { return unpack2x16float(W[i >> 3u][(i >> 1u) & 3u])[i & 1u]; }`;

// A 16-byte word as weights: its first or last four f16, or four int8 of one u32.
const unpackSrc = (dp4a = false) => `
fn hlo(w: vec4<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }
fn hhi(w: vec4<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.z), unpack2x16float(w.w)); }
${dp4a
  ? 'fn i8q(w: u32) -> vec4<f32> { return vec4<f32>(unpack4xI8(w)); }'
  : `fn i8q(w: u32) -> vec4<f32> {
  let i = bitcast<i32>(w);
  return vec4<f32>(vec4<i32>(i << 24u, i << 16u, i << 8u, i) >> vec4<u32>(24u));
}`}`;
const UNPACK = unpackSrc(false);

// GELU in its exact form: erf from Numerical Recipes' erfcc (fractional error below 1.2e-7).
const GELU = `
fn erfnr(z: f32) -> f32 {
  let a = abs(z);
  let t = 1.0 / (1.0 + 0.5 * a);
  let r = t * exp(-a * a - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806
    + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return select(r - 1.0, 1.0 - r, z >= 0.0);
}
fn gelu(v: f32) -> f32 { return 0.5 * v * (1.0 + erfnr(v * 0.70710678118654752)); }`;

const SILU = `
fn silu(v: f32) -> f32 { return v / (1.0 + exp(min(-v, 80.0))); }`;

const ELU = `
fn elu4(v: vec4<f32>) -> vec4<f32> { return select(exp(min(v, vec4<f32>(0.0))) - 1.0, v, v > vec4<f32>(0.0)); }`;

/** An f32 as a WGSL literal that parses back to the same value. */
const lit = (v) => {
  const s = Math.fround(v).toPrecision(9);
  return /[.e]/.test(s) ? s : `${s}.0`;
};

/**
 * RoPE on interleaved pairs: the 32 inverse frequencies theta^(-t/32), rounded to f32 here, and
 * `rot`, which turns a pair by the f32 angle `a`. The angle is brought into [-pi, pi] against
 * 2 pi split into two f32 (Cody and Waite) so that sin and cos stay accurate at positions in the
 * thousands, whatever the GPU's own range reduction does.
 */
function rope(theta) {
  const th = Number(theta);
  if (!(th > 1)) throw new Error(`RoPE base ${theta} is not a number above 1`);
  const om = Array.from({ length: 32 }, (_, t) => lit(th ** (-t / 32)));
  return `
var<private> OMEGA: array<f32, 32> = array<f32, 32>(${om.join(', ')});
fn rot(x: vec2<f32>, a: f32) -> vec2<f32> {
  let k = round(a * 0.15915494309189535);
  let r = fma(-k, -1.7484556e-7, fma(-k, 6.2831854820251465, a));
  let c = cos(r);
  let s = sin(r);
  return vec2<f32>(x.x * c - x.y * s, x.x * s + x.y * c);
}`;
}

/** Sum over the 32 invocations `lid >> 5` names; every one of them gets the result. */
function groupSum(sg, wg) {
  if (sg) return 'fn gsum(v: f32, lid: u32) -> f32 { return subgroupAdd(v); }';
  return `
var<workgroup> gred: array<f32, ${wg}>;
var<workgroup> gred2: array<f32, ${wg / 4}>;
fn gsum(v: f32, lid: u32) -> f32 {
  gred[lid] = v;
  workgroupBarrier();
  let lane = lid & 31u;
  let g8 = (lid >> 5u) * 8u;
  if (lane < 8u) {
    gred2[g8 + lane] = (gred[lid] + gred[lid + 8u]) + (gred[lid + 16u] + gred[lid + 24u]);
  }
  workgroupBarrier();
  return ((gred2[g8] + gred2[g8 + 1u]) + (gred2[g8 + 2u] + gred2[g8 + 3u]))
       + ((gred2[g8 + 4u] + gred2[g8 + 5u]) + (gred2[g8 + 6u] + gred2[g8 + 7u]));
}`;
}

/**
 * Fused 2-barrier reduction of `rw` (1, 2 or 4) parallel accumulators across each 32-invocation
 * group when `sg = false`, returning `{ decl, lines }`.
 */
function groupVecSum(wg, rw, acc, out) {
  const vt = rw === 1 ? 'f32' : `vec${rw}<f32>`;
  const pack = rw === 1 ? `${acc}0` : `${vt}(${Array.from({ length: rw }, (_, r) => `${acc}${r}`).join(', ')})`;
  const comp = (idx, r) => (rw === 1 ? `rred[${idx}]` : `rred[${idx}].${XYZW[r]}`);
  const lines = [
    `rred[lid] = ${pack};`,
    'workgroupBarrier();',
    'let gb = lid & ~31u;',
    'if (lane < 8u) { rred[lid] = (rred[lid] + rred[lid + 8u]) + (rred[lid + 16u] + rred[lid + 24u]); }',
    'workgroupBarrier();',
    ...Array.from({ length: rw }, (_, r) =>
      `let ${out}${r} = ((${comp('gb', r)} + ${comp('gb + 1u', r)}) + (${comp('gb + 2u', r)} + ${comp('gb + 3u', r)})) + ((${comp('gb + 4u', r)} + ${comp('gb + 5u', r)}) + (${comp('gb + 6u', r)} + ${comp('gb + 7u', r)}));`),
  ];
  return { decl: `var<workgroup> rred: array<${vt}, ${wg}>;`, lines };
}

/**
 * Sum (`op` 'Add') or max ('Max') over a workgroup of `wg` invocations, every one getting the
 * result. Its workgroup memory may be written again after the next barrier.
 */
function workgroupReduce(sg, wg, op, name) {
  const f = op === 'Add' ? (a, b) => `${a} + ${b}` : (a, b) => `max(${a}, ${b})`;
  const groups = wg / 32;
  if (sg) {
    return `
var<workgroup> ${name}m: array<f32, ${groups}>;
fn ${name}(v: f32, lid: u32) -> f32 {
  let s = subgroup${op}(v);
  if ((lid & 31u) == 0u) { ${name}m[lid >> 5u] = s; }
  workgroupBarrier();
  var r = ${name}m[0];
  for (var i = 1u; i < ${groups}u; i++) { r = ${f('r', `${name}m[i]`)}; }
  return r;
}`;
  }
  // 2-barrier balanced reduction: wg -> mid -> 1 (2 barriers instead of 1 + log2(wg)).
  const mid = wg <= 64 ? 8 : 16;
  const stride = wg / mid;
  const tree = (items) => {
    let cur = items;
    while (cur.length > 1) {
      const next = [];
      for (let i = 0; i < cur.length; i += 2) next.push(i + 1 < cur.length ? `(${f(cur[i], cur[i + 1])})` : cur[i]);
      cur = next;
    }
    return cur[0];
  };
  const stage1 = tree(Array.from({ length: stride }, (_, i) => `${name}m[lid + ${i * mid}u]`));
  const stage2 = tree(Array.from({ length: mid }, (_, i) => `${name}m2[${i}u]`));
  return `
var<workgroup> ${name}m: array<f32, ${wg}>;
var<workgroup> ${name}m2: array<f32, ${mid}>;
fn ${name}(v: f32, lid: u32) -> f32 {
  ${name}m[lid] = v;
  workgroupBarrier();
  if (lid < ${mid}u) { ${name}m2[lid] = ${stage1}; }
  workgroupBarrier();
  return ${stage2};
}`;
}

const MAIN = '@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32';
const STOPPED = 'if (st[ST_STOP] != 0u) { return; }';
// A codec row belongs to one of 16 time steps per generated latent.
// The last submit can contain fewer live frames than its dispatch grid.
const PAST_END = 'if (st[ST_CPOS] + (wg.x >> 4u) >= st[ST_FRAME]) { return; }';
const XYZW = ['x', 'y', 'z', 'w'];

// ---------------------------------------------------------------------------------------------
// gemv

/**
 * How a GEMV of N rows is cut, a function of N alone (gemvGroups has only N): `rw` rows per
 * 32-invocation group, `groups` groups per workgroup. Many rows go several to a group, which
 * then loads its input once for all of them; few rows go one to a group so that they still
 * spread over the GPU.
 */
function gemvShape(N) {
  if (N >= 4096 && N % 8 === 0) return { rw: 2, groups: 4 };
  if (N >= 1024 && N % 16 === 0) return { rw: 4, groups: 4 };
  if (N >= 256 && N % 4 === 0) return { rw: 1, groups: 4 };
  return { rw: 1, groups: 1 };
}

/** Workgroups of a GEMV with N output rows (a 1-D grid). */
export function gemvGroups(N) {
  const { rw, groups } = gemvShape(N);
  return Math.ceil(N / (rw * groups));
}

// Quad e is channels 4e .. 4e + 3 of the merged attention, head e / 16.
// Keep the same split order in the standalone and fused projections.
function mergeLoop(K, WG, out) {
  return `for (var e = lid; e < ${K / 4}u; e += ${WG}u) {
    let h = e >> 4u;
    var mx = SENT;
    for (var s = 0u; s < ${SPLITS}u; s++) { mx = max(mx, part[(h * ${SPLITS}u + s) * ${PART_STRIDE / 4}u + 16u].x); }
    var num = vec4<f32>(0.0);
    var den = 0.0;
    for (var s = 0u; s < ${SPLITS}u; s++) {
      let at = (h * ${SPLITS}u + s) * ${PART_STRIDE / 4}u;
      let ml = part[at + 16u];
      let f = exp(ml.x - mx);
      num += f * part[at + (e & 15u)];
      den += f * ml.y;
    }
    ${out}[e] = num / den;
  }`;
}

/** A single workgroup merges all heads for the output projection. */
export function mergeAttention(D) {
  const head = header(false, [
    ['ro', 'part', 'vec4<f32>'],
    ['rw', 'merged', 'vec4<f32>'],
    ['ro', 'st', 'u32'],
  ]);
  return `${head}
@compute @workgroup_size(128)
fn main(${MAIN}) {
  ${STOPPED}
  ${mergeLoop(D, 128, 'merged')}
}
`;
}

/**
 * y = act(W x^ + b), then a residual: one row of the LM step through a q8 or f16 matrix, with
 * the input prologue (as is, LayerNorm with optional affine / adaLN modulation, or the merge of
 * the decode attention's partials) and the epilogue fused.
 *
 * Each 32-invocation group owns `rw` adjacent rows (gemvShape). Lane j takes each row's
 * 16-byte words j, j + 32, ..., so the group reads 512 contiguous bytes per load, and holds the
 * 4 (q8) or 2 (f16) input quads each word multiplies; with a LayerNorm prologue those are
 * exactly the 16 inputs the lane loads, normalizes and modulates, the statistics coming from
 * two group sums. All the weight loads are issued before the prologue.
 */
export function gemv({ sg, dp4a = false, K, N, wmode, pro = 'none', affine = false, modulate = false, store = false, eps = '1e-5', bias = false, actv = 'none', res = 'none' }) {
  const q8 = wmode === 'q8';
  if (!q8 && wmode !== 'f16') throw new Error(`gemv: unknown weight format ${wmode}`);
  const kw = q8 ? 16 : 8; // weights per 16-byte word
  if (!(K > 0) || K % (2 * kw) !== 0) throw new Error(`gemv: a row of ${K} ${wmode} weights is not a whole number of 32-byte pairs of words`);
  if (!['none', 'ln', 'combine'].includes(pro)) throw new Error(`gemv: unknown prologue ${pro}`);
  const { rw: RW, groups } = gemvShape(N);
  const WG = 32 * groups;
  const WPR = K / kw; // words per row
  const WL = Math.ceil(WPR / 32); // words per lane
  const QW = kw / 4; // input quads per word
  // A row of fewer than 32 words per lane round (WPR not a multiple of 32): in the last round
  // the lanes past the row read its last word again (a valid weight) against zero inputs.
  const part = (i) => WPR % 32 !== 0 && i === WL - 1;
  const word = (i) => (part(i) ? `min(lane + ${32 * i}u, ${WPR - 1}u)` : `lane + ${32 * i}u`);
  const ok = (i) => `lane + ${32 * i}u < ${WPR}u`;
  const md = modulate || res === 'gate';
  const head = header(sg, [
    ['ro', pro === 'combine' ? null : 'xin', 'vec4<f32>'],
    ['ro', 'W', 'vec4<u32>'],
    ['rw', 'y', 'f32'],
    ['ro', md ? 'md' : null, 'vec4<f32>'],
    ['ro', pro === 'combine' ? 'part' : null, 'vec4<f32>'],
    ['rw', store ? 'aux' : null, 'vec4<f32>'],
    ['ro', 'st', 'u32'],
  ]);
  const rows = Array.from({ length: RW }, (_, r) => r);
  const b = [STOPPED, 'let lane = lid & 31u;', `let row = (wg.x * ${groups}u + (lid >> 5u)) * ${RW}u;`];
  for (const r of rows) b.push(`let n${r} = min(row + ${r}u, ${N - 1}u);`);
  // Stream K-chunks when pro === 'none' and WL >= 4 (e.g. lm-fc2 K=2048) to avoid holding
  // 64+ input floats and all weight words live in registers simultaneously.
  const streamK = pro === 'none' && WL >= 4;
  if (!streamK) {
    for (const r of rows) for (let i = 0; i < WL; i++) b.push(`let w${r}_${i} = W[p.wo + n${r} * ${WPR}u + ${word(i)}];`);
    if (q8) for (const r of rows) for (let i = 0; i < WL; i++) b.push(`let s${r}_${i} = bh(2u * p.so + n${r} * ${K / 32}u + ((${word(i)}) >> 1u));`);
  }
  for (const r of rows) {
    if (bias) b.push(`let bv${r} = bf(p.bo + n${r});`);
    if (res !== 'none') b.push(`let yv${r} = y[p.yo + n${r}];`);
    if (res === 'gate') b.push(`let gv${r} = md[(p.ga + n${r}) >> 2u][(p.ga + n${r}) & 3u];`);
  }
  // The input quads, x<i>_<h>: quad (lane + 32 i) * QW + h of x^, zero past the row.
  const X = [];
  for (let i = 0; i < WL; i++) for (let h = 0; h < QW; h++) X.push({ v: `x${i}_${h}`, q: `q${i}_${h}`, i });
  const live = (i, e) => (part(i) ? `select(vec4<f32>(0.0), ${e}, ok${i})` : e);
  for (let i = 0; i < WL; i++) if (part(i)) b.push(`let ok${i} = ${ok(i)};`);
  if (!streamK) {
    for (const { q } of X) {
      const [i, h] = q.slice(1).split('_').map(Number);
      b.push(`let ${q} = (lane + ${32 * i}u) * ${QW}u + ${h}u;`);
    }
  }
  // When sg = false and groups > 1 with pro === 'ln', compute LayerNorm once across the whole
  // workgroup (128 threads x 1 vec4 each) into shared memory instead of 4x redundantly.
  const wgLn = !sg && pro === 'ln' && groups === 4 && K === 4 * WG;
  if (pro === 'none') {
    if (!streamK) for (const { v, q, i } of X) b.push(`let ${v} = ${live(i, `xin[(p.xo >> 2u) + ${q}]`)};`);
  } else if (wgLn) {
    b.push(`let rxh = xin[(p.xo >> 2u) + lid];`);
    b.push(`let mean = lnSum(dot(rxh, vec4<f32>(1.0)), lid) / 512.0;`);
    b.push(`let dxh = rxh - mean;`);
    b.push(`let inv = inverseSqrt(lnSum(dot(dxh, dxh), lid) / 512.0 + ${eps});`);
    let e = 'dxh * inv';
    if (affine) e = `${e} * bf4(p.lg + 4u * lid) + bf4(p.lb + 4u * lid)`;
    if (modulate) e = `(${e}) * (1.0 + md[(p.sc >> 2u) + lid]) + md[(p.sh >> 2u) + lid]`;
    b.push(`let xhv = ${e};`);
    b.push('xs[lid] = xhv;');
    if (store) b.push('if (wg.x == 0u) { aux[lid] = xhv; }');
    b.push('workgroupBarrier();');
    for (const { v, q } of X) b.push(`let ${v} = xs[${q}];`);
  } else if (pro === 'ln') {
    for (const { v, q, i } of X) b.push(`let r${v} = ${live(i, `xin[(p.xo >> 2u) + ${q}]`)};`);
    b.push(`let mean = gsum(${X.map(({ v }) => `dot(r${v}, vec4<f32>(1.0))`).join(' + ')}, lid) / ${K}.0;`);
    for (const { v, i } of X) b.push(`let d${v} = ${live(i, `r${v} - mean`)};`);
    b.push(`let inv = inverseSqrt(gsum(${X.map(({ v }) => `dot(d${v}, d${v})`).join(' + ')}, lid) / ${K}.0 + ${eps});`);
    for (const { v, q, i } of X) {
      let e = `d${v} * inv`;
      if (affine) e = `${e} * bf4(p.lg + 4u * ${q}) + bf4(p.lb + 4u * ${q})`;
      if (modulate) e = `(${e}) * (1.0 + md[(p.sc >> 2u) + ${q}]) + md[(p.sh >> 2u) + ${q}]`;
      b.push(`let ${v} = ${live(i, e)};`);
    }
    if (store) b.push(`if (wg.x == 0u && lid < 32u) {\n    ${X.map(({ v, q, i }) => (part(i) ? `if (ok${i}) { aux[${q}] = ${v}; }` : `aux[${q}] = ${v};`)).join('\n    ')}\n  }`);
  } else {
    b.push(mergeLoop(K, WG, 'xs'), 'workgroupBarrier();');
    for (const { v, q, i } of X) b.push(`let ${v} = ${part(i) ? live(i, `xs[min(${q}, ${K / 4 - 1}u)]`) : `xs[${q}]`};`);
  }
  if (streamK) {
    for (const r of rows) b.push(`var acc${r} = 0.0;`);
    for (let i = 0; i < WL; i++) {
      b.push('{');
      for (let h = 0; h < QW; h++) b.push(`  let xi${h} = ${live(i, `xin[(p.xo >> 2u) + (lane + ${32 * i}u) * ${QW}u + ${h}u]`)};`);
      for (const r of rows) {
        b.push(`  let wi${r} = W[p.wo + n${r} * ${WPR}u + ${word(i)}];`);
        if (q8) {
          b.push(`  let si${r} = bh(2u * p.so + n${r} * ${K / 32}u + ((${word(i)}) >> 1u));`);
          b.push(`  acc${r} += si${r} * (${XYZW.map((c, h) => `dot(i8q(wi${r}.${c}), xi${h})`).join(' + ')});`);
        } else {
          b.push(`  acc${r} += dot(hlo(wi${r}), xi0) + dot(hhi(wi${r}), xi1);`);
        }
      }
      b.push('}');
    }
  } else {
    for (const r of rows) {
      const terms = [];
      for (let i = 0; i < WL; i++) {
        if (q8) terms.push(`s${r}_${i} * (${XYZW.map((c, h) => `dot(i8q(w${r}_${i}.${c}), x${i}_${h})`).join(' + ')})`);
        else terms.push(`dot(hlo(w${r}_${i}), x${i}_0) + dot(hhi(w${r}_${i}), x${i}_1)`);
      }
      b.push(`let acc${r} = ${terms.join('\n    + ')};`);
    }
  }
  if (!['none', 'gelu', 'silu'].includes(actv)) throw new Error(`gemv: unknown activation ${actv}`);
  if (!['none', 'add', 'gate'].includes(res)) throw new Error(`gemv: unknown residual ${res}`);
  let extraRedDecl = '';
  if (sg) {
    for (const r of rows) b.push(`let tot${r} = subgroupAdd(acc${r});`);
  } else {
    const red = groupVecSum(WG, RW, 'acc', 'tot');
    extraRedDecl = red.decl;
    b.push(...red.lines);
  }
  const epi = (r) => {
    const e = [`var v = tot${r};`];
    if (bias) e.push(`v += bv${r};`);
    if (actv !== 'none') e.push(`v = ${actv}(v);`);
    if (res === 'add') e.push(`v = yv${r} + v;`);
    else if (res === 'gate') e.push(`v = yv${r} + gv${r} * v;`);
    e.push(`y[p.yo + n${r}] = v;`);
    return `if (lane == ${r}u && row + ${r}u < ${N}u) {\n    ${e.join('\n    ')}\n  }`;
  };
  b.push(...rows.map(epi));
  const needsGsum = pro === 'ln' && !wgLn;
  const needsXs = pro === 'combine' || wgLn;
  return `${head}
${BLOB}
${unpackSrc(dp4a)}
${actv === 'gelu' ? GELU : ''}${actv === 'silu' ? SILU : ''}
${needsGsum ? groupSum(sg, WG) : ''}
${wgLn ? workgroupReduce(false, WG, 'Add', 'lnSum') : ''}
${extraRedDecl}
${needsXs ? `var<workgroup> xs: array<vec4<f32>, ${K / 4}>;` : ''}
@compute @workgroup_size(${WG})
fn main(${MAIN}) {
  ${b.join('\n  ')}
}
`;
}

// ---------------------------------------------------------------------------------------------
// Attention: the LM's decode and prompt attentions and Mimi's ring attention share one body.

/**
 * One query row of one head against the f16 keys [j0, j1) of the LM cache, WG (64) at a time
 * with online softmax. Invocation lid scores key jb + lid (skipping loads when past j1); then
 * invocation (g, c) = (lid >> 3, lid & 7) sums channels 8c .. 8c + 7 of keys jb + g + (WG/8)*t,
 * skipping out-of-range V loads. The WG/8 key groups are summed at the end into `o` (64
 * numerators, invocations 0..63), `mx` and `den` (only needed by lid == 0 if `denOnly0`).
 */
function attentionByKey({ row, q, wg = 64, denOnly0 = false }) {
  const G = wg / 8; // key groups (8 for wg=64)
  const s = [];
  for (let w = 0; w < 8; w++) s.push(`let k${w} = K[kr + ${w}u];`);
  s.push(`sc = ${Array.from({ length: 8 }, (_, w) => `dot(hlo(k${w}), ${q(2 * w)}) + dot(hhi(k${w}), ${q(2 * w + 1)})`).join('\n        + ')};`);
  const acc = [];
  for (let t = 0; t < 8; t++) {
    acc.push(`{
      let jv = jb + g + ${G * t}u;
      if (jv < j1) {
        let pv = ps[g + ${G * t}u];
        let v = V[${row('jv')} + c];
        a0 = fma(vec4<f32>(pv), hlo(v), a0);
        a1 = fma(vec4<f32>(pv), hhi(v), a1);
        ls += pv;
      }
    }`);
  }
  return `
  let g = lid >> 3u;
  let c = lid & 7u;
  var mx = SENT;
  var lt = 0.0;
  var o0 = vec4<f32>(0.0);
  var o1 = vec4<f32>(0.0);
  for (var jb = j0; jb < j1; jb += ${wg}u) {
    let jk = jb + lid;
    let live = jk < j1;
    var sc = SENT;
    if (live) {
      let kr = ${row('jk')};
      ${s.join('\n      ')}
    }
    let mn = max(mx, bmax(sc, lid));
    let al = exp(mx - mn);
    ps[lid] = select(0.0, exp(sc - mn), live);
    workgroupBarrier();
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var ls = 0.0;
    ${acc.join('\n    ')}
    o0 = o0 * al + a0;
    o1 = o1 * al + a1;
    lt = lt * al + ls;
    mx = mn;
    workgroupBarrier();
  }
  red[2u * lid] = o0;
  red[2u * lid + 1u] = o1;
  if (c == 0u) { lsum[g] = lt; }
  workgroupBarrier();
  var o = 0.0;
  var den = 0.0;
  if (lid < 64u) {
    let at = 2u * (lid >> 3u) + ((lid >> 2u) & 1u);
    let comp = lid & 3u;
    for (var gg = 0u; gg < ${G}u; gg++) {
      o += red[16u * gg + at][comp];
    }
    ${denOnly0
      ? `if (lid == 0u) { for (var gg = 0u; gg < ${G}u; gg++) { den += lsum[gg]; } }`
      : `for (var gg = 0u; gg < ${G}u; gg++) { den += lsum[gg]; }`}
  }`;
}

/**
 * Mimi's windowed causal attention over [j0, j1) where j1 - j0 <= 250 (always fits in one
 * 256-key pass: no online softmax rescaling needed). K is loaded and scored first (discarding K
 * immediately), then V is loaded only for live keys, keeping register pressure low.
 * On sg = true, 8-lane slice sums use subgroupShuffleXor; on sg = false, each invocation
 * (g, c) reduces only one key's 8 partials (8 loads instead of 64) and computes one exp.
 */
function attentionBySliceOnce({ sg, row, ql, qh }) {
  const T8 = [0, 1, 2, 3, 4, 5, 6, 7];
  if (sg) {
    const scoreLoop = T8.map((t) => `{
    let jk = j0 + g + ${32 * t}u;
    var d = 0.0;
    if (jk < j1) {
      let r = ${row('jk')};
      d = dot(K[r + 2u * c], ql) + dot(K[r + 2u * c + 1u], qh);
    }
    var s = d + subgroupShuffleXor(d, 1u);
    s += subgroupShuffleXor(s, 2u);
    s += subgroupShuffleXor(s, 4u);
    if (jk < j1) { s${t} = s; }
  }`).join('\n  ');
    const valLoop = T8.map((t) => `{
    let jk = j0 + g + ${32 * t}u;
    if (jk < j1) {
      let pv = exp(s${t} - mn);
      let r = ${row('jk')};
      o0 = fma(vec4<f32>(pv), V[r + 2u * c], o0);
      o1 = fma(vec4<f32>(pv), V[r + 2u * c + 1u], o1);
      lt += pv;
    }
  }`).join('\n  ');
    return `
  let g = lid >> 3u;
  let c = lid & 7u;
  let ql = ${ql};
  let qh = ${qh};
  ${T8.map((t) => `var s${t} = SENT;`).join('\n  ')}
  ${scoreLoop}
  let mn = bmax(max(max(max(s0, s1), max(s2, s3)), max(max(s4, s5), max(s6, s7))), lid);
  var o0 = vec4<f32>(0.0);
  var o1 = vec4<f32>(0.0);
  var lt = 0.0;
  ${valLoop}
  red[2u * lid] = o0;
  red[2u * lid + 1u] = o1;
  if (c == 0u) { lsum[g] = lt; }
  workgroupBarrier();
  var o = 0.0;
  var den = 0.0;
  if (lid < 64u) {
    let at = 2u * (lid >> 3u) + ((lid >> 2u) & 1u);
    let comp = lid & 3u;
    for (var gg = 0u; gg < 32u; gg++) {
      o += red[16u * gg + at][comp];
      den += lsum[gg];
    }
  }`;
  }
  const scoreLoop = T8.map((t) => `{
    let jk = j0 + g + ${32 * t}u;
    var d = 0.0;
    if (jk < j1) {
      let r = ${row('jk')};
      d = dot(K[r + 2u * c], ql) + dot(K[r + 2u * c + 1u], qh);
    }
    wsc[64u * g + ${8 * t}u + c] = d;
  }`).join('\n  ');
  const valLoop = T8.map((t) => `{
    let jk = j0 + g + ${32 * t}u;
    if (jk < j1) {
      let pv = ps[8u * g + ${t}u];
      let r = ${row('jk')};
      o0 = fma(vec4<f32>(pv), V[r + 2u * c], o0);
      o1 = fma(vec4<f32>(pv), V[r + 2u * c + 1u], o1);
      lt += pv;
    }
  }`).join('\n  ');
  return `
  let g = lid >> 3u;
  let c = lid & 7u;
  let ql = ${ql};
  let qh = ${qh};
  ${scoreLoop}
  workgroupBarrier();
  let kb = 64u * g + 8u * c;
  let my_jk = j0 + g + 32u * c;
  let my_live = my_jk < j1;
  let my_s = select(SENT,
    ((wsc[kb] + wsc[kb + 1u]) + (wsc[kb + 2u] + wsc[kb + 3u])) +
    ((wsc[kb + 4u] + wsc[kb + 5u]) + (wsc[kb + 6u] + wsc[kb + 7u])),
    my_live);
  let mn = bmax(my_s, lid);
  ps[8u * g + c] = select(0.0, exp(my_s - mn), my_live);
  workgroupBarrier();
  var o0 = vec4<f32>(0.0);
  var o1 = vec4<f32>(0.0);
  var lt = 0.0;
  ${valLoop}
  ${[0, 1, 2, 3].map((e) => `wsc[8u * lid + ${e}u] = o0.${XYZW[e]};\n  wsc[8u * lid + ${e + 4}u] = o1.${XYZW[e]};`).join('\n  ')}
  if (c == 0u) { lsum[g] = lt; }
  workgroupBarrier();
  var o = 0.0;
  var den = 0.0;
  if (lid < 64u) {
    for (var gg = 0u; gg < 32u; gg++) {
      o += wsc[64u * gg + lid];
      den += lsum[gg];
    }
  }`;
}

const attnByKeyDecls = (wg) => `
var<workgroup> ps: array<f32, ${wg}>;
var<workgroup> red: array<vec4<f32>, ${2 * wg}>;
var<workgroup> lsum: array<f32, ${wg / 8}>;`;

const ATTN_BY_SLICE_SG = `
var<workgroup> red: array<vec4<f32>, 512>;
var<workgroup> lsum: array<f32, 32>;`;

const ATTN_BY_SLICE_SH = `
var<workgroup> wsc: array<f32, 2048>;
var<workgroup> ps: array<f32, 256>;
var<workgroup> lsum: array<f32, 32>;`;

/**
 * Decode attention of the step's new row, for split `wg.x` of head `wg.y`. The split holding
 * position P first writes the new key (rotated) and value into the f16 cache, so that every
 * score reads keys as the cache rounds them, then the partial (unnormalized sums, max, sum of
 * weights) goes to PART for the out-projection's `combine` prologue.
 */
export function attention({ sg, theta = '10000.0', D = 512 }) {
  const WG = 64;
  const head = header(sg, [
    ['ro', 'qkv', 'vec4<f32>'],
    ['rw', 'K', 'vec4<u32>'],
    ['rw', 'V', 'vec4<u32>'],
    ['rw', 'part', 'f32'],
    ['ro', 'st', 'u32'],
  ]);
  return `${head}
${UNPACK}
${rope(theta)}
${workgroupReduce(sg, WG, 'Max', 'bmax')}
${attnByKeyDecls(WG)}
var<workgroup> qs: array<vec4<f32>, 16>;
fn rot4(x: vec4<f32>, pos: f32, t: u32) -> vec4<f32> {
  return vec4<f32>(rot(x.xy, pos * OMEGA[t]), rot(x.zw, pos * OMEGA[t + 1u]));
}
fn pk(a: vec4<f32>, b: vec4<f32>) -> vec4<u32> {
  return vec4<u32>(pack2x16float(a.xy), pack2x16float(a.zw), pack2x16float(b.xy), pack2x16float(b.zw));
}
@compute @workgroup_size(${WG})
fn main(${MAIN}) {
  ${STOPPED}
  let h = wg.y;
  let P = st[ST_POS];
  let cs = (P + ${SPLITS}u) / ${SPLITS}u;
  let j0 = wg.x * cs;
  let j1 = min(P + 1u, j0 + cs);
  // Invocation t < 8 rotates channels 8t .. 8t + 7: the query (scaled by 1 / 8) into qs, and,
  // in the split holding P, the key into the cache, with the value.
  if (lid < 8u) {
    let pos = f32(P);
    let qa = qkv[16u * h + 2u * lid];
    let qb = qkv[16u * h + 2u * lid + 1u];
    qs[2u * lid] = rot4(qa, pos, 4u * lid) * 0.125;
    qs[2u * lid + 1u] = rot4(qb, pos, 4u * lid + 2u) * 0.125;
    if (j0 <= P && P < j1) {
      let at = (p.ko >> 2u) + ${D / 8}u * P + 8u * h + lid;
      K[at] = pk(rot4(qkv[${D / 4}u + 16u * h + 2u * lid], pos, 4u * lid), rot4(qkv[${D / 4}u + 16u * h + 2u * lid + 1u], pos, 4u * lid + 2u));
      V[at] = pk(qkv[${D / 2}u + 16u * h + 2u * lid], qkv[${D / 2}u + 16u * h + 2u * lid + 1u]);
    }
  }
  workgroupBarrier();
  storageBarrier();
  ${attentionByKey({ row: (j) => `(p.ko >> 2u) + ${D / 8}u * ${j} + 8u * h`, q: (i) => `qs[${i}]`, wg: WG, denOnly0: true })}
  let at = (h * ${SPLITS}u + wg.x) * ${PART_STRIDE}u;
  if (lid < 64u) { part[at + lid] = o; }
  if (lid == 0u) {
    part[at + 64u] = mx;
    part[at + 65u] = den;
  }
}
`;
}

/** Causal attention of prompt row `wg.x`, head `wg.y`, over the f16 cache: keys 0 .. pos + m. */
export function promptAttention({ sg, D = 512 }) {
  const WG = 64;
  const head = header(sg, [
    ['ro', 'pq', 'vec4<f32>'],
    ['ro', 'K', 'vec4<u32>'],
    ['ro', 'V', 'vec4<u32>'],
    ['rw', 'att', 'f32'],
    ['ro', 'st', 'u32'],
  ]);
  return `${head}
${UNPACK}
${workgroupReduce(sg, WG, 'Max', 'bmax')}
${attnByKeyDecls(WG)}
@compute @workgroup_size(${WG})
fn main(${MAIN}) {
  let m = wg.x;
  if (m >= st[ST_ROWS]) { return; }
  let h = wg.y;
  let j0 = 0u;
  let j1 = st[ST_POS] + m + 1u;
  ${Array.from({ length: 16 }, (_, i) => `let q${i} = pq[${D / 4}u * m + 16u * h + ${i}u];`).join('\n  ')}
  ${attentionByKey({ row: (j) => `(p.ko >> 2u) + ${D / 8}u * ${j} + 8u * h`, q: (i) => `q${i}`, wg: WG })}
  if (lid < 64u) { att[${D}u * m + 64u * h + lid] = o / den; }
}
`;
}

/** Mimi's windowed causal attention of row `wg.x`, head `wg.y`: the 250 positions up to
 *  16 cpos + m, from the f32 rings of D-wide rows. */
export function ringAttention({ sg, D = 512 }) {
  const head = header(sg, [
    ['ro', 'q', 'vec4<f32>'],
    ['ro', 'K', 'vec4<f32>'],
    ['ro', 'V', 'vec4<f32>'],
    ['rw', 'att', 'f32'],
    ['ro', 'st', 'u32'],
  ]);
  const slot = (j) => `(p.ko >> 2u) + ${D / 4}u * (${j} & ${CODEC_RING - 1}u) + 16u * h`;
  return `${head}
${workgroupReduce(sg, 256, 'Max', 'bmax')}
${sg ? ATTN_BY_SLICE_SG : ATTN_BY_SLICE_SH}
@compute @workgroup_size(256)
fn main(${MAIN}) {
  ${PAST_END}
  let m = wg.x;
  let h = wg.y;
  let P = 16u * st[ST_CPOS] + m;
  let j0 = max(P, 249u) - 249u;
  let j1 = P + 1u;
  ${attentionBySliceOnce({ sg, row: slot, ql: `q[${D / 4}u * m + 16u * h + 2u * (lid & 7u)]`, qh: `q[${D / 4}u * m + 16u * h + 2u * (lid & 7u) + 1u]` })}
  if (lid < 64u) { att[${D}u * m + 64u * h + lid] = o / den; }
}
`;
}

// ---------------------------------------------------------------------------------------------
// The flow head's ends: the noise in, the step's state out.

/** PCG hash (one LCG step, then RXS-M-XS) and the Box-Muller Gaussian of element i of frame f. */
const NOISE = `
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn gauss(seed: u32, f: u32, i: u32) -> f32 {
  let a = pcg(seed ^ pcg(32u * f + i));
  let b = pcg(a ^ 0x9E3779B9u);
  let u1 = (f32(a >> 8u) + 0.5) / 16777216.0;
  let u2 = f32(b >> 8u) / 16777216.0;
  let t = 6.283185307179586 * u2;
  // cos(t) for t in [0, 2 pi), taken as -cos(t - pi) to stay in the range GPUs keep accurate.
  let r = fma(-1.0, -8.742278e-8, t - 3.1415927410125732);
  return sqrt(-2.0 * log(u1)) * -cos(r);
}`;

/** The frame's noise (into CUR) and the flow net's input projection of it (into HF), F rows
 *  of 256 per workgroup. */
export function inproj({ F = 512 } = {}) {
  const tail = F % 256 !== 0;
  const head = header(false, [
    ['rw', 'cur', 'vec4<f32>'],
    ['ro', 'W', 'vec4<u32>'],
    ['rw', 'hf', 'f32'],
    ['ro', 'st', 'u32'],
  ]);
  return `${head}
${BLOB}
${UNPACK}
${NOISE}
var<workgroup> zs: array<vec4<f32>, 8>;
@compute @workgroup_size(256)
fn main(${MAIN}) {
  ${STOPPED}
  if (lid < 8u) {
    let sd = st[ST_SEED];
    let f = st[ST_FRAME];
    let z = vec4<f32>(gauss(sd, f, 4u * lid), gauss(sd, f, 4u * lid + 1u), gauss(sd, f, 4u * lid + 2u), gauss(sd, f, 4u * lid + 3u))
      * bitcast<f32>(st[ST_SCALE]);
    zs[lid] = z;
    if (wg.x == 0u) { cur[lid] = z; }
  }
  let n = ${tail ? `min(256u * wg.x + lid, ${F - 1}u)` : '256u * wg.x + lid'};
  let w0 = W[p.wo + 4u * n];
  let w1 = W[p.wo + 4u * n + 1u];
  let w2 = W[p.wo + 4u * n + 2u];
  let w3 = W[p.wo + 4u * n + 3u];
  let b = bf(p.bo + n);
  workgroupBarrier();
  ${tail ? `if (256u * wg.x + lid >= ${F}u) { return; }\n  ` : ''}hf[n] = b + dot(hlo(w0), zs[0]) + dot(hhi(w0), zs[1]) + dot(hlo(w1), zs[2]) + dot(hhi(w1), zs[3])
    + dot(hlo(w2), zs[4]) + dot(hhi(w2), zs[5]) + dot(hlo(w3), zs[6]) + dot(hhi(w3), zs[7]);
}
`;
}

/**
 * The step's end, in one workgroup (256 invocations): fuses the flow net's final layer
 * (`cur += W_fin * mod(LN(hf)) + b_fin`, [32][F] f16, or without `cur +` for a head that
 * outputs the latent itself, `noise` false) with the step finish (latent into LATS, next step's
 * input row `input_linear(latent) + cond` of D, EOS logit, and state update). Saves one dispatch
 * barrier and the `CUR` global write/read roundtrip every LM step.
 */
export function finish({ sg, D = 512, F = 512, noise = true }) {
  if (F % 32 !== 0 || F > 512) throw new Error(`finish: a flow net of ${F} is not a multiple of 32 up to 512`);
  if (D % 64 !== 0 || D > 512) throw new Error(`finish: a model of ${D} is not a multiple of 64 up to 512`);
  const FQ = F / 4; // quads of HF
  const FW = F / 8; // 16-byte words per row of the final layer
  const FL = Math.ceil(FW / 32); // of them per lane
  const fpart = (i) => FW % 32 !== 0 && i === FL - 1;
  const fword = (i) => (fpart(i) ? `min(lane + ${32 * i}u, ${FW - 1}u)` : `lane + ${32 * i}u`);
  const hq = (i, o) => (fpart(i)
    ? `select(vec4<f32>(0.0), hfn[min((lane + ${32 * i}u) * 2u${o}, ${FQ - 1}u)], lane + ${32 * i}u < ${FW}u)`
    : `hfn[(lane + ${32 * i}u) * 2u${o}]`);
  const head = header(sg, [
    ['ro', 'cur', 'f32'],
    ['ro', 'tout', 'vec2<f32>'],
    ['ro', 'W', 'vec4<u32>'],
    ['ro', 'hf', 'vec4<f32>'],
    ['ro', 'md', 'vec4<f32>'],
    ['rw', 'x', 'f32'],
    ['rw', 'lats', 'vec4<f32>'],
    ['rw', 'st', 'u32'],
  ]);
  const LI = Array.from({ length: FL }, (_, i) => i);
  const finTerms = (r) => LI.map((i) =>
    `dot(hlo(w${r}_${i}), ${hq(i, '')}) + dot(hhi(w${r}_${i}), ${hq(i, ' + 1u')})`
  ).join(' + ');
  // The next input row: rows lid + 256 k of D.
  const xrows = Array.from({ length: Math.ceil(D / 256) }, (_, k) => k);
  const row = (n) => `bf(p.ga + ${n}) + ${[0, 1, 2, 3].map((j) => `dot(hlo(W[p.wo + 4u * ${n} + ${j}u]), c${2 * j}) + dot(hhi(W[p.wo + 4u * ${n} + ${j}u]), c${2 * j + 1})`).join('\n    + ')}`;
  const finRedObj = sg ? null : groupVecSum(256, 4, 'fa', 'ft');
  const finRed = sg
    ? [0, 1, 2, 3].map((r) => `let ft${r} = subgroupAdd(fa${r});`).join('\n  ')
    : finRedObj.lines.join('\n  ');
  return `${head}
${BLOB}
${UNPACK}
${workgroupReduce(sg, 256, 'Add', 'wsum')}
${finRedObj ? finRedObj.decl : ''}
var<workgroup> hfn: array<vec4<f32>, ${FQ}>;
var<workgroup> curs: array<f32, 32>;
var<workgroup> flag: u32;
@compute @workgroup_size(256)
fn main(${MAIN}) {
  // st is read-write here, so the stop flag reaches every invocation through workgroup memory.
  let f = st[ST_FRAME];
  if (lid == 0u) { flag = st[ST_STOP]; }
  if (workgroupUniformLoad(&flag) != 0u) { return; }
  // 1. LayerNorm + adaLN modulation of HF[0..${F - 1}] once across invocations 0..${FQ - 1}.
  var hx = vec4<f32>(0.0);
  if (lid < ${FQ}u) { hx = hf[lid]; }
  let mean = wsum(select(0.0, dot(hx, vec4<f32>(1.0)), lid < ${FQ}u), lid) / ${F}.0;
  ${sg ? 'workgroupBarrier();' : ''}
  let hd = hx - mean;
  let inv = inverseSqrt(wsum(select(0.0, dot(hd, hd), lid < ${FQ}u), lid) / ${F}.0 + 1e-6);
  if (lid < ${FQ}u) {
    hfn[lid] = (hd * inv) * (1.0 + md[(p.sc >> 2u) + lid]) + md[(p.sh >> 2u) + lid];
  }
  workgroupBarrier();
  // 2. Final [32][${F}] f16 GEMV across 8 groups of 32 invocations (4 rows per group)${noise ? ', + noise' : ''}.
  let lane = lid & 31u;
  let fr0 = (lid >> 5u) * 4u;
  ${[0, 1, 2, 3].flatMap((r) => LI.map((i) => `let w${r}_${i} = W[p.so + (fr0 + ${r}u) * ${FW}u + ${fword(i)}];`)).join('\n  ')}
  ${[0, 1, 2, 3].map((r) => `let fa${r} = ${finTerms(r)};`).join('\n  ')}
  ${finRed}
  ${[0, 1, 2, 3].map((r) => `if (lane == ${r}u) { curs[fr0 + ${r}u] = ${noise ? `cur[fr0 + ${r}u] + ` : ''}ft${r} + bf(p.bo + fr0 + ${r}u); }`).join('\n  ')}
  workgroupBarrier();
  // 3. Store latent, compute next input row X = input_linear(latent) + cond, EOS logit, state.
  ${Array.from({ length: 8 }, (_, i) => `let c${i} = vec4<f32>(curs[${4 * i}u], curs[${4 * i + 1}u], curs[${4 * i + 2}u], curs[${4 * i + 3}u]);`).join('\n  ')}
  if (lid < 8u) { lats[8u * f + lid] = vec4<f32>(curs[4u * lid], curs[4u * lid + 1u], curs[4u * lid + 2u], curs[4u * lid + 3u]); }
  ${xrows.map((k) => `let n${k} = ${k ? `lid + ${256 * k}u` : 'lid'};`).join('\n  ')}
  ${xrows.map((k) => (256 * (k + 1) <= D ? `x[n${k}] = ${row(`n${k}`)};` : `if (n${k} < ${D}u) { x[n${k}] = ${row(`n${k}`)}; }`)).join('\n  ')}
  ${D === 512
    ? `let t = tout[lid];
  let logit = wsum(t.x * bf(p.lg + 2u * lid) + t.y * bf(p.lg + 2u * lid + 1u), lid) + bf(p.lb);`
    : `let t = tout[min(lid, ${D / 2 - 1}u)];
  let le = select(0.0, t.x * bf(p.lg + 2u * lid) + t.y * bf(p.lg + 2u * lid + 1u), lid < ${D / 2}u);
  let logit = wsum(le, lid) + bf(p.lb);`}
  if (lid == 0u) {
    let nf = f + 1u;
    var ne = st[ST_END];
    if (ne == 0u && logit > bitcast<f32>(p.a0)) {
      ne = nf + st[ST_AFTER];
      st[ST_END] = ne;
    }
    st[ST_FRAME] = nf;
    st[ST_POS] = st[ST_POS] + 1u;
    if ((ne != 0u && nf >= ne) || nf >= st[ST_LIMIT]) { st[ST_STOP] = 1u; }
  }
}
`;
}

// ---------------------------------------------------------------------------------------------
// Row-wise kernels

/** LayerNorm (eps 1e-5, affine) of row `wg.x`, D wide (a multiple of 128), from float `ab` of
 *  the input to row m of the output; one 32-invocation group per row, D / 128 quads each. */
export function layerNorm({ sg, gate = false, D = 512 }) {
  if (D % 128 !== 0) throw new Error(`layerNorm: a row of ${D} is not a multiple of 128`);
  const head = header(sg, [
    ['ro', 'xin', 'vec4<f32>'],
    ['ro', 'W', 'vec4<u32>'],
    ['rw', 'dst', 'vec4<f32>'],
    ['ro', 'st', 'u32'],
  ]);
  const I = Array.from({ length: D / 128 }, (_, i) => i);
  return `${head}
${BLOB}
${groupSum(sg, 32)}
@compute @workgroup_size(32)
fn main(${MAIN}) {
  ${gate ? PAST_END : ''}
  let m = wg.x;
  let b = (p.ab >> 2u) + ${D / 4}u * m;
  ${I.map((i) => `let x${i} = xin[b + lid + ${32 * i}u];`).join('\n  ')}
  let mean = gsum(${I.map((i) => `dot(x${i}, vec4<f32>(1.0))`).join(' + ')}, lid) / ${D}.0;
  ${I.map((i) => `let d${i} = x${i} - mean;`).join('\n  ')}
  let inv = inverseSqrt(gsum(${I.map((i) => `dot(d${i}, d${i})`).join(' + ')}, lid) / ${D}.0 + 1e-5);
  ${I.map((i) => `dst[${D / 4}u * m + lid + ${32 * i}u] = d${i} * inv * bf4(p.lg + 4u * (lid + ${32 * i}u)) + bf4(p.lb + 4u * (lid + ${32 * i}u));`).join('\n  ')}
}
`;
}

/** The prompt's RoPE: row `wg.x`'s q (rotated, scaled by 1 / 8) into PQ, and its k (rotated) and
 *  v into the f16 cache at position pos + m. Invocation (h, t) owns pair t of head h, so a
 *  workgroup is D / 2 invocations. */
export function promptRope({ theta = '10000.0', D = 512 } = {}) {
  const head = header(false, [
    ['ro', 'qkv', 'vec2<f32>'],
    ['rw', 'pq', 'vec2<f32>'],
    ['rw', 'kc', 'u32'],
    ['rw', 'vc', 'u32'],
    ['ro', 'st', 'u32'],
  ]);
  return `${head}
${rope(theta)}
@compute @workgroup_size(${D / 2})
fn main(${MAIN}) {
  let m = wg.x;
  if (m >= st[ST_ROWS]) { return; }
  let P = st[ST_POS] + m;
  let a = f32(P) * OMEGA[lid & 31u];
  let i = ${3 * D / 2}u * m + lid;
  pq[${D / 2}u * m + lid] = rot(qkv[i], a) * 0.125;
  let at = p.ko + ${D / 2}u * P + lid;
  kc[at] = pack2x16float(rot(qkv[i + ${D / 2}u], a));
  vc[at] = pack2x16float(qkv[i + ${D}u]);
}
`;
}

/** Mimi's RoPE at the 200 Hz position 16 cpos + m: q into Q, k and v into the rings. Invocation
 *  (h, t) owns pair t of head h of a D-wide row. */
export function ringRope({ D = 512 } = {}) {
  const head = header(false, [
    ['ro', 'qkv', 'vec2<f32>'],
    ['rw', 'q', 'vec2<f32>'],
    ['rw', 'kr', 'vec2<f32>'],
    ['rw', 'vr', 'vec2<f32>'],
    ['ro', 'st', 'u32'],
  ]);
  return `${head}
${rope('10000.0')}
@compute @workgroup_size(${D / 2})
fn main(${MAIN}) {
  ${PAST_END}
  let m = wg.x;
  if (m >= p.M) { return; }
  let P = 16u * st[ST_CPOS] + m;
  let a = f32(P) * OMEGA[lid & 31u];
  let i = ${3 * D / 2}u * m + lid;
  q[${D / 2}u * m + lid] = rot(qkv[i], a) * 0.125;
  let at = (p.ko >> 1u) + ${D / 2}u * (P & ${CODEC_RING - 1}u) + lid;
  kr[at] = rot(qkv[i + ${D / 2}u], a);
  vr[at] = qkv[i + ${D}u];
}
`;
}

/** After a prompt: the position moves past its rows. */
export function promptAdvance() {
  return `${header(false, [['rw', 'st', 'u32']])}
@compute @workgroup_size(1)
fn main() {
  st[ST_POS] = st[ST_POS] + st[ST_ROWS];
}
`;
}

/**
 * Latents to Mimi's 200 Hz rows: denormalize frame f's latent (and f - 1's), project both to
 * 512 channels with the quantizer's output projection, and apply the depthwise transposed
 * convolution (kernel 32, stride 16): row 16 f + j gets tap j of frame f, tap j + 16 of f - 1.
 * A workgroup is half a row, so its two latents are staged once.
 */
export function codecIn() {
  const head = header(false, [
    ['ro', 'lats', 'vec4<f32>'],
    ['ro', 'W', 'vec4<u32>'],
    ['rw', 'tr', 'f32'],
    ['ro', 'st', 'u32'],
  ]);
  return `${head}
${BLOB}
${UNPACK}
var<workgroup> lat: array<vec4<f32>, 16>;
@compute @workgroup_size(256)
fn main(${MAIN}) {
  let row = wg.x >> 1u;
  if (st[ST_CPOS] + (row >> 4u) >= st[ST_FRAME]) { return; }
  if (row >= p.M) { return; }
  let f = st[ST_CPOS] + (row >> 4u);
  let j = row & 15u;
  // lat[0..8): frame f, lat[8..16): frame f - 1 (zeros at the chunk's first frame).
  if (lid < 16u) {
    let i = lid & 7u;
    var v = vec4<f32>(0.0);
    if (lid < 8u) { v = lats[8u * f + i] * bf4(p.lg + 4u * i) + bf4(p.lb + 4u * i); }
    else if (f > 0u) { v = lats[8u * (f - 1u) + i] * bf4(p.lg + 4u * i) + bf4(p.lb + 4u * i); }
    lat[lid] = v;
  }
  let c = 256u * (wg.x & 1u) + lid;
  ${[0, 1, 2, 3].map((w) => `let w${w} = W[p.wo + 4u * c + ${w}u];`).join('\n  ')}
  let u0 = bf(p.bo + 32u * c + j);
  let u1 = bf(p.bo + 32u * c + j + 16u);
  workgroupBarrier();
  var pf = 0.0;
  var pp = 0.0;
  ${[0, 1, 2, 3].map((w) => `pf += dot(hlo(w${w}), lat[${2 * w}]) + dot(hhi(w${w}), lat[${2 * w + 1}]);\n  pp += dot(hlo(w${w}), lat[${8 + 2 * w}]) + dot(hhi(w${w}), lat[${9 + 2 * w}]);`).join('\n  ')}
  tr[p.yb + 512u * row + c] = select(pf * u0, pf * u0 + pp * u1, f > 0u);
}
`;
}

/** Each context-keeping stage's last `ctx` rows (after a chunk of T rows at 200 Hz) to its
 *  front, for the next chunk. 256 element indices per workgroup. */
export function shift(stages, T) {
  if (stages.length > 8) throw new Error(`shift: ${stages.length} stages, more than 8 storage bindings`);
  const head = header(false, stages.map((_, i) => ['rw', `b${i}`, 'f32']));
  const moves = stages.map((s, i) => {
    const n = s.ctx * s.ch;
    return `if (e < ${n}u) { b${i}[e] = b${i}[${s.rate * T * s.ch}u + e]; }`;
  });
  return `${head}
@compute @workgroup_size(256)
fn main(${MAIN}) {
  let e = 256u * wg.x + lid;
  ${moves.join('\n  ')}
}
`;
}

// ---------------------------------------------------------------------------------------------
// gemm

const gemmCache = new Map();

/**
 * Y = epilogue(act(A^ W^T + b)) for one output tile per workgroup (and phase z). A rows
 * start at float ab with stride arow. Overlapping rows express convolutions.
 *
 * Staged tiles load 32 K values at a time, swizzling the weight rows to spread loads over
 * banks. The next slab loads while the current one is computed. The direct tile reads
 * packed weights without staging. At most 4 columns (the final convolution) use gemmThin.
 */
export function gemm({ K, N, wmode = 'f16', dp4a = false, tile = 'auto', phases = 1, eluA = false, eluY = false, bias = false, act = 'none', res = 'none', rowsFromState = false, gate = false }) {
  if (wmode !== 'q8' && wmode !== 'f16' && wmode !== 'f16x4') throw new Error(`gemm: unknown weight format ${wmode}`);
  // q8 scales come in groups of 32; an f16 row only has to fill whole 16-byte words, in pairs
  // (a slab's loads past K read zeros).
  const kStep = wmode === 'q8' ? 32 : 16;
  if (!(K > 0) || K % kStep !== 0) throw new Error(`gemm: K = ${K} is not a multiple of ${kStep}`);
  if (!['none', 'gelu'].includes(act)) throw new Error(`gemm: unknown activation ${act}`);
  if (!['none', 'add', 'addy', 'ls'].includes(res)) throw new Error(`gemm: unknown residual ${res}`);
  const t = tile === 'auto' ? (N <= 4 ? 'thin' : N <= 32 ? '32x32' : '64x64') : tile;
  if (t === 'direct' && (wmode !== 'f16x4' || N % 4 !== 0)) throw new Error('direct GEMM needs packed four-column groups');
  if (!['thin', 'direct', '64x64', '32x32', '32x16', '16x16'].includes(t)) throw new Error(`gemm: unknown tile ${t}`);
  const key = JSON.stringify([K, N, wmode, dp4a, t, phases, eluA, eluY, bias, act, res, rowsFromState, gate]);
  let code = gemmCache.get(key);
  if (code === undefined) {
    code = gemmSource({ K, N, q8: wmode === 'q8', packed: wmode === 'f16x4', dp4a, tile: t, phases, eluA, eluY, bias, act, res, rowsFromState, gate });
    gemmCache.set(key, code);
  }
  return code;
}

/** Tile dimensions [BM, BN] for a `gemm` tile name. */
export function gemmTileDims(tile) {
  if (tile === '16x16') return [16, 16];
  if (tile === '32x16') return [32, 16];
  if (tile === '32x32' || tile === 'direct') return [32, 32];
  return [64, 64];
}

function gemmSource(o) {
  const { K, N, q8, dp4a, tile, phases, eluA, eluY, bias, act, res, rowsFromState, gate } = o;
  const vecY = N % 4 === 0;
  const head = header(false, [
    ['ro', 'A', 'vec4<f32>'],
    ['ro', 'W', 'vec4<u32>'],
    ['rw', 'Y', vecY ? 'vec4<f32>' : 'f32'],
    ['ro', res === 'add' ? 'rsd' : null, vecY ? 'vec4<f32>' : 'f32'],
    ['ro', 'st', 'u32'],
  ]);
  // Loads, zero past M rows, K or N columns.
  const loads = `
const K = ${K}u;
const N = ${N}u;
fn ldA(m: u32, k: u32, M: u32) -> vec4<f32> {
  if (m >= M || k >= K) { return vec4<f32>(0.0); }
  return ${eluA ? 'elu4(' : ''}A[(p.ab >> 2u) + m * (p.arow >> 2u) + (k >> 2u)]${eluA ? ')' : ''};
}
${q8 ? `fn ldW(n: u32, k: u32, ph: u32) -> vec4<u32> {
  if (n >= N || k >= K) { return vec4<u32>(0u); }
  return W[p.wo + n * ${K / 16}u + (k >> 4u)];
}
fn ldS(n: u32, k: u32) -> f32 {
  if (n >= N || k >= K) { return 0.0; }
  return bh(2u * p.so + n * ${K / 32}u + (k >> 5u));
}` : `fn ldW(n: u32, k: u32, ph: u32) -> vec4<u32> {
  if (n >= N || k >= K) { return vec4<u32>(0u); }
  return W[p.wo + ph * p.wph + n * ${K / 8}u + (k >> 3u)];
}`}`;

  const TILES = { '64x64': [64, 64, 256], '32x32': [32, 32, 128], '32x16': [32, 16, 128], '16x16': [16, 16, 64] };
  let smLen, wgSize, bodyFn, mainCall, bm;
  if (tile === 'direct') {
    const cols = N === 16 ? 4 : 8;
    smLen = 0; wgSize = 8 * cols; bm = 32;
    bodyFn = gemmDirect(cols);
    mainCall = 'direct(lid, m0, 32u * wg.x, wg.z, M);';
  } else if (tile === 'thin') {
    smLen = 256; wgSize = 256; bm = 64;
    bodyFn = gemmThin(o);
    mainCall = 'thin(lid, m0, wg.z, M);';
  } else {
    const [bM, bN, wg] = TILES[tile];
    smLen = 8 * (bM + bN); wgSize = wg; bm = bM;
    bodyFn = gemmTiled(bM, bN, wg, o);
    mainCall = `tiled(lid, m0, ${bN}u * wg.x, wg.z, M);`;
  }
  return `${head}
${BLOB}
${unpackSrc(dp4a)}
${act === 'gelu' ? GELU : ''}
${eluA || eluY ? ELU : ''}
${loads}
${gemmPut(o, vecY)}
${smLen ? `var<workgroup> sm: array<vec4<f32>, ${smLen}>;` : ''}
${bodyFn}
@compute @workgroup_size(${wgSize})
fn main(${MAIN}) {
  ${gate ? 'if (st[ST_FRAME] <= st[ST_CPOS]) { return; }' : ''}
  let M = ${rowsFromState ? 'st[ST_ROWS]' : gate ? 'p.rowsPerFrame * (st[ST_FRAME] - st[ST_CPOS])' : 'p.M'};
  let m0 = ${bm}u * wg.y;
  if (m0 >= M) { return; }
  ${mainCall}
}
`;
}

/** The epilogue for 4 adjacent columns n .. n + 3 of output row `ro` (row m's phase). */
function gemmPut({ N, bias, act, eluY = false, res, phases }, vecY) {
  const PH = phases;
  if (vecY) {
    const s = ['if (n >= N) { return; }', 'let o = (p.yb + ro * N + n) >> 2u;'];
    s.push(`var v = acc${bias ? ' + bf4(p.bo + n)' : ''};`);
    if (act === 'gelu') s.push('v = vec4<f32>(gelu(v.x), gelu(v.y), gelu(v.z), gelu(v.w));');
    if (res === 'none') s.push(`Y[o] = ${eluY ? 'elu4(v)' : 'v'};`);
    else if (res === 'add') s.push(`Y[o] = ${eluY ? 'elu4(' : ''}v + rsd[(p.rb + ro * N + n) >> 2u]${eluY ? ')' : ''};`);
    else if (res === 'addy') s.push(`Y[o] = ${eluY ? 'elu4(' : ''}Y[o] + v${eluY ? ')' : ''};`);
    else s.push(`Y[o] = ${eluY ? 'elu4(' : ''}Y[o] + bf4(p.lso + n) * v${eluY ? ')' : ''};`);
    return `fn put(m: u32, ph: u32, n: u32, acc: vec4<f32>) {\n  let ro = m * ${PH}u + ph;\n  ${s.join('\n  ')}\n}`;
  }
  const one = (v, j) => {
    const n = `n + ${j}u`;
    const s = [`var ${v} = acc.${XYZW[j]};`];
    if (bias) s.push(`${v} += bf(p.bo + ${n});`);
    if (act === 'gelu') s.push(`${v} = gelu(${v});`);
    return s;
  };
  const s = [];
  for (let j = 0; j < 4; j++) {
    const t = [...one('v', j), `let o = p.yb + ro * N + n + ${j}u;`];
    if (res === 'none') t.push('Y[o] = v;');
    else if (res === 'add') t.push(`Y[o] = v + rsd[p.rb + ro * N + n + ${j}u];`);
    else if (res === 'addy') t.push('Y[o] = Y[o] + v;');
    else t.push(`Y[o] = Y[o] + bf(p.lso + n + ${j}u) * v;`);
    s.push(`if (n + ${j}u < N) {\n    ${t.join('\n    ')}\n  }`);
  }
  return `fn put(m: u32, ph: u32, n: u32, acc: vec4<f32>) {\n  let ro = m * ${PH}u + ph;\n  ${s.join('\n  ')}\n}`;
}

/** At most 4 columns (the final convolution's one): four invocations per row, each summing
 *  every fourth 16-byte word of K, then added through workgroup memory. */
function gemmThin({ N, q8 }) {
  const kw = q8 ? 16 : 8;
  const cols = Array.from({ length: N }, (_, j) => j);
  const term = (j) => (q8
    ? `ldS(${j}u, ${kw}u * w) * (${XYZW.map((c, h) => `dot(i8q(x${j}.${c}), a${h})`).join(' + ')})`
    : `dot(hlo(x${j}), a0) + dot(hhi(x${j}), a1)`);
  return `fn thin(lid: u32, m0: u32, ph: u32, M: u32) {
  let m = m0 + (lid >> 2u);
  var acc = vec4<f32>(0.0);
  for (var w = lid & 3u; w < K / ${kw}u; w += 4u) {
    ${Array.from({ length: kw / 4 }, (_, h) => `let a${h} = ldA(m, ${kw}u * w + ${4 * h}u, M);`).join('\n    ')}
    ${cols.map((j) => `let x${j} = ldW(${j}u, ${kw}u * w, ph);`).join('\n    ')}
    acc += vec4<f32>(${[0, 1, 2, 3].map((j) => (j < N ? term(j) : '0.0')).join(',\n      ')});
  }
  sm[lid] = acc;
  workgroupBarrier();
  if (lid < 64u && m0 + lid < M) {
    put(m0 + lid, ph, 0u, sm[4u * lid] + sm[4u * lid + 1u] + sm[4u * lid + 2u] + sm[4u * lid + 3u]);
  }
}`;
}

// Both paths accumulate the same four products in the same order.
const accumulateQuad = (i) => `  c${i} = fma(vec4<f32>(a${i}.x), t0, fma(vec4<f32>(a${i}.y), t1, fma(vec4<f32>(a${i}.z), t2, fma(vec4<f32>(a${i}.w), t3, c${i}))));`;

/**
 * Packed Mimi matrices on Apple GPUs. Each invocation owns four rows by four
 * columns. Read eight K values at a time directly into registers, reusing the
 * four weight words for all four rows without staging or workgroup barriers.
 */
function gemmDirect(cols) {
  const rows = [0, 1, 2, 3];
  const quad = (offset, unpack) => [
    '{',
    ...rows.map(j => `  let t${j} = ${unpack}(w${j});`),
    ...rows.flatMap(i => [
      `  let a${i} = ldA(m + ${8 * i}u, k + ${offset}u, M);`,
      accumulateQuad(i),
    ]),
    '}',
  ].join('\n    ');
  return `fn direct(lid: u32, m0: u32, n0: u32, ph: u32, M: u32) {
  let m = m0 + lid / ${cols}u;
  let n = n0 + 4u * (lid % ${cols}u);
  if (m >= M || n >= N) { return; }
  ${rows.map(i => `var c${i} = vec4<f32>(0.0);`).join('\n  ')}
  for (var k = 0u; k < K; k += 8u) {
    ${rows.map(j => `let w${j} = ldW(n + ${j}u, k, ph);`).join('\n    ')}
    ${quad(0, 'hlo')}
    ${quad(4, 'hhi')}
  }
  ${rows.map(i => `if (m + ${8 * i}u < M) { put(m + ${8 * i}u, ph, n, c${i}); }`).join('\n  ')}
}`;
}

/**
 * Staged BM x BN GEMM tile (32 k per slab, `wg` invocations): A and W both staged in `sm`.
 * Covers 64x64 (wg=256), 32x32 (wg=128), 32x16 (wg=128), and 16x16 (wg=64) with one generator.
 */
function gemmTiled(bm, bn, wg, { K, q8, packed }) {
  const I4 = [0, 1, 2, 3];
  const Q = [0, 1, 2, 3, 4, 5, 6, 7];
  const tCols = bn / 4;
  const tRows = wg / tCols;
  const nC = bm / tRows;
  const aStep = wg / 8; // rows of A loaded per invocation per step (always 2 loads since bm == 2*aStep)
  const wBase = 8 * bm;
  const wThreads = bn * (q8 ? 2 : 4);
  const wGuard = wThreads < wg;
  const swMask = Math.min(tCols, 8) - 1;
  const txShift = Math.log2(tCols);
  const Cs = Array.from({ length: nC }, (_, i) => i);
  const wrapW = (lines) => (wGuard ? [`if (lid < ${wThreads}u) {`, ...lines.map((l) => `  ${l}`), '}'] : lines);
  const loadW = (k) => wrapW(q8
    ? [`rw = ldW(n0 + wc, ${k} + 16u * wh, ph);`, `rs = ldS(n0 + wc, ${k});`]
    : [`rw = ldW(n0 + wc, ${k} + 8u * wh, ph);`]);
  const load = (k) => [`ra0 = ldA(m0 + ar, ${k} + 4u * aq, M);`, `ra1 = ldA(m0 + ar + ${aStep}u, ${k} + 4u * aq, M);`, ...loadW(k)];
  const stageW = wrapW(q8
    ? I4.map((h) => `sm[wt + ((4u * wh + ${h}u) ^ wsw)] = i8q(rw.${XYZW[h]}) * rs;`)
    : ['sm[wt + ((2u * wh) ^ wsw)] = hlo(rw);', 'sm[wt + ((2u * wh + 1u) ^ wsw)] = hhi(rw);']);
  const sxExpr = tCols > 8 ? '(tx & 7u)' : 'tx';
  const quad = (q) => [
    '{',
    `  let pw = ${q}u ^ ${sxExpr};`,
    ...I4.map((j) => `  let w${j} = sm[wb + ${8 * j}u + pw];`),
    ...I4.map((k) => packed ? `  let t${k} = w${k};` : `  let t${k} = vec4<f32>(w0.${XYZW[k]}, w1.${XYZW[k]}, w2.${XYZW[k]}, w3.${XYZW[k]});`),
    ...Cs.flatMap((i) => [
      `  let a${i} = sm[ab + ${8 * tRows * i + q}u];`,
      accumulateQuad(i),
    ]),
    '}',
  ];
  return `fn tiled(lid: u32, m0: u32, n0: u32, ph: u32, M: u32) {
  let tx = lid & ${tCols - 1}u;
  let ty = lid >> ${txShift}u;
  let wb = ${wBase}u + 32u * tx;
  let ab = 8u * ty;
  let ar = lid >> 3u;
  let aq = lid & 7u;
  let wc = ${wGuard ? `(lid >> ${q8 ? 1 : 2}u) & ${bn - 1}u` : `lid >> ${q8 ? 1 : 2}u`};
  let wh = lid & ${q8 ? 1 : 3}u;
  let wt = ${wBase}u + 8u * wc;
  let wsw = (wc >> 2u) & ${swMask}u;
  ${Cs.map((i) => `var c${i} = vec4<f32>(0.0);`).join('\n  ')}
  var ra0 = vec4<f32>(0.0);
  var ra1 = vec4<f32>(0.0);
  var rw = vec4<u32>(0u);
  ${q8 ? 'var rs = 0.0;' : ''}
  ${load('0u').join('\n  ')}
  ${K === 32 ? `sm[8u * ar + aq] = ra0;
  sm[8u * ar + ${8 * aStep}u + aq] = ra1;
  ${stageW.join('\n  ')}
  workgroupBarrier();
  ${Q.flatMap(quad).join('\n  ')}` : `for (var k0 = 0u; k0 < K; k0 += 32u) {
    workgroupBarrier();
    sm[8u * ar + aq] = ra0;
    sm[8u * ar + ${8 * aStep}u + aq] = ra1;
    ${stageW.join('\n    ')}
    workgroupBarrier();
    if (k0 + 32u < K) {
      ${load('k0 + 32u').join('\n      ')}
    }
    ${Q.flatMap(quad).join('\n    ')}
  }`}
  ${Cs.map((i) => `if (ty + ${tRows * i}u < M - m0) { put(m0 + ty + ${tRows * i}u, ph, n0 + 4u * tx, c${i}); }`).join('\n  ')}
}`;
}
