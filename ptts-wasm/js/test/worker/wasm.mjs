// A fake of the wasm module worker.js loads (`wasm/phonon_tts.js`), for worker.test.mjs. It
// does what the test's script in `globalThis.phononFake` says and logs every call there.

const fake = () => globalThis.phononFake;
const bytesOf = (b) => {
  // A transferred buffer is detached: reading it is the bug the tests look for.
  if (b.byteLength === 0) throw new Error('read a detached buffer');
  return new TextDecoder().decode(b);
};

export default async function init() {
  fake().log.push('wasm.init');
}

export function cpu_features() {
  return { simd128: true };
}

class Meta {
  frame_size() {
    return 1920;
  }
  sample_rate() {
    return 24000;
  }
  languages() {
    return ['en'];
  }
}

export class Model extends Meta {
  static async load(weights, tokenizer, config, quant, lang, rewrites, conditions, device) {
    for (const b of [weights, tokenizer, config]) bytesOf(b);
    fake().log.push(`Model.load ${device}`);
    if (fake().cpuFails) throw new Error(fake().cpuFails);
    return new Model(device);
  }
  constructor(device) {
    super();
    this.dev = device;
    this.voiceCount = 0;
  }
  device() {
    return this.dev;
  }
  add_voice(bytes) {
    if (bytesOf(bytes) === 'bad') throw new Error('bad voice file');
    fake().log.push(`Model.add_voice ${this.dev}`);
    return this.voiceCount++;
  }
  async flush() {}
  /** One chunk of one silent frame. */
  start_generation(voice) {
    fake().log.push(`Model.start_generation ${voice}`);
    this.left = [[new Float32Array(1920)]];
    return 1;
  }
  next_chunk() {
    this.frames = this.left.shift();
    return this.frames ? 1 : undefined;
  }
  async generation_step() {
    return this.frames.shift();
  }
  stop_generation() {}
}

export class Preparer extends Meta {
  constructor(tokenizer, config, tensors) {
    super();
    for (const b of [tokenizer, config]) bytesOf(b);
    fake().log.push('Preparer.new');
    if (fake().preparerFails) throw new Error(fake().preparerFails);
  }
  conditions() {
    return [0, 0];
  }
  plan() {
    return [{ tokens: new Uint32Array(1), framesAfterEos: 1, frameBudget: 10 }];
  }
  voice(bytes) {
    if (bytesOf(bytes) === 'bad') throw new Error('bad voice file');
    return { kind: 'rows', frames: 1, rows: new Float32Array(2) };
  }
  free() {
    fake().log.push('Preparer.free');
  }
}

/** Speech to text: a word for every second of audio pushed, and an end of turn after silence. */
export class Transcriber {
  static load(config, tokenizer, weights, encoder, quant) {
    for (const b of [config, tokenizer, weights, ...(encoder ? [encoder] : [])]) bytesOf(b);
    fake().log.push(`Transcriber.load ${encoder ? 'graphon' : 'graphlet'} ${quant}`);
    return new Transcriber();
  }
  sample_rate() {
    return 24000;
  }
  delay() {
    return 0.8;
  }
  languages() {
    return ['en'];
  }
  inactivity_windows() {
    return new Float32Array([0.5, 2]);
  }
  session(rate) {
    fake().log.push(`session ${rate}`);
    return new TranscriberSession(rate);
  }
}

/** The `wasm-webgpu/` build's: it makes its device itself, and answers with promises. */
export class GpuTranscriber extends Transcriber {
  static async load(config, tokenizer, weights, encoder, quant) {
    for (const b of [config, tokenizer, weights, encoder]) bytesOf(b);
    await new GPUAdapter().requestDevice();
    if (fake().gpuFails) throw new Error(fake().gpuFails);
    fake().log.push(`GpuTranscriber.load ${quant}`);
    return new GpuTranscriber();
  }
  async session(rate) {
    return new GpuTranscriberSession(rate);
  }
}

class TranscriberSession {
  constructor(rate) {
    this.rate = rate;
    this.samples = 0;
    this.silent = 0;
  }
  push(pcm) {
    const words = [];
    for (const s of pcm) {
      this.silent = s === 0 ? 1 : 0;
      if (++this.samples % this.rate === 0) words.push({ text: `w${this.samples / this.rate}`, start: 0, end: 0 });
    }
    return words;
  }
  flush() {
    return [{ text: 'last', start: 0, end: 0 }];
  }
  inactivity() {
    return new Float32Array([this.silent, this.silent / 2]);
  }
  free() {
    fake().log.push('session.free');
  }
}

class GpuTranscriberSession extends TranscriberSession {
  /** As wasm-bindgen's: a second call, or `free`, while one is pending throws. */
  async #alone(call) {
    this.idle();
    this.busy = true;
    await new Promise((resolve) => setImmediate(resolve));
    this.busy = false;
    return call();
  }
  idle() {
    if (this.busy) throw new Error('recursive use of an object');
  }
  push(pcm) {
    return this.#alone(() => super.push(pcm));
  }
  flush() {
    return this.#alone(() => super.flush());
  }
  free() {
    this.idle();
    super.free();
  }
}
