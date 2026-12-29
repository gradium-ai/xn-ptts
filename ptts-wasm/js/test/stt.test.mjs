// Speech to text: worker.js's `stt_` messages over the fake wasm module (test/worker/), and the
// `GraphonSTT` wrapper's checks, under plain `node --test` with no browser and no model.

import { test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { serve, startWorker } from './worker/harness.mjs';

const enc = (s) => new TextEncoder().encode(s);
const FILES = new Map([
  ['mem:graphon-config', enc(JSON.stringify({ trunk: {} }))],
  ['mem:graphlet-config', enc(JSON.stringify({ lm: {} }))],
  ['mem:tokenizer', enc('{}')],
  ['mem:weights', enc('w')],
  ['mem:encoder', enc('e')],
]);
const GRAPHON = { config: 'mem:graphon-config', tokenizer: 'mem:tokenizer', weights: { q8: 'mem:weights' }, encoder: { q8: 'mem:encoder' } };
const GRAPHLET = { config: 'mem:graphlet-config', tokenizer: 'mem:tokenizer', weights: { q8: 'mem:weights' } };

serve(FILES);

beforeEach(() => {
  globalThis.phononFake = { log: [], fetches: [], warnings: [] };
  Object.defineProperty(globalThis, 'navigator', { configurable: true, writable: true, value: { hardwareConcurrency: 8 } });
});

/** A fresh worker.js; `send` posts a message and resolves to its reply's value, or throws its error. */
async function worker() {
  const w = await startWorker();
  return (data, transfer) => w.send(data, transfer);
}

const init = (model, device) => ({ type: 'stt_init', options: { model, quant: 'q8', cache: true, device } });
const log = () => globalThis.phononFake.log.filter((e) => e !== 'wasm.init' && !e.startsWith('store'));

test('a Graphon export loads with its encoder, a Graphlet one without', async () => {
  let send = await worker();
  const info = await send(init(GRAPHON));
  assert.deepEqual(info.inactivityWindows, [0.5, 2]);
  assert.equal(info.sampleRate, 24000);
  assert.equal(info.threads, 1);
  assert.deepEqual([info.device, info.deviceReason], ['cpu', 'default']);
  assert.deepEqual(Object.keys(info).sort(), ['delay', 'device', 'deviceReason', 'inactivityWindows', 'sampleRate', 'threads']);
  send = await worker();
  await send(init(GRAPHLET));
  assert.deepEqual(log(), ['Transcriber.load graphon q8', 'Transcriber.load graphlet q8']);
  // Every file reaches the page to cache, once the model holds its own copy.
  assert.equal(globalThis.phononFake.log.filter((e) => e.startsWith('store')).length, 7);
});

test('a Graphon export without its encoder is refused before the weights download', async () => {
  const send = await worker();
  const { encoder, ...noEncoder } = GRAPHON;
  await assert.rejects(send(init(noEncoder)), /Graphon export: set model\.encoder\.q8/);
  assert.deepEqual(globalThis.phononFake.fetches, ['mem:graphon-config']);
});

test('sessions push and flush, and report the end-of-turn values after each', async () => {
  const send = await worker();
  await send(init(GRAPHON));
  const a = await send({ type: 'stt_session', sampleRate: 16000 });
  const b = await send({ type: 'stt_session', sampleRate: 8000 });
  const pcm = new Float32Array(16000).fill(0.5);
  let r = await send({ type: 'stt_push', session: a, pcm }, [pcm.buffer]);
  assert.deepEqual(r.words.map((w) => w.text), ['w1']);
  assert.deepEqual(r.inactivity, [0, 0]);
  r = await send({ type: 'stt_push', session: b, pcm: new Float32Array(100) });
  assert.deepEqual(r, { words: [], inactivity: [1, 0.5] });
  r = await send({ type: 'stt_flush', session: a });
  assert.deepEqual(r.words.map((w) => w.text), ['last']);
  await send({ type: 'stt_close', session: a });
  await assert.rejects(send({ type: 'stt_push', session: a, pcm: new Float32Array(1) }), /this session is closed/);
  assert.deepEqual(log().slice(1), ['session 16000', 'session 8000', 'session.free']);
});

/** Gives the browser a WebGPU adapter; returns the device the wasm module makes, once it has. */
function withWebGpu({ isFallbackAdapter = false } = {}) {
  const made = {};
  globalThis.phononFake.requestDevice = async () => {
    const device = Object.assign(new EventTarget(), { destroy: () => made.lose({ reason: 'destroyed', message: '' }) });
    device.lost = new Promise((resolve) => (made.lose = resolve));
    return (made.device = device);
  };
  navigator.gpu = { requestAdapter: async () => ({ info: { isFallbackAdapter } }) };
  console.warn = (...args) => globalThis.phononFake.warnings.push(args.join(' '));
  return made;
}
globalThis.GPUAdapter = class {
  requestDevice() {
    return globalThis.phononFake.requestDevice();
  }
};

test('Graphon runs on WebGPU when asked, and one call at a time on a session', async () => {
  for (const device of ['webgpu', 'auto']) {
    withWebGpu();
    globalThis.phononFake.log = [];
    const send = await worker();
    const info = await send(init(GRAPHON, device));
    assert.deepEqual([info.device, info.threads], ['webgpu', 1]);
    assert.deepEqual(log(), ['GpuTranscriber.load q8']);
    const session = await send({ type: 'stt_session', sampleRate: 4 });
    const results = await Promise.all([
      send({ type: 'stt_push', session, pcm: new Float32Array(4) }),
      send({ type: 'stt_push', session, pcm: new Float32Array(4) }),
      send({ type: 'stt_flush', session }),
      send({ type: 'stt_close', session }),
    ]);
    assert.deepEqual(results.slice(0, 3).map((r) => r.words.map((w) => w.text)), [['w1'], ['w2'], ['last']]);
    assert.equal(log().at(-1), 'session.free');
  }
});

test('what cannot run on WebGPU: an error under webgpu, the CPU and why under auto', async () => {
  withWebGpu();
  await assert.rejects((await worker())(init(GRAPHLET, 'webgpu')), /Graphlet does not run on WebGPU/);
  let info = await (await worker())(init(GRAPHLET, 'auto'));
  assert.equal(info.device, 'cpu');
  assert.match(info.deviceReason, /Graphlet does not run on WebGPU/);
  assert.match(globalThis.phononFake.warnings[0], /running on the CPU instead/);

  globalThis.phononFake.gpuFails = 'no kernels';
  await assert.rejects((await worker())(init(GRAPHON, 'webgpu')), /no kernels/);
  const send = await worker();
  info = await send(init(GRAPHON, 'auto'));
  assert.deepEqual([info.device, info.deviceReason], ['cpu', 'WebGPU failed to start: no kernels']);
  // The device it gave up on is not an error of the CPU's.
  const session = await send({ type: 'stt_session', sampleRate: 4 });
  assert.equal((await send({ type: 'stt_push', session, pcm: new Float32Array(4) })).words.length, 1);

  withWebGpu({ isFallbackAdapter: true });
  info = await (await worker())(init(GRAPHON, 'auto'));
  assert.match(info.deviceReason, /software fallback/);
  navigator.gpu = undefined;
  await assert.rejects((await worker())(init(GRAPHON, 'webgpu')), /offers no WebGPU adapter/);
});

test('an error the GPU reports fails the calls after it, rather than reading as a transcript', async () => {
  for (const [report, message] of [
    [(gpu) => gpu.device.dispatchEvent(Object.assign(new Event('uncapturederror'), { error: { message: 'bad kernel' } })), /WebGPU error: bad kernel/],
    [(gpu) => gpu.lose({ reason: 'unknown', message: 'reset' }), /WebGPU error: the device was lost: reset/],
  ]) {
    const gpu = withWebGpu();
    const send = await worker();
    await send(init(GRAPHON, 'webgpu'));
    const session = await send({ type: 'stt_session', sampleRate: 4 });
    report(gpu);
    await assert.rejects(send({ type: 'stt_push', session, pcm: new Float32Array(4) }), message);
    await assert.rejects(send({ type: 'stt_session', sampleRate: 4 }), message);
  }
});

test('nothing but init before a model loads', async () => {
  const send = await worker();
  await assert.rejects(send({ type: 'stt_session', sampleRate: 16000 }), /no speech-to-text model is loaded/);
});

test('GraphonSTT checks its options before it starts a worker', async () => {
  let started = 0;
  globalThis.Worker = class {
    constructor() {
      started++;
    }
  };
  const { GraphonSTT } = await import('../index.js');
  await assert.rejects(GraphonSTT.load({}), /model is required/);
  await assert.rejects(GraphonSTT.load({ model: GRAPHLET, quant: 'q4' }), /quant must be/);
  await assert.rejects(GraphonSTT.load({ model: GRAPHLET, threads: 0 }), /threads must be/);
  await assert.rejects(GraphonSTT.load({ model: GRAPHLET, device: 'gpu' }), /device must be/);
  await assert.rejects(GraphonSTT.load({ model: { ...GRAPHLET, weights: { f32: 'x' } } }), /no 'q8' weights/);
  await assert.rejects(GraphonSTT.load({ model: { ...GRAPHON, encoder: { f32: 'x' } } }), /model\.encoder has no 'q8'/);
  await assert.rejects(GraphonSTT.load({ model: { weights: { q8: 'w' } } }), /model\.tokenizer is required/);
  assert.equal(started, 0);
});

test('transcribe pushes a second at a time through a session, and stops on an abort', async () => {
  const log = [];
  const controller = new AbortController();
  let abortOnPush = Infinity;
  globalThis.Worker = class {
    postMessage({ type, id, pcm }) {
      log.push(pcm ? `${type} ${pcm.length}` : type);
      const value = {
        stt_init: { sampleRate: 4, delay: 0, inactivityWindows: [], threads: 1 },
        stt_session: 7,
        stt_push: { words: [{ text: `w${log.length}` }], inactivity: [] },
        stt_flush: { words: [{ text: 'last' }], inactivity: [] },
      }[type];
      if (type === 'stt_push' && log.filter((e) => e.startsWith('stt_push')).length === abortOnPush) controller.abort();
      queueMicrotask(() => this.onmessage({ data: { type: 'result', id, value } }));
    }
    terminate() {}
  };
  const { GraphonSTT } = await import('../index.js');
  const stt = await GraphonSTT.load({ model: GRAPHLET });
  const words = await stt.transcribe(new Float32Array(10), { sampleRate: 4 });
  assert.deepEqual(words.map((w) => w.text), ['w3', 'w4', 'w5', 'last']);
  log.length = 0;
  abortOnPush = 2;
  const stopped = await stt.transcribe(new Float32Array(10), { sampleRate: 4, signal: controller.signal });
  assert.equal(stopped.length, 2);
  assert.deepEqual(log, ['stt_session', 'stt_push 4', 'stt_push 4', 'stt_close']);
});
