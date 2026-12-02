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

const init = (model, quant = 'q8') => ({ type: 'stt_init', options: { model, quant, cache: true } });
const log = () => globalThis.phononFake.log.filter((e) => e !== 'wasm.init' && !e.startsWith('store'));

test('a Graphon export loads with its encoder, a Graphlet one without', async () => {
  let send = await worker();
  const info = await send(init(GRAPHON));
  assert.deepEqual(info.inactivityWindows, [0.5, 2]);
  assert.equal(info.sampleRate, 24000);
  assert.equal(info.threads, 1);
  assert.deepEqual(Object.keys(info).sort(), ['delay', 'inactivityWindows', 'sampleRate', 'threads']);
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
