// Speech to text: worker.js's `stt_` messages over the fake wasm module (test/worker/), and the
// `GraphonSTT` wrapper's checks, under plain `node --test` with no browser and no model.

import { test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { register } from 'node:module';

register('./worker/hooks.mjs', import.meta.url);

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

globalThis.fetch = async (url) => {
  globalThis.phononFake.fetches.push(url);
  const bytes = FILES.get(url);
  if (!bytes) return new Response(null, { status: 404 });
  return new Response(bytes.slice(), { headers: { 'content-length': String(bytes.length) } });
};
globalThis.MessageChannel = class {
  port1 = {};
  port2 = { postMessage: () => setImmediate(() => this.port1.onmessage?.()) };
};

beforeEach(() => {
  globalThis.phononFake = { log: [], fetches: [], warnings: [] };
  Object.defineProperty(globalThis, 'navigator', { configurable: true, writable: true, value: { hardwareConcurrency: 8 } });
});

let instances = 0;

/** A fresh worker.js; `send` posts a message and resolves to its reply's value, or throws its error. */
async function worker() {
  const replies = new Map();
  globalThis.self = {
    crossOriginIsolated: false,
    postMessage(message, transfer = []) {
      const copy = structuredClone(message, { transfer });
      if (copy.type === 'store') globalThis.phononFake.log.push(`store ${copy.url}`);
      if (copy.type === 'result' || copy.type === 'error') replies.set(copy.id, copy);
    },
  };
  await import(`../worker.js?stt=${instances++}`);
  let id = 0;
  return async (data, transfer = []) => {
    const message = structuredClone({ ...data, id: id++ }, { transfer });
    await self.onmessage({ data: message });
    const reply = replies.get(message.id);
    if (reply.type === 'error') throw new Error(reply.message);
    return reply.value;
  };
}

const init = (model, quant = 'q8') => ({ type: 'stt_init', options: { model, quant, cache: true } });
const log = () => globalThis.phononFake.log.filter((e) => e !== 'wasm.init' && !e.startsWith('store'));

test('a Graphon export loads with its encoder, a Graphlet one without', async () => {
  let send = await worker();
  const info = await send(init(GRAPHON));
  assert.deepEqual(info.inactivityWindows, [0.5, 2]);
  assert.equal(info.sampleRate, 24000);
  assert.equal(info.threads, 1);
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

test('transcribe runs a session of its own, and stops on a cancel', async () => {
  const send = await worker();
  await send(init(GRAPHLET));
  const pcm = new Float32Array(3 * 24000).fill(0.5);
  const r = await send({ type: 'stt_transcribe', pcm, sampleRate: 24000 });
  assert.deepEqual(r.words.map((w) => w.text), ['w1', 'w2', 'w3', 'last']);
  assert.equal(r.cancelled, false);
  assert.ok(log().includes('session.free'));

  // The second request on this worker; its cancel lands on the yield after the first second.
  const running = send({ type: 'stt_transcribe', pcm: new Float32Array(3 * 24000).fill(0.5), sampleRate: 24000 });
  self.onmessage({ data: { type: 'cancel', id: 2 } });
  const stopped = await running;
  assert.deepEqual(stopped, { words: [{ text: 'w1', start: 0, end: 0 }], cancelled: true });
  assert.equal(log().filter((e) => e === 'session.free').length, 2);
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
