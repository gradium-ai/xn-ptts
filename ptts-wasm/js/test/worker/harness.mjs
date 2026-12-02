// What worker.test.mjs and stt.test.mjs share to run worker.js under node: the fake wasm module
// and WebGPU engine (by a module hook), a fetch that serves `files`, and a fresh worker.js to
// send messages to.

import { register } from 'node:module';

register('./hooks.mjs', import.meta.url);

/** Serve `files` (URL -> bytes) through `fetch`, logging each request in `phononFake.fetches`. */
export function serve(files) {
  globalThis.fetch = async (url) => {
    globalThis.phononFake.fetches.push(url);
    const bytes = files.get(url);
    if (!bytes) return new Response(null, { status: 404 });
    return new Response(bytes.slice(), { headers: { 'content-length': String(bytes.length) } });
  };
}

// The worker's yield, without a real MessagePort, which would keep node from exiting.
globalThis.MessageChannel = class {
  port1 = {};
  port2 = { postMessage: () => setImmediate(() => this.port1.onmessage?.()) };
};

let instances = 0;

/**
 * A new worker.js, with its own model. `send(data, transfer)` posts a message and resolves to its
 * reply's value, or throws its error; `id` is the id it gives the next message.
 */
export async function startWorker() {
  const replies = new Map();
  globalThis.self = {
    crossOriginIsolated: false,
    postMessage(message, transfer = []) {
      // As a real postMessage does: what is transferred is gone from the worker.
      const copy = structuredClone(message, { transfer });
      if (copy.type === 'store') globalThis.phononFake.log.push(`store ${copy.url}`);
      if (copy.type === 'result' || copy.type === 'error') replies.set(copy.id, copy);
    },
  };
  await import(`../../worker.js?instance=${instances++}`);
  const worker = {
    id: 0,
    async send(data, transfer = []) {
      const message = structuredClone({ ...data, id: worker.id++ }, { transfer });
      await self.onmessage({ data: message });
      const reply = replies.get(message.id);
      if (reply.type === 'error') throw new Error(reply.message);
      return reply.value;
    },
  };
  return worker;
}
