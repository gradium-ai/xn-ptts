// Speech to text in the browser: `GraphonSTT`, beside `PhononTTS`. The model runs in a worker
// of its own (`worker.js`, its `stt_` messages), so transcribing never blocks the page; this file
// only posts requests to it and turns its replies into promises.

import { resolveHubSpeechModel } from './hub.js';
import { storeBytes } from './fetch.js';

export class GraphonSTT {
  #worker;
  #nextId = 0;
  /** Request id -> handlers for its replies. */
  #pending = new Map();
  #disposed = false;
  /** Why the instance stopped, when it was not `dispose()`: the worker's crash. */
  #failure = null;

  /** The rate of the audio the model reads, in Hz. Sessions take any rate and resample it. */
  sampleRate;
  /** Seconds the words run behind the audio. */
  delay;
  /** The languages the export was made for; empty when it does not say. */
  languages;
  /**
   * The windows of the end-of-turn heads, in seconds, in the order `GraphonSession.inactivity`
   * reports them; empty for a model without them.
   */
  inactivityWindows;
  /** SIMD features the wasm module was built with, e.g. `{ simd128: true }`. */
  features;
  /** CPU threads the model runs on, counting the worker that owns it. */
  threads;
  /** Why `threads` is what it is, e.g. `'default'` or `'the page is not cross-origin isolated'`. */
  threadsReason;

  /**
   * Download (or read from cache) a Graphon or Graphlet export and start it in a worker.
   *
   * @param {import('./index.js').SpeechLoadOptions} options
   * @returns {Promise<GraphonSTT>}
   */
  static async load(options) {
    const {
      model,
      quant = 'q8',
      cache = true,
      onProgress,
      workerUrl,
      wasmUrl,
      threadsWasmUrl,
      simdWasmUrl,
      threadsSimdWasmUrl,
      threads = 'auto',
    } = options ?? {};
    if (quant !== 'f32' && quant !== 'q8') {
      throw new TypeError(`quant must be 'f32' or 'q8', got '${quant}'`);
    }
    if (threads !== 'auto' && !(Number.isInteger(threads) && threads >= 1)) {
      throw new TypeError(`threads must be 'auto' or a positive integer, got ${JSON.stringify(threads)}`);
    }
    if (model === undefined) {
      throw new TypeError(
        "model is required: a SpeechModelSpec, e.g. { weights: { q8: '/stt/model.q8.gguf' }, " +
          "tokenizer: '/stt/tokenizer.json', config: '/stt/config.json' }, or a Hugging Face repo, 'hf://owner/name'",
      );
    }
    // Checked last, so a bad option fails before a Hub request.
    const spec = typeof model === 'string' ? await resolveHubSpeechModel(model, { cache }) : model;
    if (typeof spec !== 'object' || spec === null || Array.isArray(spec)) {
      throw new TypeError("model must be a SpeechModelSpec or a Hugging Face repo, 'hf://owner/name'");
    }
    for (const key of ['tokenizer', 'config']) {
      if (!isUrl(spec[key])) throw new TypeError(`model.${key} is required: the URL of the export's ${key}.json`);
    }
    if (!isUrl(spec.weights?.[quant])) {
      throw new TypeError(`model has no '${quant}' weights: set model.weights.${quant}, or pick another quant`);
    }
    if (spec.encoder !== undefined && !isUrl(spec.encoder?.[quant])) {
      throw new TypeError(`model.encoder has no '${quant}' weights: set model.encoder.${quant}`);
    }

    // `new URL(..., import.meta.url)` inline: the pattern bundlers recognise, as in `PhononTTS`.
    const worker = workerUrl
      ? new Worker(workerUrl, { type: 'module' })
      : new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    const stt = new GraphonSTT(worker);
    try {
      const reply = await stt.#request(
        {
          type: 'stt_init',
          options: {
            quant,
            model: {
              weights: { [quant]: resolveUrl(spec.weights[quant]) },
              ...(spec.encoder ? { encoder: { [quant]: resolveUrl(spec.encoder[quant]) } } : {}),
              tokenizer: resolveUrl(spec.tokenizer),
              config: resolveUrl(spec.config),
            },
            cache,
            wasmUrl: wasmUrl ? resolveUrl(wasmUrl) : undefined,
            threadsWasmUrl: threadsWasmUrl ? resolveUrl(threadsWasmUrl) : undefined,
            simdWasmUrl: simdWasmUrl ? resolveUrl(simdWasmUrl) : undefined,
            threadsSimdWasmUrl: threadsSimdWasmUrl ? resolveUrl(threadsSimdWasmUrl) : undefined,
            threads,
          },
        },
        { onProgress },
      );
      Object.assign(stt, reply);
      return stt;
    } catch (e) {
      stt.dispose();
      throw e;
    }
  }

  /** @private Use `GraphonSTT.load`. */
  constructor(worker) {
    this.#worker = worker;
    worker.onmessage = ({ data }) => {
      // A file the worker downloaded, for the page to cache, as in `PhononTTS`.
      if (data.type === 'store') return void storeBytes(data.url, data.bytes);
      this.#pending.get(data.id)?.[data.type]?.(data);
    };
    worker.onerror = (e) => {
      e.preventDefault?.();
      const error = new Error(`phonon-tts worker failed: ${e.message || 'could not start'}`);
      this.#disposed = true;
      this.#failure = error;
      worker.terminate();
      this.#failAll(error);
    };
  }

  /**
   * Start a stream of audio, from a microphone or a file: push its samples as they arrive.
   * Any number of sessions can run on one model.
   *
   * @param {{ sampleRate?: number }} [options] The rate of the audio that will be pushed, in
   *   Hz; the model's own when left out.
   * @returns {Promise<GraphonSession>}
   */
  async session({ sampleRate = this.sampleRate } = {}) {
    checkRate(sampleRate);
    const id = await this.#request({ type: 'stt_session', sampleRate });
    return new GraphonSession((message, transfer) => this.#request(message, { transfer }), id, sampleRate);
  }

  /**
   * Transcribe a whole recording of mono samples. It runs as a live session would, so the words
   * are the same. `signal` stops it; the words so far are then returned.
   *
   * @param {Float32Array | number[]} pcm
   * @param {{ sampleRate?: number, signal?: AbortSignal }} [options]
   * @returns {Promise<import('./index.js').TranscribedWord[]>}
   */
  async transcribe(pcm, { sampleRate = this.sampleRate, signal } = {}) {
    checkRate(sampleRate);
    const samples = Float32Array.from(pcm);
    const id = this.#nextId;
    const cancel = () => this.#worker.postMessage({ type: 'cancel', id });
    if (signal?.aborted) return [];
    signal?.addEventListener('abort', cancel, { once: true });
    try {
      const { words } = await this.#request(
        { type: 'stt_transcribe', pcm: samples, sampleRate },
        { transfer: [samples.buffer] },
      );
      return words;
    } finally {
      signal?.removeEventListener('abort', cancel);
    }
  }

  /** Stop the worker and free the model. Every pending request fails. */
  dispose() {
    if (this.#disposed) return;
    this.#disposed = true;
    this.#worker.terminate();
    this.#failAll(new Error('this GraphonSTT has been disposed'));
  }

  #failAll(error) {
    for (const handlers of this.#pending.values()) handlers.error({ message: error.message });
    this.#pending.clear();
  }

  #request(message, { onProgress, transfer = [] } = {}) {
    if (this.#disposed) return Promise.reject(this.#failure ?? new Error('this GraphonSTT has been disposed'));
    const id = this.#nextId++;
    return new Promise((resolve, reject) => {
      this.#pending.set(id, {
        progress: ({ file, loaded, total, cached }) => onProgress?.({ file, loaded, total, cached }),
        result: ({ value }) => {
          this.#pending.delete(id);
          resolve(value);
        },
        error: ({ message }) => {
          this.#pending.delete(id);
          reject(new Error(message));
        },
      });
      this.#worker.postMessage({ ...message, id }, transfer);
    });
  }
}

/**
 * One stream of audio on a `GraphonSTT`. Calls run in the order they are made.
 */
export class GraphonSession {
  #request;
  #id;
  #closed = false;

  /** The rate of the audio `push` takes, in Hz. */
  sampleRate;
  /**
   * The probability that the speaker stays silent for each of `GraphonSTT.inactivityWindows`,
   * after the last push or flush; empty before the first step and for a model without
   * end-of-turn heads.
   * @type {number[]}
   */
  inactivity = [];

  /** @private Use `GraphonSTT.session`. */
  constructor(request, id, sampleRate) {
    this.#request = request;
    this.#id = id;
    this.sampleRate = sampleRate;
  }

  /**
   * Feed mono samples in [-1, 1] at `sampleRate`, in pieces of any length. Resolves to the words
   * the model finished writing, which run `GraphonSTT.delay` behind the audio.
   *
   * @param {Float32Array | number[]} pcm
   * @returns {Promise<import('./index.js').TranscribedWord[]>}
   */
  push(pcm) {
    // Copied, so the caller's buffer stays usable, then transferred.
    const samples = Float32Array.from(pcm);
    return this.#run({ type: 'stt_push', pcm: samples }, [samples.buffer]);
  }

  /**
   * Bring out the last words of the audio pushed so far, by running the model's delay on
   * silence. The session carries on after it: a flush ends a turn, not the session.
   *
   * @returns {Promise<import('./index.js').TranscribedWord[]>}
   */
  flush() {
    return this.#run({ type: 'stt_flush' }, []);
  }

  /**
   * Whether the speaker has likely finished a turn: the longest window's probability of silence,
   * after the last push, is past `threshold`. Always false for a model without end-of-turn heads.
   */
  turnEnded(threshold = 0.5) {
    return (this.inactivity.at(-1) ?? 0) > threshold;
  }

  /** Free the session. */
  close() {
    if (this.#closed) return Promise.resolve();
    this.#closed = true;
    return this.#request({ type: 'stt_close', session: this.#id }, []).catch(() => {});
  }

  async #run(message, transfer) {
    if (this.#closed) throw new Error('this session is closed');
    const { words, inactivity } = await this.#request({ ...message, session: this.#id }, transfer);
    this.inactivity = inactivity;
    return words;
  }
}

function checkRate(sampleRate) {
  if (!(Number.isInteger(sampleRate) && sampleRate > 0)) {
    throw new TypeError(`sampleRate must be a positive whole number of Hz, got ${JSON.stringify(sampleRate)}`);
  }
}

/** What `resolveUrl` takes: a URL string, relative to the page or absolute, or a `URL`. */
function isUrl(url) {
  return typeof url === 'string' || url instanceof URL;
}

/** An absolute URL, since the worker resolves relative ones against its own script. */
function resolveUrl(url) {
  return globalThis.location ? new URL(url, globalThis.location.href).href : String(url);
}
