# Phonon and Graphon WebSocket server

The server speaks text with Phonon at `/speech/tts` and transcribes speech with Graphon at `/speech/asr`, each in the protocol of the hosted Gradium API, so clients written for that API (the Pipecat and LiveKit Gradium plugins, for instance) work against it by changing the URL. It serves either route or both.

```bash
# Text to speech, with the default model, downloaded on first start
cargo run --release -p ptts-ws-server -- --tts-quant q8 --lang en
# Speech to text alone
cargo run --release -p ptts-ws-server -- --tts-model '' --asr-model "$GRAPHON" --asr-quant q8_0
# Both, as a voice agent uses them
cargo run --release -p ptts-ws-server -- --tts-quant q8 --lang en --asr-model "$GRAPHON" --asr-quant q8_0
```

The server listens on `0.0.0.0:8080`; `--addr` changes the address. Building requires libopus (`apt-get install libopus-dev` or `brew install opus`).

Each route takes a model:

- `--tts-model` (or `--model`): a Phonon checkpoint folder, or a Hugging Face repo as `hf://owner/name[@revision]`. It defaults to the default model; `''` serves no text-to-speech. Serving it needs `--lang`.
- `--asr-model`: a Graphon or Graphlet export folder, or a Hugging Face repo the same way. There is no default yet; without one, the server serves no speech-to-text.

A route without a model answers each connection with an `error` of code 501 in its protocol, then closes it. Gated repos, such as the Phonon 40m models, need their terms accepted on the model's Hugging Face page, then `HF_TOKEN` set or `hf auth login`.

`--max-concurrent-requests N` limits the open WebSocket sessions on each route, counted apart: a voice agent holds one speech-to-text connection for the conversation and opens text-to-speech ones for its replies. It defaults to 1. Excess connections receive HTTP 429 before the WebSocket upgrade, with a message asking the client to retry after an active session closes. A session's slot is held for the entire connection, its model state kept between messages, and released after the session and its workers stop. Close connections when finished so other clients can connect. A session that sends no message for five minutes while none of its work is running gets an error with code 408 and is closed. A client that stops reading for 30 seconds is disconnected. The limit applies to connections, including those awaiting their first setup message. On CUDA, the server records a CUDA graph of the flow LM's step for each concurrent text-to-speech session at startup, about 25 MB of GPU memory each, so that every generation replays one.

## Text to speech: `/speech/tts`

`--tts-model hf://gradium/phonon-40m-fr` with `--lang fr` loads another model. The checkpoint supplies its config, tokenizer, weights, and voices. The server also offers the voices of the voice catalog [`gradium/phonon-voices`](https://huggingface.co/gradium/phonon-voices), downloaded on first start, or of the one `--voice-catalog` names (an `hf://` repo or a local `voices.jsonl`): those of every language the checkpoint's `config.json` lists plus `--lang`, or all of them with `--lang none`. A `--voice-dir` voice wins a name the catalog also has. `--voice-catalog ''` offers only the checkpoint's voices. `--tts-quant` (or `--quant`) and `--device` choose the weights and the device it runs on.

### Protocol

Messages are JSON text frames. In `ready`, `sample_rate` is the rate of the audio the session receives (48000 for `pcm_48000`, the model's rate for `pcm`, `wav` and `opus`), and `frame_size` the samples of one model frame at that rate.

1. Send `{"type": "setup", "output_format": "pcm", "voice": "Zoey", "lang": "pt"}` first. `output_format` is `pcm` (16-bit mono at the model's rate), `pcm_8000`, `pcm_16000`, `pcm_22050`, `pcm_24000`, `pcm_44100`, `pcm_48000`, `ulaw_8000` (or `mulaw_8000`), `alaw_8000`, `wav` or `opus`. Leave out `voice` for the default voice. `lang` is optional and takes the same values as `--lang`, including `none`: without it (or with an empty value) the session uses `--lang`. A `lang` the checkpoint does not list is logged as a warning and the session continues. The server answers `{"type": "ready", "sample_rate": ..., "frame_size": ..., ...}`, or an `error`.
2. Send text with `{"type": "text", "text": "..."}`. Text is buffered, up to 4096 characters.
3. `{"type": "flush", "flush_id": 1}` speaks the buffered text. The server answers with `audio` messages, then `{"type": "flushed", "flush_id": 1}`. The session stays open.
4. `{"type": "end_of_stream"}` speaks the rest, answers `{"type": "end_of_stream"}` and ends the session.

Audio arrives as `{"type": "audio", "audio": "<base64>", "start_s": ..., "stop_s": ..., "stream_id": ...}`. Errors are `{"type": "error", "message": ..., "code": ...}`, with codes 400, 404, 408, 500 and 501. 404 means the voice does not exist; a `lang` that cannot be parsed is a 400.

A setup can also name its voice with `voice_id`, which wins over `voice`: a voice's name, or the `voice_id` the voice catalog gives it, the id the hosted Gradium API knows the voice by. Clients written for that API send one.

The server also offers the catalog voices of every language the checkpoint's `config.json` lists, plus those of `--lang` (all of them with `--lang none`), from the voice catalog [`gradium/phonon-voices`](https://huggingface.co/gradium/phonon-voices), or the one `--voice-catalog` names. `--voice-catalog ''` offers only the checkpoint's voices.

`--lang` is the language text is normalized as for sessions that send no `lang` in `setup` (`none` serves the text as written). A session can send its own `lang`, which only changes text normalization, since the checkpoint has no language input; any voice can read any language.

## Speech to text: `/speech/asr`

The model is a Graphon or Graphlet export (`config.json`, the weights and `tokenizer.json`, see `graphon/README.md`). Graphon runs on CUDA with f32 weights in a `cuda` build (`--device auto` or `cuda`), and on the CPU otherwise, as Graphlet always does. On the CPU, `--asr-quant q8_0` runs it with q8_0 weights, faster than the default `f32`: from the export's q8_0 GGUF files when it has them, quantized at load otherwise. A single stream runs faster on a few threads than on all of them: set `RAYON_NUM_THREADS` to the number of performance cores or fewer.

With the Pipecat Gradium plugin:

```python
from pipecat.services.gradium.stt import GradiumSTTService

stt = GradiumSTTService(api_key="local", api_endpoint_base_url="ws://localhost:8080/speech/asr")
```

With the LiveKit Gradium plugin:

```python
from livekit.plugins import gradium

stt = gradium.STT(model_endpoint="ws://localhost:8080/speech/asr", api_key="local")
```

Both end a turn on the model's voice activity heads. For an export without them (no `vad` in its `config.json`), turn that off in the plugin (LiveKit: `vad_bucket=None`) and end turns another way, for instance with a separate VAD.

### Protocol

Messages are JSON text frames with a `type`.

Client to server:

| `type` | Fields | |
|---|---|---|
| `setup` | `input_format`, `json_config`, `model_name`, `log_level` | First message. `input_format` is `pcm` (s16le mono at 24 kHz), `pcm_8000`, `pcm_16000`, `pcm_22050`, `pcm_24000`, `pcm_44100`, `pcm_48000`, `ulaw_8000` (or `mulaw_8000`), `alaw_8000`, `wav` (the default: a WAV stream, header first, 16-bit or float samples at any rate, the channels averaged) or `opus` (an Ogg Opus stream). Audio at another rate than 24 kHz is resampled. `json_config` is an object, or the same as a string; see below. `model_name` is echoed in `ready`. With `log_level` (`debug`, `info`, `warning` or `error`), the server sends `log` messages from that level up. |
| `audio` | `audio` | Base64 of the audio, in chunks of any length. |
| `flush` | `flush_id` | Bring out the words the model still holds for the audio sent so far; answered with `flushed`. The stream carries on. |
| `end_of_stream` | | No more audio. |

Server to client:

| `type` | Fields | |
|---|---|---|
| `ready` | `request_id`, `model_name`, `model_ext` (the export: its repo or folder name), `sample_rate` (24000), `frame_size` (1920), `delay_in_frames`, `text_stream_names` | Answer to `setup`. |
| `step` | `step_idx`, `step_duration_s` (0.08), `total_duration_s`, `vad` | One per 80 ms frame of the client's audio, in order. `total_duration_s` is where the frame ends in that audio. `vad` lists `{"horizon_s", "inactivity_prob"}` for each of the model's voice activity heads, the probability that no speech follows within the horizon, and is empty without them. |
| `text` | `text`, `start_s`, `stream_id` (0) | A word (sometimes a few short ones), once the model has written it, `delay_in_frames` frames after it was spoken. |
| `end_text` | `stop_s`, `stream_id` (0) | Right after each `text`: about where the word ends. |
| `flushed` | `flush_id` | Answer to `flush`, after the words it brought out. |
| `log` | `level`, `message` | A warning about the setup, such as `json_config` keys this server does not use. |
| `error` | `code`, `message` | 400 for a bad request, 408 for an idle session, 500 for an inference failure, 501 when the server has no speech-to-text model. Setup errors leave the session waiting for another `setup`. |
| `end_of_stream` | | After the client's `end_of_stream` and the last words; the server then closes the connection. |

`json_config` keys: `additional_flush_frames` (0 to 80; by default the model's own, which brings out every word) sets the silence a flush runs past the delay; `initial_silence_frames` (0 to 50, default 2) the silence the stream starts on; `language` is checked against the language the export was made for, and a mismatch only warns, since an export's language is fixed. Every other key is ignored with a warning.

### Flushing

A word arrives as `text` `delay_in_frames` frames after it was spoken, so when the speaker stops, their last words are still inside the model. `flush` gets them out by running that delay and `additional_flush_frames` more on silence through the stream, then answers `flushed`. The silence is the server's, not the client's: its frames get no `step`, and every `step_idx`, `total_duration_s`, `start_s` and `stop_s` leaves it out, so they keep counting the client's audio only. A voice agent flushes when the voice activity says the speaker has stopped, and ends the turn on `flushed`. `end_of_stream` runs the same silence, then answers `end_of_stream` and closes.

Inference runs on a blocking thread per session. Audio arriving faster than the model consumes it is held in a bounded queue, after which the server stops reading the socket, so a client streaming a file faster than real time is slowed to the model's speed.

## Voice agents

[`examples/livekit`](examples/livekit/README.md) is a LiveKit voice agent on this server, through the Gradium plugin: speech and recognition on this machine, with a local LLM.
