# ptts-openai-server

A speech server compatible with OpenAI's audio API in both directions: text to speech with Phonon at `POST /v1/audio/speech`, and speech to text with Graphon at `POST /v1/audio/transcriptions`, so any client with an "OpenAI" setting and a custom base URL works unchanged. It serves either or both. It can also serve the [Wyoming protocol](#home-assistant), which Home Assistant uses for local voice services, in both directions too. For streaming over one WebSocket connection, use [`ptts-ws-server`](../ptts-ws-server) instead.

`--model` (`PTTS_MODEL`, or `--tts-model`) names the text-to-speech model, the default model when not set, and `none` serves no text-to-speech. `--asr-model` (`PTTS_ASR_MODEL`) names the speech-to-text model, a Graphon or Graphlet export: none by default, until a released one is the default. An endpoint of a direction the server has no model for answers 501.

## Docker

On first start the server downloads the default model and the catalog voices in its language and the checkpoint's, and logs nothing more until they are loaded:

```bash
docker run -p 8880:8880 -e PTTS_LANG=en -e PTTS_QUANT=q8 ghcr.io/gradium-ai/ptts-openai-server
```

To serve a local checkpoint instead, mount its folder and point `PTTS_MODEL` at it:

```bash
docker run -p 8880:8880 -v "$MODEL_DIR:/models:ro" \
  -e PTTS_MODEL=/models -e PTTS_LANG=en -e PTTS_QUANT=q8 \
  ghcr.io/gradium-ai/ptts-openai-server
```

The image contains the server and no model weights. It is built for `linux/amd64` and `linux/arm64`, and runs on the CPU; for a GPU, see [Vulkan](#vulkan). On an x86 CPU without AVX2 it runs a slower build made for such CPUs, and says so when it starts. Every model supplies its own `config.json` and `tokenizer.json`.

To serve another model from HF, set `PTTS_MODEL=hf://OWNER/MODEL@COMMIT_SHA`, for example `PTTS_MODEL=hf://gradium/phonon-40m-fr` with `PTTS_LANG=fr`. In a YAML file, quote Norwegian's code (`PTTS_LANG: "no"`) or write `nb`, since a bare `no` is YAML for false. Set `HF_TOKEN` for a gated or private repo. The Phonon 40m models are gated: accept the terms on the model's Hugging Face page first. The image uses `/home/phonon/.cache/huggingface` as its writable `HF_HOME`. The Hub Compose file mounts a named volume there, so downloads survive container replacement.

The Hub Compose file serves the default model, or the one `PTTS_MODEL` names:

```bash
export PTTS_LANG=en
# Optional: export PTTS_MODEL=hf://OWNER/MODEL@COMMIT_SHA, and HF_TOKEN for a gated or private repo.
docker compose -f ptts-openai-server/compose.hub.yaml up
```

Without `@COMMIT_SHA` the repo's `main` is used, so the cache retains files but does not freeze the checkpoint version. Set a commit for a fixed checkpoint.

The cache remains after `docker compose down`; `down --volumes` deletes it. Use `PTTS_IMAGE=ghcr.io/gradium-ai/ptts-openai-server:<version>` to select a release in either Compose file. First startup downloads and loads the checkpoint; follow progress with `docker compose -f ptts-openai-server/compose.hub.yaml logs -f`.

Every flag below has an environment variable, so the image is configured with `-e`. Additional voices can be mounted with `-v ./voices:/voices:ro -e PTTS_VOICE_DIR=/voices`. The server also serves the voices of a voice catalog that are in its language, `PTTS_LANG`, or in one the checkpoint's config lists. The catalog is [`gradium/phonon-voices`](https://huggingface.co/gradium/phonon-voices), downloaded on first start and cached, unless `PTTS_VOICE_CATALOG` names another: an `hf://owner/name[@revision]` repo, or a local JSONL file with one `{"name", "filename"}` object per line and `filename` relative to the catalog, such as `/voices/voices.jsonl`. An empty `PTTS_VOICE_CATALOG` serves only the checkpoint's voices. `PTTS_VOICE` (`--voice`) picks the voice of requests that name none, any of these in any case; left out, it is the checkpoint's own, which in the published checkpoints speaks English, so set it with any other `PTTS_LANG`. A name the server does not have stops it at startup, unless a voice failed to load, as catalog voices can offline: then it starts in the checkpoint's voice and logs a warning. [compose.yaml](compose.yaml) mounts the folder named by `MODEL_DIR`:

```bash
docker compose -f ptts-openai-server/compose.yaml up
```

With `-e PTTS_ASR_MODEL=hf://OWNER/MODEL` (or a mounted export folder) the image also transcribes, with q8_0 weights (`PTTS_ASR_QUANT`); `-e PTTS_MODEL=none` serves speech-to-text alone, and needs no `PTTS_LANG`.

To build the image yourself, from the repository root: `docker build -f ptts-openai-server/Dockerfile -t ptts-openai-server .`

### Vulkan

The `-vulkan` tags (`latest-vulkan`, `<version>-vulkan`, `main-vulkan`) are the same server built with the Vulkan backend, for a host whose GPU is stronger than its CPU. It runs text-to-speech on the GPU with f32 weights, so leave `PTTS_QUANT` unset: with q8 weights `PTTS_DEVICE=auto` runs on the CPU. For Graphon transcription on Vulkan, set `PTTS_ASR_DEVICE=vulkan` and use f32 weights. Pass the GPU into the container. On AMD or Intel, pass `/dev/dri`, with the host's `render` group, since the server does not run as root:

```bash
docker run -p 8880:8880 --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" \
  -e PTTS_LANG=en ghcr.io/gradium-ai/ptts-openai-server:latest-vulkan
```

On NVIDIA, install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), write its [CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html) description of the GPU once (again after a driver update), and pass the GPU by its CDI name. `--gpus all` is not enough: it leaves out files NVIDIA's Vulkan driver needs, and the server then falls back to the CPU.

```bash
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
docker run -p 8880:8880 --device nvidia.com/gpu=all -e PTTS_LANG=en ghcr.io/gradium-ai/ptts-openai-server:latest-vulkan
```

If no GPU starts, the server logs `vulkan failed to start, running on the CPU instead` and runs there, slower than the CPU image would, since that one uses q8. Set `PTTS_DEVICE=vulkan` to stop at startup instead. To build it yourself: `docker build -f ptts-openai-server/Dockerfile --target vulkan -t ptts-openai-server:vulkan .`. In the Compose files, set `PTTS_IMAGE` to a `-vulkan` tag and `PTTS_QUANT=f32`, and add the GPU to the service: `devices: [/dev/dri]` with `group_add` set to the `render` group's ID, or `devices: [nvidia.com/gpu=all]` for NVIDIA.

## Build and run

It needs two system libraries: libopus, and LAME 3.99 or later for MP3.

```bash
sudo apt-get install libopus-dev libmp3lame-dev pkg-config   # Debian, Ubuntu
brew install opus lame pkg-config                            # macOS

cargo run --release -p ptts-openai-server -- --model "$MODEL_DIR" --quant q8 --lang en
```

`--model` (`PTTS_MODEL`) names a checkpoint folder (or a `config.json` in one), or a Hugging Face repo as `hf://owner/name` or `hf://owner/name@revision`. Without it, the server loads the default model. The older `PTTS_CONFIG` and `PTTS_REVISION` still work but are deprecated.

It listens on `0.0.0.0:8880` (`--addr` to change it). There is no authentication, and each request can ask for up to 4096 characters of speech or 25 MB of audio. On a machine others can reach, bind to `--addr 127.0.0.1:8880` or put it behind a proxy that checks access. `--lang` is required to serve text-to-speech: it picks how numbers and symbols are spelled out. `--device auto` uses the GPU backend the binary was built with, if any, for text to speech; with quantized weights it stays on the CPU, and `--quant q8` runs on CUDA and Metal too when `--device` names one. Graphon runs on CUDA with f32 weights, and on the CPU otherwise, as Graphlet always does; `--asr-device metal` or `vulkan` selects that GPU in a build with the feature. Without `--asr-device`, recognition uses the CPU when `--device` is Metal or Vulkan, and follows `--device` otherwise. A GPU selected for recognition requires Graphon with f32 weights. A checkpoint whose config lists conditioners, such as `duration_delta`, takes their values with `--condition duration_delta=0.3` (repeatable, or `PTTS_CONDITION=duration_delta=0.3,num_speakers=1` in the environment); those not given take their defaults. `--gain-db 3` (`PTTS_GAIN_DB=3`) makes the speech 3 dB louder, with a limiter that keeps peaks below -1 dBFS so nothing clips; a negative value makes it quieter. `--help` lists the rest.

By default, one speech generation and one transcription run at a time, each direction counted apart. `--max-concurrent-requests N` (or `PTTS_MAX_CONCURRENT_REQUESTS=N`) sets a positive limit for each. Excess requests immediately receive HTTP 429 with OpenAI error code `server_busy`; retry when an active generation finishes. Slots are released after generation and worker cleanup, including after a disconnect or failure. Health, model, and voice endpoints remain available while generation is busy. On CUDA, the server records a CUDA graph of the flow LM's step for each concurrent speech generation at startup, about 25 MB of GPU memory each, so that every generation replays one.

## The OpenAI-compatible API

```bash
curl http://localhost:8880/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "tts-1", "input": "Hello from Phonon.", "voice": "default"}' \
  -o hello.mp3
```

Or with the OpenAI SDK, pointed at the server:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8880/v1", api_key="unused")
client.audio.speech.create(model="tts-1", voice="default", input="Hello.").write_to_file("hello.mp3")
```

| Field | What the server does |
|---|---|
| `input` | Required, up to 4096 characters. Long text is split at sentence ends. |
| `voice` | A voice of this server, in any case (`GET /v1/audio/voices` lists them), or `default`, which is also what a missing `voice` means: `--voice` (`PTTS_VOICE`) if set, else the checkpoint's default voice. Any other name, such as OpenAI's own `alloy`, is a 400 unless it is set as an [alias](#openai-clients). |
| `response_format` | `mp3` (the default), `opus`, `wav` or `pcm` (headerless 16-bit mono at 24 kHz). `aac` and `flac` are a 400. |
| `speed` | Only `1.0`: the model has no rate control yet, so other values are a 400. With `--ignore-speed`, any value from `0.25` to `4.0` is accepted and ignored. Values outside that range are always a 400. |
| `model`, `instructions`, `stream_format` | Accepted and ignored. The reply is always the audio bytes, streamed as they are generated. |
| `language` | Not OpenAI's: the language this request's text is normalized as, in place of `--lang`, one of the codes `--lang` takes, or `none`. For a checkpoint trained on several languages, such as `phonon-40m-multilingual`. |

Errors use OpenAI's shape, `{"error": {"message", "type", "param", "code"}}`, so client SDKs report them as usual. `GET /v1/models` names the loaded checkpoint and lists the `languages` its config declares. `GET /v1/audio/voices` answers `{"voices": [...], "aliases": {"alias": "voice"}}`: aliases are not in `voices`, so a client that offers that list offers only real voices. `GET /health` answers `{"status": "ok"}`. There is no authentication: an `Authorization` header is ignored. A failure after the audio has started can only cut the response short. Audio buffering is bounded through the model workers and HTTP response. A slow reader pauses generation; closing the response cancels generation and releases its workers. A client that stops reading for 30 seconds has its response ended and its slot freed. A streamed `wav` has no length in its header, which a few strict parsers reject; `mp3` or `pcm` suit those.

## Speech to text

```bash
curl http://localhost:8880/v1/audio/transcriptions -F file=@speech.wav -F model=whisper-1
```

Or with the OpenAI SDK:

```python
with open("speech.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="whisper-1", file=f).text)
```

| Field | What the server does |
|---|---|
| `file` | Required, up to 25 MB: WAV, MP3, FLAC, Ogg, MP4/M4A or any other format the decoder reads. The first channel is transcribed. |
| `response_format` | `json` (the default, `{"text"}`), `text`, `verbose_json` (with `duration`, `language`, `segments`, and `words` with their times when `timestamp_granularities[]` asks for them), `srt` or `vtt`. |
| `timestamp_granularities[]` | `segment` (the default) or `word`, or both, for `verbose_json`. Segments end at sentence ends and pauses. |
| `stream` | `true` answers with server-sent events, a `transcript.text.delta` for each word as the model writes it and `transcript.text.done` with the whole text, as OpenAI streams its own models' transcripts. |
| `language` | Checked against the language the export was made for: another one is a 400. |
| `model`, `prompt`, `temperature` | Accepted and ignored. |

The audio runs through the model as Graphon runs live, a fixed delay behind it, and a flush of silence at the end brings out the last words. Word times are where each word starts and about where it ends in the file.

## OpenAI clients

Some clients only offer OpenAI's own voice names, such as `alloy` or `nova`, and some always send a `speed`. By default the server rejects both, so a mistake is not hidden. Three settings make such clients work, and all are off unless set:

- `--openai-voices VOICE` (`PTTS_OPENAI_VOICES`) accepts every OpenAI voice name as `VOICE`, a voice of this server or `default`. A checkpoint voice with the same name as an OpenAI voice keeps its own name.
- `--voice-alias ALIAS=VOICE` (`PTTS_VOICE_ALIAS`, comma-separated) adds one name; repeatable. It wins over `--openai-voices` for the same name. An alias cannot be the name of a voice, and a voice it names must exist, or the server does not start.
- `--ignore-speed` (`PTTS_IGNORE_SPEED=true`) accepts a `speed` from `0.25` to `4.0` and speaks at the normal rate.

Aliases match in any case, like voice names. A name that is neither a voice nor an alias is still a 400. With Docker:

```bash
docker run -p 8880:8880 -v "$MODEL_DIR:/models:ro" \
  -e PTTS_MODEL=/models -e PTTS_LANG=en -e PTTS_QUANT=q8 \
  -e PTTS_OPENAI_VOICES=default -e PTTS_VOICE_ALIAS=nova=VOICE \
  -e PTTS_IGNORE_SPEED=true \
  ghcr.io/gradium-ai/ptts-openai-server
```

Here every OpenAI voice is the default voice, except `nova`, which is `VOICE`, one of `GET /v1/audio/voices`.

## Clients

- **Open WebUI:** Admin Settings, Audio, Text-to-Speech engine `OpenAI`, API base URL `http://<host>:8880/v1`, any API key. Set the voice to `default` or a voice from `/v1/audio/voices`.
- **Home Assistant:** use the [Wyoming protocol](#home-assistant), which needs no custom integration. The [sfortis/openai_tts](https://github.com/sfortis/openai_tts) integration also works: Custom endpoint, URL `http://<host>:8880/v1/audio/speech`, model `tts-1`. The voice list is read from `/v1/audio/voices`.
- **LiveKit Agents:** `openai.TTS(base_url="http://<host>:8880/v1", api_key="unused", model="tts-1", voice="default")`.
- **SillyTavern:** TTS provider "OpenAI Compatible", endpoint `http://<host>:8880/v1/audio/speech`, voices `default` or one from `/v1/audio/voices`. Leave the speed at 1, or start the server with `--ignore-speed`.

## Home Assistant

Home Assistant talks to local speech services over the Wyoming protocol. Set `--wyoming-addr` (or `PTTS_WYOMING_ADDR`) and the server answers it on that address as well as serving the HTTP API:

```bash
docker run -p 10200:10200 -e PTTS_LANG=en -e PTTS_QUANT=q8 \
  -e PTTS_WYOMING_ADDR=0.0.0.0:10200 \
  ghcr.io/gradium-ai/ptts-openai-server
```

Then, in Home Assistant, add the **Wyoming Protocol** integration with this machine's address and port `10200`. Phonon appears as a text-to-speech engine that you can pick in a voice assistant, and with `PTTS_ASR_MODEL` set, Graphon as a speech-to-text engine. On Home Assistant OS, the [Phonon app](https://github.com/gradium-ai/phonon-home-assistant) runs the server for you, and Home Assistant finds it on its own.

- **Language.** Home Assistant names a voice in each request but never a language, so each voice is listed in one language, and its text is read as that language. A voice catalog voice is listed in the catalog's language for it, and any other voice in `--lang`, which must not be `none`. With a checkpoint trained on several languages, such as `phonon-40m-multilingual`, one server serves the catalog voices of each. With a single-language checkpoint, run a second server for a second language.
- **Streaming.** Home Assistant sends an assistant's reply while it is still being written. The server speaks it a sentence at a time, so speech starts with the first sentence, not after the last.
- **Speech to text.** The audio runs through the model as Home Assistant sends it, and the transcript so far comes back while the user is still speaking, so the answer at the end is the flush of the last words, not the whole recording.
- **Busy server.** Wyoming requests share the HTTP API's `--max-concurrent-requests` slots for their direction. They wait for a free slot instead of failing.
- **Voices.** Home Assistant offers the voices the server lists, so [aliases](#openai-clients) apply to the HTTP API only. A `tts.speak` action without a `voice` option, and an assistant with no voice picked, names none: those get `--voice` (`PTTS_VOICE`), so set it to a voice in your language, such as `-e PTTS_LANG=de -e PTTS_VOICE=Jette`.
- **Volume.** Phonon speaks somewhat more quietly than some other engines. `--gain-db` (`PTTS_GAIN_DB`) raises the level without clipping, so announcements from different engines can play at one volume.
- **Access.** Like the HTTP API, the Wyoming port has no authentication. Publish it only on a network you trust.
