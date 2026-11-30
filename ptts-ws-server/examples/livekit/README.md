# A local LiveKit voice agent

A [LiveKit Agents](https://docs.livekit.io/agents/) voice agent whose speech runs on this
machine: Phonon speaks and Graphon listens, both served by `ptts-ws-server`. The server speaks
the Gradium API's WebSocket protocol, so the agent uses the regular Gradium plugin
(`livekit-plugins-gradium`) pointed at `ws://localhost:8080`. The LLM is any server with an
OpenAI-compatible API; below it is llama.cpp's `llama-server`.

The text-to-speech is wrapped in LiveKit's `tts.StreamAdapter`. The server speaks the text it
holds only at a flush or at the end of the stream, so the adapter sends the LLM's reply one
sentence at a time, and the first sentence is spoken while the LLM writes the rest.

Graphon's voice activity heads decide when the user's turn ends (`turn_detection="stt"`), and
Silero's VAD lets the user interrupt the agent.

## Start the servers

Each in its own terminal, from the repository root for the first.

The speech server, with Phonon for speech and Graphon for recognition:

```bash
RAYON_NUM_THREADS=4 cargo run --release -p ptts-ws-server --features accelerate -- \
  --tts-quant q8 --lang en --max-concurrent-requests 4 \
  --asr-model "$GRAPHON" --asr-quant q8_0
```

`$GRAPHON` is a Graphon export with voice activity heads (`vad` in its `config.json`), a
folder or an `hf://` repo, which the plugin ends turns on. `accelerate` is for macOS; leave it
out elsewhere. `RAYON_NUM_THREADS` keeps the server to a few threads, which run a single stream
faster than all of them: set it to the number of performance cores or fewer. A voice agent
holds one recognition connection for the conversation, and one speech connection per reply,
more than one while a reply is interrupted.

The LLM, on port 8082 (the agent's own health check takes 8081):

```bash
llama-server -hf unsloth/Qwen3-4B-Instruct-2507-GGUF:Q4_K_M --port 8082 --jinja
```

`brew install llama.cpp` installs it; any OpenAI-compatible server works, with `LLM_BASE_URL`
and `LLM_MODEL` set to its address and model.

## Talk to it

With this computer's microphone and speaker, no LiveKit server needed:

```bash
cd ptts-ws-server/examples/livekit
uv run agent.py console
```

In a browser, through a LiveKit server: start one in development mode (`brew install livekit`,
then `livekit-server --dev`). Development mode has a fixed key pair, `devkey` and `secret`,
which both the agent and the `lk` command read from the environment:

```bash
export LIVEKIT_URL=ws://localhost:7880 LIVEKIT_API_KEY=devkey LIVEKIT_API_SECRET=secret
uv run agent.py dev
```

Then join a room from the [Agents Playground](https://agents-playground.livekit.io) with a
token from `lk token create --join --room test --identity me --valid-for 24h`, server URL
`ws://localhost:7880`.

### With an unreleased plugin

Until a release of `livekit-plugins-gradium` asks the server for 48 kHz audio by name, which
this server needs since its `pcm` is the model's own rate, run the plugin from a checkout of
[livekit/agents](https://github.com/livekit/agents) that does:

```bash
uv run --with-editable "$AGENTS_DIR/livekit-plugins/livekit-plugins-gradium" agent.py console
```

## Settings

| Variable | Default | |
|---|---|---|
| `PTTS_SERVER` | `ws://localhost:8080` | The speech server |
| `PTTS_TTS_URL`, `PTTS_ASR_URL` | `$PTTS_SERVER/speech/tts`, `$PTTS_SERVER/speech/asr` | Each route on its own |
| `PHONON_VOICE` | the plugin's default | A voice of the server, by name or voice ID |
| `LLM_BASE_URL` | `http://localhost:8082/v1` | The LLM server |
| `LLM_MODEL` | `local` | The model name sent to it |

The same agent runs on the Gradium API with `PTTS_TTS_URL=wss://api.gradium.ai/api/speech/tts`,
`PTTS_ASR_URL=wss://api.gradium.ai/api/speech/asr` and `GRADIUM_API_KEY` set.
