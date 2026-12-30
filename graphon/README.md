# graphon

Streaming speech-to-text on `xn`: a Gemimi encoder (Mimi's SEANet encoder and encoder
transformer, with a latent head instead of the downsampling) feeds one 2048-wide latent frame per
80 ms step into a Qwen3-style text decoder (the trunk), which emits one text token per step a
fixed delay behind the audio.

The crate also runs Graphlet, a much smaller model with the same token stream (see
[Graphlet](#graphlet)). `transcribe` and `bench` take either kind of export and tell them apart by
their `config.json`.

Each stream transcribes one audio stream, and any number of streams can share a loaded model.
Graphon runs on the CPU or, with float32 weights, on CUDA, Metal or Vulkan (`--features cuda`,
`metal` or `vulkan`); Graphlet runs on the CPU.

```rust
let checkpoint = Checkpoint::locate("hf://owner/name", Weights::Q8)?;
let model = Arc::new(Graphon::<xn::quantized::Q80F32>::load(&checkpoint, xn::CPU)?);
let mut stream = model.stream()?;
let tokens = stream.push(&pcm)?;
```

## Exports

An export is a folder of `config.json`, `model.safetensors` (the trunk), `gemimi.safetensors`
(the encoder, float32) and `tokenizer.json` (the SentencePiece pieces). The trunk's two constant
inputs, the initial audio token's embedding and the sum of the conditioners, are precomputed in
`model.safetensors`, so a checkpoint's conditions are fixed when it is exported; `config.json`
records them under `conditions`.

The weights can also be stored as q8_0 GGUF files, `model.q8.gguf` and `gemimi.q8.gguf`,
which the `quantize` example writes from the float ones. They hold exactly the weights a q8_0
model quantizes at load, the feed-forward layers already padded, and the rest as stored (the
SEANet convs float32), so a q8_0 model loads the same weights from either, the GGUF files being a
smaller download:

```
cargo run -r -p graphon --example quantize -- <export>
```

`checkpoint::Checkpoint::open` finds an export in a folder, and `Checkpoint::locate` in a folder
or, with the `hub` feature, in a Hugging Face repo named `hf://owner/name[@revision]`, downloaded
to the Hugging Face cache as Phonon's checkpoints are. `Weights` says which files to take when
an export has both kinds; each falls back to the other. `checkpoint.arch` tells the two models
apart.

## Command line

The `graphon` command transcribes audio files, or live audio on standard input:

```
cargo install graphon --locked --features cli     # add accelerate on macOS, or a GPU feature
graphon --model <export> speech.wav               # the text, on one line
graphon --model <export> a.wav b.flac             # one line per file, after its name
graphon --model <export> --words speech.mp3       # a line per word: start, end, word
arecord -q -f S16_LE -r 16000 -c 1 -t raw | graphon --model <export> -
```

`--model` takes a folder or an `hf://` repo. Files can be in any common format, at any rate. `-`
reads raw 16-bit little-endian mono samples at `--rate` Hz (16000 by default) and prints each
word as the model writes it. With a model that has end-of-turn heads, a turn's last words come
out once the speaker has finished it, and each turn gets a line of its own.

`--quant q8_0` quantizes the transformers' linears, or reads the GGUF files when the export has
them; Graphon's SEANet convs always stay float32. `--device auto` runs Graphon on CUDA with f32
weights in a build with the `cuda` feature, and everything else on the CPU. `--device metal` and
`--device vulkan`, in builds with those features, run Graphon with f32 weights on those GPUs;
`auto` does not pick them. A GPU refuses q8_0 weights and Graphlet. `--threads` defaults to four
at most: one stream gets slower, not faster, with a thread per core.

## Transcribe

The `transcribe` example is the stream used directly, for development: it also writes each
step's voice activity with `--vad`.

```
cargo run -r -p graphon --features accelerate --example transcribe -- \
    --model <export> [--quant q8_0] a.wav b.flac
```

## Live transcription

`transcriber::Transcriber` is what frontends use, as Phonon's are built on `ptts::synth::Synth`:
either model on whichever backend it runs on (`Transcriber::load` with the weights and a
`ptts::synth::DeviceKind`: CUDA, Metal or Vulkan for Graphon with f32 weights, the CPU
otherwise), and `Session`s on it. A session takes audio in pieces of any length and reports each step's voice
activity and each word with its start and end in that audio. It takes the model's rate, or with
the `audio` feature any rate (`SessionOptions::sample_rate`), resampled as it arrives. Its `flush`
runs the model's delay on silence so that the last words come out, and the session carries on
after it. The silence it runs, a little at the start and that of each flush, is its own: no step
is reported for it and every time leaves it out. The WebSocket and OpenAI-compatible servers
run their speech-to-text on it, and so does `ptts.STT` in Python.

With the `webgpu` feature, `Transcriber::load_webgpu` runs Graphon on xn's WebGPU backend, which is
what the browser package does. A browser's GPU results can only be awaited, so there the sessions
are driven with `session_async`, `push_async` and `flush_async`.

## The token stream

Both models' streams implement `SpeechStream`, for code that runs either. `push` takes audio
and returns one token per complete 80 ms step; `flush` feeds the silence that brings out the
last words. Besides text pieces the stream holds two control tokens (`is_text` is false for
both):

- `text.padding_id`: nothing new this step.
- `text.end_of_padding_id`: a word starts; its pieces follow.

A word's marker comes `delay_steps` steps after the word starts in the audio, so its start time
is `(step - delay_steps) * 80 ms`. Words have no end marker, and the model has no end-of-turn
token: a run of padding after the last word is the only sign of silence, unless the checkpoint
has voice activity heads.

`words::Words` reads the stream one token per step and returns each word once it is closed (by
the next marker, by padding, or by `Words::close` at the end), with the step of its marker and of
its close. The model writes a word's pieces as it is spoken, so `end_step - delay_steps` is about
where the word ends. A marker sometimes covers a few short words.

## End of turn

A checkpoint trained with voice activity heads (`vad` in its `config.json`) also gives, after
every step, the probability that the speaker stays silent for each of a few windows:
`SpeechStream::inactivity`, in the order of `Vad::windows`. The heads read a mix of some trunk
layers' outputs and leave the text alone. As in the serving API, a turn has ended when the
probability for a long window passes a threshold, 0.5 to start with. `Stream::set_vad(false)`
skips them.

`transcribe --vad <dir>` writes each file's probabilities, one row per step, to
`<dir>/<stem>.tsv`.

## Graphlet

`graphlet::Graphlet` is a small model on 16 kHz audio. Its encoder is a Conformer on log-mel
features: two strided convolutions bring the 100 Hz mel frames to 25 Hz, and pairs of its output
frames make one latent frame per 80 ms step. Its text decoder has the trunk's layers. Both
run a few unique blocks many times, each run with its own caches, joined by static
hyper-connections; a `schedule` in `config.json` gives the block of each run.

An export is a folder of `config.json` (`lm`, `encoder` and `frontend` sections),
`model.safetensors` (everything, the front end's window and mel filters included) and
`tokenizer.json`. As with Graphon, the conditions are fixed at export.

The stream works as Graphon's (the same `SpeechStream`, control tokens and delay),
except that the front end reads one sample past a step's audio: a step runs on the push after
the one that completes its audio, or on the flush. `Stream::encode` and `Stream::step` are the
two halves of `push`, for a caller that wants to time or schedule them apart. Graphlet runs on
the CPU only.

Both text decoders pad their feed-forward width with zero units to a multiple of 32 at load
(the GGUF files store it padded), which changes nothing but lets `q8_0` quantize any width.

## Benchmark

```
cargo run -r -p graphon --features accelerate --example bench -- \
    --model <export> --threads 1 --quant q8_0 --encoder-quant q8_0
```

It reports the time per step of each stage (for Graphon: SEANet, encoder transformer, latent
head, trunk, and the voice activity heads when the export has them; for Graphlet: encoder and
text decoder) against the 80 ms a step has in real time, the time to
flush the last words, and the real-time factor. With Graphon, `--encoder-chunk N` encodes N
steps per encoder call, as a caller holding buffered audio could.

## Test

`cargo test -p graphon` checks Graphon's ring-buffer encoder transformer against ptts's Mimi
transformer and verifies that Graphlet's streaming encoder gives the same latent frames however
the audio is cut into pieces. Both checks use small, deterministic weights generated in memory
by default, including in CI. Set either variable to run that check on an export instead.

```
GRAPHON_MODEL=<graphon export> GRAPHLET_MODEL=<graphlet export> cargo test -r -p graphon
```

With the `metal` or `vulkan` feature, `--test gpu_matches_cpu` compares Graphon on that GPU with
the CPU: every stage of the model step by step, then whole sessions. It uses a tiny generated
export, or `GRAPHON_MODEL`.
