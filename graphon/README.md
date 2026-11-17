# graphon

Streaming speech-to-text on `xn`: a Gemimi encoder (Mimi's SEANet encoder and encoder
transformer, with a latent head instead of the downsampling) feeds one 2048-wide latent frame per
80 ms step into a Qwen3-style text decoder (the trunk), which emits one text token per step a
fixed delay behind the audio.

One stream at a time, on the CPU. `transcribe` also runs on CUDA (`--features cuda`,
`--device cuda`, float32 weights).

## Exports

An export is a folder of `config.json`, `model.safetensors` (the trunk), `gemimi.safetensors`
(the encoder, float32) and `tokenizer.json` (the SentencePiece pieces). The trunk's two constant
inputs, the initial audio token's embedding and the sum of the conditioners, are precomputed in
`model.safetensors`, so a checkpoint's conditions are fixed when it is exported; `config.json`
records them under `conditions`.

## Transcribe

```
cargo run -r -p graphon --features accelerate --example transcribe -- \
    --model <export> [--quant q8_0] a.wav b.flac
```

`--quant q8_0` quantizes the transformers' linears; the SEANet convs always stay float32.
`--tokens` also prints every step's token.

## The token stream

`Stream::push` takes audio and returns one token per complete 80 ms step; `Stream::flush` feeds
the silence that brings out the last words. Besides text pieces the stream holds two control
tokens (`Stream::is_text` is false for both):

- `text.padding_id`: nothing new this step.
- `text.end_of_padding_id`: a word starts; its pieces follow.

A word's marker comes `delay_steps` steps after the word starts in the audio, so its start time
is `(step - delay_steps) * 80 ms`. Words have no end marker, and the model has no end-of-turn
token: a run of padding after the last word is the only sign of silence, unless the checkpoint
has voice activity heads.

## End of turn

A checkpoint trained with voice activity heads (`vad` in its `config.json`) also gives, after
every step, the probability that the speaker stays silent for each of a few windows:
`Stream::inactivity`, in the order of `Vad::windows`. The heads read a mix of some trunk layers'
outputs and leave the text alone. As in the serving API, a turn has ended when the probability
for a long window passes a threshold, 0.5 to start with. `Stream::set_vad(false)` skips them.

`transcribe --vad <dir>` writes each file's probabilities, one row per step, to
`<dir>/<stem>.tsv`.

## Benchmark

```
cargo run -r -p graphon --features accelerate --example bench -- \
    --model <export> --threads 1 --quant q8_0 --encoder-quant q8_0
```

It reports the time per step of each stage (SEANet, encoder transformer, latent head, trunk,
and the voice activity heads when the export has them)
against the 80 ms a step has in real time, the time to flush the last words, and the real-time
factor. `--encoder-chunk N` encodes N steps per encoder call, as a caller holding buffered audio
could.

## Test

```
GRAPHON_MODEL=<export> cargo test -r -p graphon
```

checks the ring-buffer encoder transformer against ptts's Mimi transformer on the export's
weights. Without `GRAPHON_MODEL` it is skipped.
