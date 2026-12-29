# Graphon on Qualcomm NPUs

Tools that export a Graphon checkpoint for QNN's HTP backend, and the `graphon` command in
`qnn/runner` that streams audio through the result. Graphlet, the voice activity heads and an
Android library are not covered.

**Status:** the exported graphs and the streaming loop match the `graphon` crate on ONNX Runtime.
They have not run on a Snapdragon device yet, so there are no speed or accuracy numbers for the
NPU.

## Export

```sh
uv run qnn/graphon/export.py <export> out
QAIRT_ROOT=/path/to/qairt/2.51.0.260929 qnn/graphon/compile.sh out SM8750 v79 69
```

`export.py` reads the float weights and writes two graphs, `encoder.onnx` (80 ms of audio to a
latent frame) and `trunk.onnx` (the latent and the previous token to the text logits), with
`metadata.json`, `tokenizer.json` and `text_embedding.bin`. `compile.sh` compiles both into one
context binary for a SoC and lists it in `metadata.json`; run it once per SoC. It works locally,
without Qualcomm AI Hub, since Graphon's weights are not public.

A bundle for a device is `metadata.json`, `tokenizer.json`, `text_embedding.bin` and the
`graphon-<soc>.bin` files. The top of `export.py` describes the graphs' inputs and outputs.

## Run

Build `qnn/runner` as for Phonon, then:

```sh
graphon --bundle out --soc-model SM8750 --lib-dir <QNN libraries> [--words] speech.wav
```

Audio is mono 16-bit at 24 kHz, a WAV file or raw samples on standard input with `-`. The runner
does not resample. `--backend cpu` runs the fp32 graphs `compile.sh ... cpu` writes, to check a
bundle without an NPU.

The runner owns the stream's state: the two attention caches, as rings that a stream of any length
goes round, and the convs' past input. Host buffers are fp16, shared with the NPU.

## Test

`test_export.py` compares the runner, on ONNX Runtime, with the `graphon` command: both must write
the same words at the same times. Without arguments it uses a small random checkpoint, as CI does;
give it an export and a WAV file to check real weights.

```sh
cargo build --release -p graphon --features cli --bin graphon
cmake -S qnn/runner/tests -B build/qnn -DONNXRUNTIME_ROOT=<ONNX Runtime release folder>
cmake --build build/qnn --target graphon_onnx
uv run qnn/graphon/test_export.py --reference target/release/graphon --runner build/qnn/graphon_onnx
```

ONNX Runtime computes in fp32 and the HTP in fp16. The trunk's activations reach about 450, whose
square is past fp16's range, so its RMS norms scale their input down first.
