# Graphon on Qualcomm NPUs

Tools that export a Graphon checkpoint for QNN's HTP backend, and the `graphon` command in
`qnn/runner` that streams audio through the result. Android apps use the same runner through the
[library](#android) in `qnn/android/graphon`. Graphlet and the voice activity heads are not covered.

**Status:** on the Arduino VENTUNO Q (QCS8275, Hexagon v75, QAIRT 2.51), the NPU writes the same
words at the same times as the `graphon` crate on two English clips, of 9 s and 38 s. No other SoC
has been tried, and accuracy has not been measured on a larger set.

| VENTUNO Q | |
|---|---|
| Time per second of audio | 0.23 to 0.26 s (about 4x real time) |
| NPU time per 80 ms step | encoder 9.5 ms, trunk 7.3 ms |
| Load, files cached | 0.8 to 0.9 s |
| Peak memory (RSS) | 602 MB |
| Context binary | 604 MB |

## Export

```sh
uv run qnn/graphon/export.py <export> out
QAIRT_ROOT=/path/to/qairt/2.51.0.260929 qnn/graphon/compile.sh out QCS8275 v75 57
```

`export.py` reads the float weights and writes two graphs, `encoder.onnx` (80 ms of audio to a
latent frame) and `trunk.onnx` (the latent and the previous token to the text logits), with
`metadata.json`, `tokenizer.json` and `text_embedding.bin`. `compile.sh` compiles both into one
context binary for a SoC and lists it in `metadata.json`; run it once per SoC. It works locally,
without Qualcomm AI Hub, since Graphon's weights are not public. The check above ran it on Ubuntu
22.04 x86-64 with Python 3.10, `onnx` 1.16.1 and `numpy` below 2. The SDK's "unexpected
GraphHtpSettings option 66" message is harmless.

A bundle for a device is `metadata.json`, `tokenizer.json`, `text_embedding.bin` and the
`graphon-<soc>.bin` files. The top of `export.py` describes the graphs' inputs and outputs.

## Run

Build `qnn/runner` as for Phonon, then:

```sh
graphon --bundle out --soc-model QCS8275 --lib-dir <QNN libraries> [--words] speech.wav
```

Audio is mono 16-bit at 24 kHz, a WAV file or raw samples on standard input with `-`. The runner
does not resample. `--backend cpu` runs the fp32 graphs `compile.sh ... cpu` writes, to check a
bundle without an NPU.

The runner owns the stream's state: the two attention caches, as rings that a stream of any length
goes round, and the convs' past input. Host buffers are fp16, shared with the NPU.

## Android

`qnn/android/graphon` is a Kotlin library over the runner, for Android 12 or newer on ARM64. It is
not published, and the Phonon library does not include it: `-PgraphonQnn=true` builds it alone.
It needs the same tools as [Phonon's](../android/README.md#build-the-package), without Rust.
The Arm64 AAR was built and inspected with NDK 29 and QAIRT 2.51. The Kotlin and JNI streaming
tests ran on the host. Loading and running the AAR on a Snapdragon phone still needs verification.

```sh
cd qnn/android
QAIRT_ROOT=/path/to/qairt/2.51.0.260929 ./gradlew :graphon:assembleRelease -PgraphonQnn=true
```

Add `graphon/build/outputs/aar/graphon-release.aar` to an app, with the runtime it loads. The
runtime's DSP libraries must be extracted files:

```kotlin
android { packaging { jniLibs { useLegacyPackaging = true } } }
dependencies {
    implementation(files("libs/graphon-release.aar"))
    implementation("com.qualcomm.qti:qnn-runtime:2.51.0")
}
```

Load once on a worker thread, then run one session at a time:

```kotlin
val graphon = Graphon.load(context, File(bundleDirectory))
val session = graphon.session()
while (recording) {
    // Mono floats in [-1, 1] at graphon.sampleRate, 24 kHz. The library does not resample.
    for (word in session.push(readAudio())) show(word.text, word.start, word.end)
}
session.finish().forEach { show(it.text, it.start, it.end) }
graphon.close()
```

`push` returns the words finished so far and `finish` the last ones, with their times in seconds
from the session's start. After a session error, the model can start a new session. The bundle must list the
phone's `Build.SOC_MODEL` in `soc_models`. On another phone `load` fails: there is no CPU fallback.
To run on the CPU, use [`android/Graphon.kt`](../../android/README.md) with a normal export.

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

With `--keep DIR`, the same bundle, audio and words check the Android library on this machine's JVM:
its Kotlin API and JNI layer, on ONNX Runtime. It needs a JDK and the Android SDK, and not QAIRT.
Without the two variables only the session's rules are tested, on a fake model.

```sh
cmake --build build/qnn --target graphon_jni
cd qnn/android
GRAPHON_TEST_DIR=DIR GRAPHON_JNI_DIR=<absolute path of build/qnn> \
  ./gradlew :graphon:testDebugUnitTest -PgraphonQnn=true
```
