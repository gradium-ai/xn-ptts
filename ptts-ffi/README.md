# Phonon from C

Phonon has a C interface: one header, [`include/ptts.h`](include/ptts.h), and one library,
`libptts_ffi`. Any language that can call C can use it: C and C++, Flutter through `dart:ffi`,
C# and Unity, Go, Zig and others. The [Swift package](../ios/PhononTTS/README.md) and the
[Android Kotlin wrapper](../android/README.md) are both built on it. If you write a Swift or
Kotlin app, start with those guides instead.

The same calls run on one of two engines, chosen by the platform you build for:

| Platform | Engine | `ptts_new` loads | Compute units |
|---|---|---|---|
| Linux, Windows, Android | CPU | a checkpoint folder | `PTTS_UNIT_CPU` |
| macOS, iOS | Core ML | a Core ML bundle | `PTTS_UNIT_ANE` (the Neural Engine) or `PTTS_UNIT_CPU` |

On Apple platforms the library runs Core ML only, so it cannot load a checkpoint folder there.

The same library also transcribes speech, with Graphon on the CPU on every platform, or on Core ML on Apple:
[Speech to text](#5-speech-to-text).

## 1. Build the library

You need [Rust](https://rustup.rs). From the root of a checkout:

```sh
cargo build --release -p ptts-ffi
```

This writes the library to `target/release/`:

| Platform | Shared library | Static library |
|---|---|---|
| Linux | `libptts_ffi.so` | `libptts_ffi.a` |
| macOS | `libptts_ffi.dylib` | `libptts_ffi.a` |
| Windows | `ptts_ffi.dll`, with its import library `ptts_ffi.dll.lib` | `ptts_ffi.lib` |

The shared library is the simpler one to link. The static one also needs the system libraries it
uses, which this lists:

```sh
cargo rustc --release -p ptts-ffi --crate-type staticlib -- --print native-static-libs
```

The repository's `.cargo/config.toml` builds for the CPU of the machine you build on. Such a
library can crash on an older CPU. To ship it to other machines, set a baseline instead.
`RUSTFLAGS` replaces that file's setting. The release builds use `x86-64-v3` on x86-64,
`generic` on arm64 Linux and `apple-m1` on Apple silicon:

```sh
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release -p ptts-ffi
```

Phones and Apple apps have their own build scripts:

- **Android:** [`android/build.sh`](../android/build.sh) builds `libptts_ffi.so` for phones and
  the emulator. See the [Android guide](../android/README.md#1-build-the-library).
- **iOS and macOS apps:** [`ios/build-xcframework.sh`](../ios/build-xcframework.sh) builds
  `PhononCore.xcframework`: the static library and `ptts.h` for iPhone, the simulator,
  Apple-silicon Macs, Mac Catalyst and visionOS. Each
  [release](https://github.com/gradium-ai/xn-ptts/releases) has it prebuilt as
  `PhononCore.xcframework.zip`, so an Xcode project needs no Rust.

## 2. Get a model

The library never downloads. You give `ptts_new` a folder.

**Linux, Windows and Android** load a checkpoint folder, laid out as the model's Hugging Face
repo is:

| File | What it is |
|---|---|
| `config.json` | Required. The checkpoint's own model configuration; there is no fallback config. |
| `tokenizer.json` | The checkpoint's tokenizer. |
| `model.q8.gguf` or `model.safetensors` | The weights: q8_0 GGUF, or f32 safetensors. GGUF is used when both are there. |
| `voices/<name>.safetensors` or `embeddings/<name>.safetensors` | The voices, each named after its file. |
| `default-voice.safetensors` | Optional. Listed as the voice `default`, and spoken when no voice is set. |

With the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli), this
downloads the files the library needs from the default model's repo:

```sh
hf download gradium/phonon-31m-en config.json tokenizer.json model.q8.gguf default-voice.safetensors --local-dir phonon-31m-en
```

The [README](../README.md#model-setup) lists the other models. The Phonon 40m models are gated:
accept the terms on the model's Hugging Face page before you download them. To add a voice, put
its file in `voices/`, or, when that folder is read-only or replaced on updates, keep it anywhere
and load it with `ptts_add_voice`. It can come from the [voice catalog](../README.md#voices) or
from Gradium Studio.

**macOS and iOS** load a Core ML bundle. Each
[release](https://github.com/gradium-ai/xn-ptts/releases) has one for the default model, as
`phonon-31m-en-coreml.zip`. For another model, export a bundle with `export_coreml`, as the
[Swift guide](../ios/PhononTTS/README.md#1-build-the-two-pieces-that-are-not-in-the-source)
shows. Core ML compiles each model beside itself the first time it loads, so the folder must be
writable.

## 3. The interface

[`ptts.h`](include/ptts.h) has eleven calls for speaking:

| Call | What it does |
|---|---|
| `ptts_new(dir, unit, lang)` | Load the model folder. This is the slow call. |
| `ptts_voices(h)` | The voice names, as one block of NUL-separated strings. |
| `ptts_set_voice(h, name)` | Speak in one of them from now on. |
| `ptts_add_voice(h, name, path)` | Add a voice file from anywhere, replacing a voice of that name. A file made for another model is refused. Not on Core ML bundles yet. |
| `ptts_languages(h)` | The languages the model was trained for, in the same format. |
| `ptts_set_language(h, lang)` | Normalize text as `lang` from now on, with no reload. |
| `ptts_set_temperature(h, t)` | Sample at temperature `t` from now on. Higher varies more, 0 removes the randomness. |
| `ptts_set_seed(h, seed)` | Seed the sampling from now on. The seed stays until set again, so the same text gives the same take; another seed gives another. |
| `ptts_speak(h, text, callback, user, &result)` | Speak `text`, passing the audio to `callback` as it is made. |
| `ptts_last_error(h)` | Why the last call failed. Pass `NULL` after a failed `ptts_new`. |
| `ptts_free(h)` | Free the model. Nothing else does. |

Every binding follows the same rules:

- **Load once.** Keep one handle for the life of the app rather than one per sentence.
- **Calls block.** Make them off the UI thread, and from one thread at a time.
- **The audio is 24 kHz mono `float` in [-1, 1].** The callback runs on the thread that called
  `ptts_speak`, with one or more frames at a time. Return `false` from it to stop early. It must
  not call back into the same handle. Generation runs on its own threads with bounded buffers, so
  a callback that waits for playback pauses generation once those buffers fill.
- **`lang` is required.** `en`, `fr`, `de`, `es`, `pt`, `ar`, `hi`, `ko`, `pl`, `sv`, `fi`, `no`,
  `it`, `nl` and `ja` normalize numbers and symbols for that language, and `none` reads the text
  as written.
- **Errors.** `ptts_new` returns `NULL` on failure, and `ptts_speak`, `ptts_set_voice`,
  `ptts_add_voice`, `ptts_set_language` and `ptts_set_temperature` return `false`. Then `ptts_last_error` says why.
- **Strings from the library are borrowed.** Those from `ptts_voices`, `ptts_languages` and
  `ptts_last_error` belong to the library: copy them if you keep them. `ptts_add_voice` replaces
  the block of voice names.
- **Set the thread count** of the CPU engine with the `RAYON_NUM_THREADS` environment variable,
  before the first `ptts_new`. The default is one thread per core, which is usually more than one
  stream of speech can use. Measure on your target machines.

## 4. Call it

```c
#include "ptts.h"

static bool on_audio(const float *pcm, size_t n, void *user) {
    // Queue `n` samples for playback.
    return true; // false stops early
}

PttsHandle *h = ptts_new(model_dir, PTTS_UNIT_CPU, "en");
if (!h) {
    // ptts_last_error(NULL) says why.
}
PttsResult result;
if (!ptts_speak(h, "Hello from Phonon.", on_audio, NULL, &result)) {
    // ptts_last_error(h) says why.
}
ptts_free(h);
```

[`examples/speak.c`](examples/speak.c) is a complete program. It loads a model, picks a voice and
writes the speech to a WAV file as it is made. On Linux or macOS, build the library, then the
program, from the root of the checkout:

```sh
cargo build --release -p ptts-ffi
cc ptts-ffi/examples/speak.c -I ptts-ffi/include -L target/release -lptts_ffi \
    -Wl,-rpath,"$PWD/target/release" -o speak
./speak phonon-31m-en en "Hello from Phonon." speech.wav
```

On macOS, pass the Core ML bundle instead of the checkpoint folder. On Windows, link
`ptts_ffi.dll.lib` and put `ptts_ffi.dll` beside the program.

## 5. Speech to text

The `ptts_stt_` calls of [`ptts.h`](include/ptts.h) run Graphon, the speech-to-text model. It
runs on the CPU on every platform, or through Core ML on Apple, and takes audio as it arrives.

`ptts_stt_new` loads an export folder, and like `ptts_new` never downloads:

| File | What it is |
|---|---|
| `config.json` | Required. The export's own configuration. |
| `tokenizer.json` | The export's tokenizer. |
| `model.q8.gguf` and `gemimi.q8.gguf`, or `model.safetensors` and `gemimi.safetensors` | The weights. The transformers' linears run as q8_0 either way: read from the GGUF files when they are there, quantized at load otherwise. A Graphlet export has no `gemimi` file. |

On Apple platforms it also loads a Core ML bundle with CPU and Neural Engine compute units enabled. Make one from
a Graphon export, on any system; there is none for Graphlet:

```sh
cargo run --release -p ptts-coreml --example export_graphon --features gguf -- graphon-export graphon-coreml
```

The first load compiles the models into the bundle's folder, so that must be writable.

| Call | What it does |
|---|---|
| `ptts_stt_new(dir)` | Load the export folder or the bundle. This is the slow call. |
| `ptts_stt_sample_rate(h)` | The rate the model reads, in Hz. Other rates are resampled. |
| `ptts_stt_delay(h)` | Seconds the text runs behind the audio. |
| `ptts_stt_languages(h)` | The languages the export was made for, in the format of `ptts_voices`. |
| `ptts_stt_inactivity_windows(h, windows, capacity)` | The windows of the end-of-turn heads, in seconds. Returns how many there are, 0 without the heads. |
| `ptts_stt_session_new(h, sample_rate)` | Start a stream of audio at `sample_rate` Hz, or at the model's rate for 0. |
| `ptts_stt_push(s, pcm, n, callback, user)` | Feed audio, passing each word the model finishes to `callback`. |
| `ptts_stt_flush(s, callback, user)` | Bring out the last words of the audio pushed so far. |
| `ptts_stt_inactivity(s, probabilities, capacity)` | The probability that the speaker stays silent for each window, after the audio pushed so far. |
| `ptts_stt_last_error()` | Why the last `ptts_stt_` call on this thread failed. |
| `ptts_stt_session_free(s)` | Free the session. |
| `ptts_stt_free(h)` | Free the model. Sessions started on it stay valid until they are freed. |

The rules differ from speaking in a few places:

- **One model, a session per stream.** Load once, then start a session for each microphone or
  call. Sessions on one model can run on different threads; call each session from one thread at
  a time.
- **The audio is mono `float` in [-1, 1],** at the rate given to `ptts_stt_session_new`, in pieces
  of any length.
- **Words come late, and the last ones at a flush.** The callback gets each word once the model
  has written it, `ptts_stt_delay` behind the audio, with about where it starts and ends in the
  audio, in seconds. Its text is only valid during the call. When the speaker's turn ends, call
  `ptts_stt_flush`: it runs the delay on silence, which brings out the last words. The session
  carries on after it.
- **End of turn.** With an export that has end-of-turn heads, `ptts_stt_inactivity` gives, after
  each push, the probability that the speaker stays silent for each window. A turn has likely
  ended when the longest window's passes one half.
- **Set the thread count** with `RAYON_NUM_THREADS` before the first `ptts_stt_new`, as for
  speaking. One stream runs several times slower on one thread per core, the default, than on
  four.
- **Errors are per thread.** `ptts_stt_new` and `ptts_stt_session_new` return `NULL` on failure,
  and `ptts_stt_push` and `ptts_stt_flush` return `false`. Then `ptts_stt_last_error()`, on the
  same thread, says why.

```c
static void on_word(const char *text, double start_s, double end_s, void *user) {
    // Show or keep the word. Copy `text` to keep it.
}

PttsStt *h = ptts_stt_new(export_dir);
if (!h) {
    // ptts_stt_last_error() says why.
}
PttsSttSession *s = ptts_stt_session_new(h, 16000);
// As the microphone delivers each piece:
if (!ptts_stt_push(s, pcm, n, on_word, NULL)) {
    // ptts_stt_last_error() says why.
}
// When the speaker has finished:
ptts_stt_flush(s, on_word, NULL);
ptts_stt_session_free(s);
ptts_stt_free(h);
```

[`examples/transcribe.c`](examples/transcribe.c) is a complete program. It reads a 16-bit WAV
file, such as `speak` writes, feeds it a tenth of a second at a time, prints each word with its
times, and ends each turn's line when the end-of-turn heads say so. It builds as `speak.c` does:

```sh
cc ptts-ffi/examples/transcribe.c -I ptts-ffi/include -L target/release -lptts_ffi \
    -Wl,-rpath,"$PWD/target/release" -o transcribe
./transcribe graphon-export speech.wav
```

## Other languages

Load the library with your language's usual way of calling C, and declare the calls from
`ptts.h`. In Flutter that is `dart:ffi`; in C#, `[DllImport("ptts_ffi")]`; in Unity, a native
plugin; in Go, cgo. Three details matter in any language:

- `ptts_speak`, `ptts_set_voice`, `ptts_set_language`, `ptts_set_temperature`, `ptts_stt_push`,
  `ptts_stt_flush` and the audio callback use a C `bool`, which is one byte. JNA's `Boolean` and C#'s default `bool` are four bytes, and
  misread it. `ptts_set_seed` takes a 64-bit unsigned integer.
- `size_t`, in `PttsResult`, the audio callback and the `ptts_stt_` calls, is the size of a
  pointer. Map it to an unsigned
  pointer-sized integer, not a 32-bit one.
- A callback runs on the thread that made the call it was passed to, so make that call from a
  thread your runtime can run callbacks on.

The Swift package, the Kotlin wrapper and C are tested here. The other languages are not yet.
