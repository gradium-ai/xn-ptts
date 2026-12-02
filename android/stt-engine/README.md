# Graphon as an Android speech recognizer

This app makes Graphon a system speech recognizer: an Android `RecognitionService`. With an
export imported, apps that recognize speech through Android's `SpeechRecognizer` can use it,
on the phone and offline: those that use the phone's default recognizer once it is chosen as the
voice input, and any app that asks for this service by name.

It runs on the CPU through the same `libptts_ffi.so` and [`Graphon.kt`](../Graphon.kt) that
[the Android guide](../README.md) describes. The build compiles `Graphon.kt` from there, so there
is one copy of it. It is the speech-to-text counterpart of [`tts-engine/`](../tts-engine/README.md).

## Build

You need what `android/build.sh` needs (Rust, cargo-ndk, the NDK), plus JDK 17 or newer and the
Android SDK with platform 36.

```sh
export ANDROID_NDK_HOME=/path/to/ndk
./android/build.sh                 # the native library, into android/jniLibs
cd android/stt-engine
export ANDROID_HOME=/path/to/sdk
./gradlew assembleDebug            # build/outputs/apk/debug/graphon-stt-engine-debug.apk
./gradlew assembleRelease          # minified, signed with the debug key; use your own to publish
adb install -r -g build/outputs/apk/debug/graphon-stt-engine-debug.apk
```

## Install a model

There is no model in the APK. Open the Graphon STT app, allow the microphone, tap "Import an
export folder", and pick a folder holding a Graphon or Graphlet export: `config.json`,
`tokenizer.json`, `model.q8.gguf` (or `model.safetensors`) and, for Graphon, `gemimi.q8.gguf` (or
`gemimi.safetensors`). The app copies them into its own storage and loads the model. "Try it"
then recognizes one utterance through the service, as another app would.

To make it the phone's default recognizer, choose it as the voice input in the system settings
(the app has a button for them), or from a computer:

```sh
adb shell settings put secure voice_recognition_service ai.gradium.phonon.stt/.GraphonRecognitionService
```

On phones where the digital assistant supplies voice input, the choice may be under the assistant
setting, and choosing an assistant again can set it back.

## How it answers Android

- **One utterance per request.** The service records the microphone at 16 kHz, on the calling
  app's behalf from Android 12 on, so the microphone counts as the caller's and works while the
  caller is in the foreground. Android 13 callers can pass their own audio instead, through
  `EXTRA_AUDIO_SOURCE` with its rate, channel count and encoding (16-bit or float).
- **Results.** With `EXTRA_PARTIAL_RESULTS`, each new word sends the text so far as a partial
  result. The final result is the whole utterance, one candidate, without confidence scores.
- **The end of the utterance.** With an export that has end-of-turn heads, the utterance ends once
  they say the speaker has finished. Without them, it ends after a pause with no new words. A
  `stopListening` ends it at once, and both run the model's flush, so the last words are not lost.
  With no words at all for a few seconds, it ends with `ERROR_NO_MATCH`.
- **Languages.** A request's `EXTRA_LANGUAGE` is checked against the languages the export's config
  names; another language gets `ERROR_LANGUAGE_NOT_SUPPORTED`. Without a model, a request gets
  `ERROR_LANGUAGE_UNAVAILABLE`. From Android 13, `checkRecognitionSupport` reports the export's
  languages as installed on the device.
- **Threads.** `Graphon.kt` sets the thread count to four at most, unless `RAYON_NUM_THREADS` is
  already set.

The model loads once, off the main thread, and stays loaded while the service runs; each request
is a session on it.

## Test

`src/androidTest` drives the service through `SpeechRecognizer`, as any app reaches it. Most tests
need an export installed and a 16-bit WAV of speech in the app's files folder, and are skipped
without them:

```sh
adb shell "cat speech.wav | run-as ai.gradium.phonon.stt sh -c 'cat > files/test-speech.wav'"
./gradlew connectedDebugAndroidTest
```

`isTheDefaultRecognizer` runs only while this app is the voice input. `transcribesTheMicrophone`
plays the WAV on the speaker and recognizes it from the microphone; it runs only when asked
(`-Pandroid.testInstrumentationRunnerArguments.mic=true`), in a quiet room.

## Not done yet

- **Keyboards.** Keyboards such as Gboard run their own voice typing rather than the system
  recognizer, so they are not expected to use this service.
- **Longer dictation.** Each request is one utterance. Android 13's segmented sessions
  (`EXTRA_SEGMENTED_SESSION`), which keep one request open across pauses, are not supported.
- **Downloading a model** from a configurable repository; the import is the one way in.
