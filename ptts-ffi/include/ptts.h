// C interface to Phonon: the Core ML driver on Apple, which the PhononTTS Swift package wraps,
// and the CPU everywhere else, which android/PhononTTS.kt wraps. Below it, speech to text with
// Graphon, on the CPU on every platform, or on Core ML on Apple.
// Declared by hand: keep it in step with ../src/lib.rs and ../src/stt.rs, which document each
// call in full.
#ifndef PTTS_H
#define PTTS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define PTTS_UNIT_CPU 0
#define PTTS_UNIT_ANE 2

typedef struct PttsHandle PttsHandle;

/// One utterance's timings. The audio itself went to the callback.
typedef struct {
    uint32_t frames;
    size_t samples;   // 24 kHz mono samples delivered
    double ttfa_ms;   // from the call to the first audio
    double total_ms;
} PttsResult;

/// Called with audio as it is decoded, on the thread that called ptts_speak: one frame per call on
/// Core ML, one or more on the CPU. Return false to stop.
typedef bool (*PttsFrameFn)(const float *pcm, size_t n, void *user);

/// Load a model. On Apple, `dir` is an exported bundle, compiled for this device first if needed
/// (once per install), and `unit` is PTTS_UNIT_ANE or PTTS_UNIT_CPU. Elsewhere, `dir` is a
/// checkpoint folder and `unit` is PTTS_UNIT_CPU. `lang` is en, fr, de, es, pt, ar, hi, ko, pl, sv,
/// fi, no, it, nl, ja or none. NULL on
/// failure; then ptts_last_error(NULL), on the same thread, says why. A bundle without voices fails
/// to load; a checkpoint folder without voices loads, lists none, and speaks in no particular
/// voice.
PttsHandle *ptts_new(const char *dir, uint32_t unit, const char *lang);
bool ptts_speak(PttsHandle *h, const char *text, PttsFrameFn cb, void *user, PttsResult *out);
/// NUL-separated voice names, ending in a second NUL. Borrowed.
const char *ptts_voices(const PttsHandle *h);
bool ptts_set_voice(PttsHandle *h, const char *name);
/// Add the voice file at `path` (from the voice catalog or Gradium Studio, say) as `name`, replacing
/// a voice of that name. The file can be anywhere. A file made for another model is refused. The
/// block ptts_voices returned before is invalid after a success. Not supported on Core ML bundles yet.
bool ptts_add_voice(PttsHandle *h, const char *name, const char *path);
/// Normalize text as `lang` (a code ptts_new takes, or none) from the next ptts_speak on, with no reload.
bool ptts_set_language(PttsHandle *h, const char *lang);
/// The languages the model was trained for, NUL-separated like ptts_voices. Borrowed.
const char *ptts_languages(const PttsHandle *h);
/// Sample at `temperature` from the next ptts_speak on: higher varies more, 0 removes the
/// randomness. The default is the model's. False for a negative, infinite or NaN temperature.
bool ptts_set_temperature(PttsHandle *h, float temperature);
/// Seed the sampling from every ptts_speak on until it is set again: on the same device and model,
/// the same seed gives the same audio, another seed another take of the same text.
void ptts_set_seed(PttsHandle *h, uint64_t seed);
/// The last error on `h`, or the last ptts_new failure on this thread when `h` is NULL.
const char *ptts_last_error(const PttsHandle *h);
void ptts_free(PttsHandle *h);

// Speech to text.

/// A loaded speech-to-text model. Sessions on it can run on different threads.
typedef struct PttsStt PttsStt;
/// One stream of audio on a model, for one thread at a time.
typedef struct PttsSttSession PttsSttSession;

/// Called with each word (sometimes a few short ones) the model finishes, on the thread that
/// called ptts_stt_push or ptts_stt_flush: its text, borrowed for the call, and about where it
/// starts and ends in the audio pushed so far, in seconds.
typedef void (*PttsWordFn)(const char *text, double start_s, double end_s, void *user);

/// Load the export in `dir`, a Graphon or Graphlet folder. It runs on the CPU on every platform,
/// its linears as q8_0: read from the folder's q8_0 GGUF files when it has them, quantized at load
/// otherwise. NULL on failure; then ptts_stt_last_error() says why.
/// On Apple `dir` can also be a Core ML bundle export_graphon wrote from a Graphon export, which
/// enables the CPU and Neural Engine. The first load compiles its graphs into `dir`, which must be
/// writable.
PttsStt *ptts_stt_new(const char *dir);
/// The rate of the audio the model reads, in Hz. Sessions resample any other rate.
uint32_t ptts_stt_sample_rate(const PttsStt *h);
/// Seconds the text runs behind the audio.
double ptts_stt_delay(const PttsStt *h);
/// The languages the export was made for, NUL-separated like ptts_voices. Borrowed.
const char *ptts_stt_languages(const PttsStt *h);
/// The windows of the end-of-turn heads, in seconds: writes up to `capacity` of them and returns
/// how many there are, 0 for a model without the heads.
size_t ptts_stt_inactivity_windows(const PttsStt *h, float *windows_s, size_t capacity);
/// Start a stream of audio at `sample_rate` Hz, or at the model's own rate for 0. A session keeps
/// its model alive. NULL on failure.
PttsSttSession *ptts_stt_session_new(const PttsStt *h, uint32_t sample_rate);
/// Feed `n` mono samples in [-1, 1], in pieces of any length. `cb` gets each word the model
/// finishes, which run ptts_stt_delay behind the audio. False on failure.
bool ptts_stt_push(PttsSttSession *s, const float *pcm, size_t n, PttsWordFn cb, void *user);
/// Bring out the last words of the audio pushed so far, by running the model's delay on silence.
/// The session carries on after it: a flush ends a turn, not the session. False on failure.
bool ptts_stt_flush(PttsSttSession *s, PttsWordFn cb, void *user);
/// The probability that the speaker stays silent for each window, after the last step of the audio
/// pushed so far, in the order of ptts_stt_inactivity_windows: writes up to `capacity` of them and
/// returns how many there are, 0 before the first step and for a model without the heads.
size_t ptts_stt_inactivity(const PttsSttSession *s, float *probabilities, size_t capacity);
/// Why the last ptts_stt_ call on this thread failed. Borrowed until the next one fails.
const char *ptts_stt_last_error(void);
void ptts_stt_session_free(PttsSttSession *s);
/// Sessions started on the model stay valid until they are freed.
void ptts_stt_free(PttsStt *h);

#endif
