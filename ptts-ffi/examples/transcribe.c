// Transcribe a WAV file through the C interface, ../include/ptts.h, a piece at a time as a
// microphone would give it.
//
//     transcribe MODEL AUDIO.wav
//
// MODEL is a Graphon export folder, on every platform. AUDIO.wav holds 16-bit samples at any
// rate, as speak.c writes them; of several channels the first is read. ../README.md shows how to
// build the library and this program. Each word is printed with where it starts and ends, and
// each turn of speech ends its line.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ptts.h"

// Read `bytes` little-endian bytes, which WAV files use on every platform.
static uint32_t get(const uint8_t *p, int bytes) {
    uint32_t v = 0;
    for (int i = 0; i < bytes; i++) v |= (uint32_t)p[i] << (8 * i);
    return v;
}

// The first channel of a 16-bit WAV file as floats in [-1, 1], and its sample rate. NULL, with
// the reason printed, when the file cannot be read as one.
static float *read_wav(const char *path, size_t *samples, uint32_t *sample_rate) {
    FILE *in = fopen(path, "rb");
    if (!in) {
        perror(path);
        return NULL;
    }
    uint8_t head[12], chunk[8], fmt[16];
    uint32_t channels = 0;
    float *pcm = NULL;
    if (fread(head, 1, 12, in) != 12 || memcmp(head, "RIFF", 4) || memcmp(head + 8, "WAVE", 4)) {
        fprintf(stderr, "%s is not a WAV file\n", path);
        fclose(in);
        return NULL;
    }
    // The format chunk comes before the samples; other chunks are skipped.
    while (!pcm && fread(chunk, 1, 8, in) == 8) {
        uint32_t size = get(chunk + 4, 4);
        if (!memcmp(chunk, "fmt ", 4) && size >= 16 && fread(fmt, 1, 16, in) == 16) {
            if (get(fmt, 2) != 1 || get(fmt + 14, 2) != 16) {
                fprintf(stderr, "%s does not hold 16-bit samples\n", path);
                break;
            }
            channels = get(fmt + 2, 2);
            *sample_rate = get(fmt + 4, 4);
            size -= 16;
        } else if (!memcmp(chunk, "data", 4) && channels) {
            uint8_t *raw = malloc(size ? size : 1);
            // A file still being written says 0 or more than it holds: take what is there.
            size_t got = raw ? fread(raw, 1, size, in) : 0;
            *samples = got / (2 * channels);
            pcm = malloc((*samples ? *samples : 1) * sizeof *pcm);
            for (size_t i = 0; pcm && i < *samples; i++) {
                pcm[i] = (float)(int16_t)get(raw + i * 2 * channels, 2) / 32768.0f;
            }
            free(raw);
            break;
        }
        // Chunks are padded to an even length.
        if (fseek(in, (long)(size + (size & 1)), SEEK_CUR) != 0) break;
    }
    fclose(in);
    if (!pcm) fprintf(stderr, "no samples read from %s\n", path);
    return pcm;
}

// Called with each word as the model finishes it, on the thread that called ptts_stt_push or
// ptts_stt_flush. The text is only valid during the call: copy it to keep it.
static void on_word(const char *text, double start_s, double end_s, void *user) {
    int *words = user;
    printf("%s[%.2f-%.2f] %s", *words ? " " : "", start_s, end_s, text);
    fflush(stdout);
    *words += 1;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s MODEL AUDIO.wav\n", argv[0]);
        return 2;
    }
    const char *model = argv[1], *path = argv[2];

    // The slow call. An app loads once and keeps the handle.
    PttsStt *h = ptts_stt_new(model);
    if (!h) {
        fprintf(stderr, "cannot load %s: %s\n", model, ptts_stt_last_error());
        return 1;
    }
    size_t samples = 0;
    uint32_t sample_rate = 0;
    float *pcm = read_wav(path, &samples, &sample_rate);
    // One session per stream of audio, at the rate the audio has.
    PttsSttSession *s = pcm ? ptts_stt_session_new(h, sample_rate) : NULL;
    if (pcm && !s) fprintf(stderr, "cannot start: %s\n", ptts_stt_last_error());
    if (!s) {
        free(pcm);
        ptts_stt_free(h);
        return 1;
    }

    // A tenth of a second at a time. Words come out ptts_stt_delay behind the audio.
    size_t piece = sample_rate >= 10 ? sample_rate / 10 : 1;
    int words = 0;  // in the turn being spoken
    bool ok = true;
    for (size_t at = 0; ok && at < samples; at += piece) {
        size_t n = samples - at < piece ? samples - at : piece;
        ok = ptts_stt_push(s, pcm + at, n, on_word, &words);
        // With end-of-turn heads, the speaker has likely finished once the longest window's
        // probability of silence passes one half: bring out the turn's last words.
        float silence[8];
        size_t heads = ptts_stt_inactivity(s, silence, 8);
        if (ok && words && heads && silence[(heads < 8 ? heads : 8) - 1] > 0.5f) {
            ok = ptts_stt_flush(s, on_word, &words);
            printf("\n");
            words = 0;
        }
    }
    // The audio is over: the words still on their way.
    if (ok) ok = ptts_stt_flush(s, on_word, &words);
    if (words) printf("\n");
    if (!ok) fprintf(stderr, "cannot transcribe: %s\n", ptts_stt_last_error());

    free(pcm);
    ptts_stt_session_free(s);
    ptts_stt_free(h);
    return ok ? 0 : 1;
}
