// Phonon in C: text tokens -> 24 kHz audio, from the int8 blob export.py writes.
// The same code runs on the host and on the ESP32-P4; there, both cores run every function
// together (SPMD): `part` is 0 or 1, `np` 2, and ph_barrier() keeps them in step.
#pragma once
#include <stddef.h>
#include <stdint.h>

// platform hooks
void *ph_alloc_fast(size_t n); // internal SRAM if it fits, else anywhere
void *ph_alloc_big(size_t n);  // PSRAM
void ph_barrier(int np);

typedef struct phonon phonon_t;

typedef struct {
    float temperature;
    uint64_t seed;
} ph_opts_t;

// The blob must stay where it is while the model is in use (its tensors are read in place).
phonon_t *ph_load(const void *blob, ph_opts_t opts);
int ph_voice_len(const phonon_t *ph);
// Called by ph_load once the decoder's internal buffers are placed (the board's weight streamer
// takes its slots then).
extern void (*ph_after_scratch)(void);
// The Mimi transformer's weights through the weight streamer (wstream.h), on the board.
void ph_mimi_stream_on(int on);

// Prompt the voice once (from the blob); every chunk restarts from it.
void ph_prompt_voice(phonon_t *ph, int part, int np);
// Start a chunk: rewind to the voice prompt and prompt its text tokens.
void ph_prompt_text(phonon_t *ph, const int *tokens, int n, int part, int np);
// One flow LM step: the next latent [32]; returns 1 when its EOS logit says stop.
int ph_step(phonon_t *ph, float *latent, int part, int np);
// Decode one latent into 1920 samples (80 ms at 24 kHz).
void ph_decode(phonon_t *ph, const float *latent, float *pcm, int part, int np);
// ph_decode in two halves: the Mimi transformer, then SEANet.
void ph_decode_tr(phonon_t *ph, const float *latent, int part, int np);
// The Mimi transformer for two frames at once (it reads each layer's weights from PSRAM once for both).
void ph_decode2_tr(phonon_t *ph, const float *la, const float *lb, int part, int np);
// SEANet for frame `which` (0 or 1) of the last ph_decode_tr (0) or ph_decode2_tr call.
void ph_decode_sea(phonon_t *ph, int which, float *pcm, int part, int np);
