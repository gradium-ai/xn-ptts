// Phonon on the ESP32-P4: speaks the sentences in prompts.h with the blob in the "model" flash
// partition, each streamed to the speaker while it is generated, and prints the time per frame.
// Both cores run every model function together (see phonon.h): core 1 spins on the job with its
// interrupts off, core 0 keeps its interrupts on so the player task can feed the speaker.
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "esp_cache.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_psram.h"
#include "esp_timer.h"
#include "soc/soc.h"
#include "esp32p4/rom/cache.h"
#include "phonon.h"
#include "prompts.h"
#include "speaker.h"
#include "wstream.h"

#ifndef PHONON_MUTE
#define PHONON_MUTE 0 // 1: play silence with the same timing
#endif
#define MAXF 400 // frames per sentence at most

static double now_ms(void) { return esp_timer_get_time() / 1000.0; }

// ---- platform hooks (phonon.h)
void *ph_alloc_big(size_t n) {
    void *p = heap_caps_aligned_alloc(128, n, MALLOC_CAP_SPIRAM);
    if (!p) { printf("PSRAM alloc of %u bytes failed\n", (unsigned)n); abort(); }
    return p;
}
void *ph_alloc_fast(size_t n) {
    // keep some internal RAM for FreeRTOS and the drivers
    if (heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL) < n + 12 * 1024) return ph_alloc_big(n);
    void *p = heap_caps_aligned_alloc(16, n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (p && (uintptr_t)p >= 0x50100000 && (uintptr_t)p < 0x50110000) { heap_caps_free(p); p = NULL; } // LP RAM: slow, and core 1 faults on it
    return p ? p : ph_alloc_big(n);
}
static volatile int bar_count, bar_gen;
void ph_barrier(int np) {
    if (np == 1) return;
    int g = __atomic_load_n(&bar_gen, __ATOMIC_ACQUIRE);
    if (__atomic_add_fetch(&bar_count, 1, __ATOMIC_ACQ_REL) == np) {
        __atomic_store_n(&bar_count, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&bar_gen, g + 1, __ATOMIC_RELEASE);
    } else
        while (__atomic_load_n(&bar_gen, __ATOMIC_ACQUIRE) == g) { for (int i = 0; i < 16; i++) __asm__ volatile("nop"); }
}

// ---- core 1 runs the same job as core 0
typedef void (*job_fn)(int part, int np);
static job_fn volatile g_job;
static volatile int go_seq, done_seq;
static void worker(void *arg) {
    portDISABLE_INTERRUPTS();
    int seen = 0;
    for (;;) {
        while (__atomic_load_n(&go_seq, __ATOMIC_ACQUIRE) == seen) { for (int i = 0; i < 64; i++) __asm__ volatile("nop"); } // a sparse poll: a tight spin slows the other core's memory accesses
        seen = go_seq; g_job(1, 2);
        __atomic_store_n(&done_seq, seen, __ATOMIC_RELEASE);
    }
}
static void run(job_fn fn) {
    g_job = fn; int seq = go_seq + 1;
    __atomic_store_n(&go_seq, seq, __ATOMIC_RELEASE);
    fn(0, 2);
    while (__atomic_load_n(&done_seq, __ATOMIC_ACQUIRE) != seq) {}
}

// ---- the player: streams each sentence to the speaker while it is generated
static volatile int g_produced, g_gen_done, g_underruns; // samples ready in the sentence's buffer
static int16_t *g_pcm;
static int g_prebuf; // samples ready before playing starts
static double g_t_start, g_t_gen, g_first_ms; // the sentence started, its text prompt done; its first sound
static SemaphoreHandle_t g_play_start, g_play_end;
static void player(void *arg) {
    static const int16_t zeros[1920];
    for (;;) {
        xSemaphoreTake(g_play_start, portMAX_DELAY);
        int consumed = 0, started = 0; double t0 = 0;
        for (;;) {
            int prod = __atomic_load_n(&g_produced, __ATOMIC_ACQUIRE), done = g_gen_done;
            if (!started) {
                if (prod < g_prebuf && !done) { vTaskDelay(1); continue; }
                started = 1; t0 = now_ms(); g_first_ms = t0 - g_t_start;
            }
            if (consumed < prod) {
                int n = prod - consumed; if (n > 1920) n = 1920;
                speaker_play(PHONON_MUTE ? zeros : g_pcm + consumed, n);
                consumed += n;
            } else if (done) break;
            else { // waiting for the model: an underrun if what was queued has already played out
                if ((now_ms() - t0) * 24.0 >= consumed) { g_underruns++; t0 = now_ms() - consumed / 24.0; }
                vTaskDelay(1);
            }
        }
        xSemaphoreGive(g_play_end);
    }
}

// ---- speaking: flow steps in pairs, the Mimi transformer for both frames of a pair at once (it then
// reads each layer's weights once for both), the next pair's steps between the two SEANet halves
static phonon_t *ph;
static const prompt_t *g_p;
static float g_pcmf[2][1920] __attribute__((aligned(16))), g_lat2[2][2][32];
static volatile int g_k, g_stop, g_countdown, g_done, g_nf;
static double g_frame_max;
static void store_pcm(int f, const float *x) {
    for (int i = 0; i < 1920; i++) { float y = x[i] * 32767.f; g_pcm[f * 1920 + i] = y > 32767 ? 32767 : y < -32768 ? -32768 : (int16_t)lrintf(y); }
}
// up to 2 flow steps (fewer at the end); g_k says how many
static void steps(float (*lat)[32], int part, int np) {
    int k = 0, stop = g_stop, countdown = g_countdown;
    for (; k < 2 && !stop; k++) {
        int eos = ph_step(ph, lat[k], part, np);
        if (eos && countdown < 0) countdown = g_p->after; // as ptts: a few frames past the end signal, or the budget
        if (countdown == 0 || g_done + k + 1 >= g_p->budget || g_done + k + 1 >= MAXF - 2) stop = 1;
        if (countdown > 0) countdown--;
    }
    ph_barrier(np);
    if (part == 0) { g_k = k; g_stop = stop; g_countdown = countdown; }
    ph_barrier(np);
}
static void job_voice(int part, int np) { ph_prompt_voice(ph, part, np); }
static void job_speak(int part, int np) {
    ph_prompt_text(ph, g_p->tok, g_p->n, part, np);
    if (part == 0) { g_stop = 0; g_countdown = -1; g_done = 0; g_frame_max = 0; g_t_gen = now_ms(); }
    ph_barrier(np);
    int cur = 0, nf = 0;
    steps(g_lat2[cur], part, np);
    while (g_k > 0) {
        int k = g_k;
        double t0 = now_ms();
        if (part == 0) g_done = nf + k;
        ph_barrier(np);
        if (k == 2) ph_decode2_tr(ph, g_lat2[cur][0], g_lat2[cur][1], part, np);
        else ph_decode_tr(ph, g_lat2[cur][0], part, np);
        ph_decode_sea(ph, 0, g_pcmf[0], part, np);
        steps(g_lat2[cur ^ 1], part, np);
        if (k == 2) ph_decode_sea(ph, 1, g_pcmf[1], part, np);
        if (part == 0) {
            double t = (now_ms() - t0) / k; g_frame_max = t > g_frame_max ? t : g_frame_max;
            for (int i = 0; i < k; i++) store_pcm(nf + i, g_pcmf[i]);
            __atomic_store_n(&g_produced, (nf + k) * 1920, __ATOMIC_RELEASE);
        }
        nf += k; cur ^= 1;
        ph_barrier(np);
    }
    if (part == 0) g_nf = nf;
    ph_barrier(np);
}
static double g_rtf = 1.0; // the last sentence's, for the next one's buffering
static void speak(const prompt_t *p) {
    g_p = p;
    // buffer what the model will fall behind by if it runs slower than real time: speech lasts about
    // 2.7 frames per token
    double expect_ms = 2.7 * p->n * 80, short_ms = (g_rtf - 1) * expect_ms;
    int ms = 320 + (short_ms > 0 ? (int)short_ms : 0) + 80;
    g_prebuf = (ms * 24 + 3839) / 3840 * 3840; // whole frame pairs
    g_produced = 0; g_gen_done = 0; g_underruns = 0; g_t_start = now_ms();
    xSemaphoreGive(g_play_start);
    run(job_speak);
    double gen = now_ms() - g_t_gen;
    g_gen_done = 1;
    xSemaphoreTake(g_play_end, portMAX_DELAY);
    uint32_t h = 2166136261u; // the samples' hash, to compare builds
    for (int i = 0; i < g_nf * 1920; i++) h = (h ^ (uint16_t)g_pcm[i]) * 16777619u;
    double audio = g_nf * 80.0, rtf = gen / audio;
    printf("%s\n  %d frames (%.2f s of speech): %.1f ms per 80 ms frame (slowest %.1f), RTF %.2f; text prompt %.0f ms; first sound after %.0f ms; %d underruns; pcm %08lx\n",
           p->text, g_nf, audio / 1000, gen / g_nf, g_frame_max, rtf, g_t_gen - g_t_start, g_first_ms, g_underruns, (unsigned long)h);
    g_rtf = rtf + 0.02;
}

static int g_ws_ok;
static void ws_init_hook(void) { g_ws_ok = ws_init(); }
static void app(void *arg) {
    speaker_init(24000);
    g_play_start = xSemaphoreCreateBinary(); g_play_end = xSemaphoreCreateBinary();
    xTaskCreatePinnedToCore(player, "player", 4096, NULL, 6, NULL, 0);
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "model");
    uint32_t hdr = 0;
    if (part) esp_partition_read(part, 0, &hdr, 4);
    if (!part || memcmp(&hdr, "PHN1", 4)) { printf("no model: flash a blob to the \"model\" partition (see README.md)\n"); vTaskDelete(NULL); }
    size_t n = part->size; // read all of it; the blob's own tensors say what is used
    double t0 = now_ms();
    uint8_t *blob = ph_alloc_big(n);
    for (size_t o = 0; o < n; o += 65536) esp_partition_read(part, o, blob + o, n - o < 65536 ? n - o : 65536);
    printf("model: %u KB from flash in %.0f ms\n", (unsigned)(n >> 10), now_ms() - t0);
    // after the flash reads: core 1 then spins with its interrupts off, and flash access needs it to yield
    xTaskCreatePinnedToCore(worker, "phonon1", 4096, NULL, configMAX_PRIORITIES - 2, NULL, 1);
    ph_opts_t opts = { PROMPT_TEMPERATURE, PROMPT_SEED };
    ph_after_scratch = ws_init_hook; // the streamer's slots right after the decoder's buffers, which must be in internal RAM
    ph = ph_load(blob, opts);
    if (!ph) vTaskDelete(NULL);
    esp_cache_msync(blob, n, ESP_CACHE_MSYNC_FLAG_DIR_C2M); // the GDMA reads the weights straight from PSRAM
    ph_mimi_stream_on(g_ws_ok);
    if (!g_ws_ok) printf("weight streamer: not set up, the Mimi transformer reads its weights from PSRAM\n");
    g_pcm = ph_alloc_big(MAXF * 1920 * 2);
    // the L2 cache's prefetcher over all of PSRAM (triggered by misses and hits)
    struct l1_dcache_l2_autoload_config ac = {0}; ac.trigger = 2; ac.ena0 = 1; ac.addr0 = SOC_EXTRAM_LOW; ac.size0 = esp_psram_get_size();
    Cache_Config_L2_Cache_Autoload(&ac); Cache_Enable_L2_Cache_Autoload();
    t0 = now_ms(); run(job_voice);
    printf("voice prompt (%d positions): %.0f ms\n", ph_voice_len(ph), now_ms() - t0);
    for (int s = 0; s < N_PROMPTS; s++) speak(&PROMPTS[s]);
    printf("done\n");
    vTaskDelete(NULL);
}

void app_main(void) { xTaskCreatePinnedToCore(app, "phonon", 16 * 1024, NULL, 5, NULL, 0); }
