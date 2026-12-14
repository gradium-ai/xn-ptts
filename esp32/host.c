// The same model on the host, for checking a blob and prompts.h before flashing them:
//   cc -O2 -I app/main host.c phonon.c -lm -o phonon_host
//   ./phonon_host phonon.bin out       writes out_1.wav, out_2.wav, ... (one per prompt)
#include "phonon.h"
#include "prompts.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void *ph_alloc_fast(size_t n) { void *p = NULL; if (posix_memalign(&p, 128, n)) abort(); return p; }
void *ph_alloc_big(size_t n) { return ph_alloc_fast(n); }
void ph_barrier(int np) { (void)np; }

static void write_wav(const char *path, const float *x, int n) {
    FILE *f = fopen(path, "wb"); if (!f) { perror(path); exit(1); }
    int sr = 24000, b = n * 2, v; short s;
    fwrite("RIFF", 1, 4, f); v = 36 + b; fwrite(&v, 4, 1, f); fwrite("WAVEfmt ", 1, 8, f);
    v = 16; fwrite(&v, 4, 1, f); s = 1; fwrite(&s, 2, 1, f); fwrite(&s, 2, 1, f); fwrite(&sr, 4, 1, f);
    v = sr * 2; fwrite(&v, 4, 1, f); s = 2; fwrite(&s, 2, 1, f); s = 16; fwrite(&s, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&b, 4, 1, f);
    for (int i = 0; i < n; i++) { float y = x[i] * 32767.f; short q = y > 32767 ? 32767 : y < -32768 ? -32768 : (short)y; fwrite(&q, 2, 1, f); }
    fclose(f);
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s BLOB OUT_PREFIX\n", argv[0]); return 1; }
    FILE *f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 1; }
    fseek(f, 0, SEEK_END); size_t n = ftell(f); fseek(f, 0, SEEK_SET);
    void *blob = ph_alloc_big(n); if (fread(blob, 1, n, f) != n) return 1; fclose(f);
    ph_opts_t o = { PROMPT_TEMPERATURE, PROMPT_SEED };
    phonon_t *ph = ph_load(blob, o);
    if (!ph) return 1;
    ph_prompt_voice(ph, 0, 1);
    for (int p = 0; p < N_PROMPTS; p++) {
        const prompt_t *pr = &PROMPTS[p];
        float *pcm = malloc((size_t)pr->budget * 1920 * 4), lat[32];
        int nf = 0, countdown = -1;
        ph_prompt_text(ph, pr->tok, pr->n, 0, 1);
        for (int i = 0; i < pr->budget; i++) { // as ptts: a few frames past the end signal, or the budget
            int eos = ph_step(ph, lat, 0, 1);
            ph_decode(ph, lat, pcm + (size_t)nf * 1920, 0, 1); nf++;
            if (eos && countdown < 0) countdown = pr->after;
            if (countdown == 0) break;
            if (countdown > 0) countdown--;
        }
        char path[512]; snprintf(path, sizeof path, "%s_%d.wav", argv[2], p + 1);
        write_wav(path, pcm, nf * 1920);
        printf("%s: %d frames, %.2f s: %s\n", path, nf, nf * 0.08, pr->text);
        free(pcm);
    }
    return 0;
}
