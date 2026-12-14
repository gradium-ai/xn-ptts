// Phonon in C for the ESP32-P4. See phonon.h. The shapes are fixed here; export.py checks a
// checkpoint against them and writes the blob.
//
// Numerics: every linear and conv has int8 weights with one scale per output channel. The flow LM's
// inputs are quantized to int8 on the fly with one scale per row, and int32 accumulators are scaled
// back to float. Its attention keeps q, k and v int8 per head and position, and the probabilities
// times the v scale are quantized to 0..127 per query. The Mimi transformer (mimi16.inc) and SEANet
// (sea16.inc) keep their streams in int16 with a scale, in the vector unit's fixed-point arithmetic.
#include "phonon.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef ESP_PLATFORM
#include "kernels_p4.h"
#else
static inline void pie_fence(void) {}
// y[0..16) = x[0..kp) . w (kp x 16, row-major by input)
static inline void blk16_acc(const int8_t *x, const int8_t *w, int kp, int32_t *y) {
    for (int j = 0; j < 16; j++) { int32_t s = y[j]; for (int i = 0; i < kp; i++) s += x[i] * w[i * 16 + j]; y[j] = s; }
}
static inline void blk16_i32(const int8_t *x, const int8_t *w, int kp, int32_t *y) {
    int32_t a[16] = {0};
    for (int k = 0; k < kp; k++) {
        int xv = x[k];
        const int8_t *wr = w + k * 16;
        for (int j = 0; j < 16; j++) a[j] += xv * wr[j];
    }
    memcpy(y, a, sizeof a);
}
#endif
#include "wstream.h"

#define FD 256    // flow LM width
#define FH 4      // heads (64 wide everywhere)
#define FFF 1024  // flow LM feed-forward
#define FLN 6     // flow LM layers
#define FCAP 640  // flow LM positions (voice + text + frames)
#define LD 32     // latent
#define MD 128    // Mimi transformer width
#define MH 2
#define MFF 384
#define MLN 12
#define MCAP 288  // Mimi KV ring: >= 250 + 16, a multiple of 32
#define MWIN 249  // keys p with qpos - 249 <= p <= qpos: 250 including itself, as ptts
#define HD 64
#define MAXM 16   // rows per transformer call (Mimi: one frame)
#define FM 4      // flow LM prompt rows per call (shares the Mimi-sized buffers)
#define ACC_INTS 6144  // linears: Mimi 16 x 384, flow prompt 4 x 1024
#define ACC_C 4096     // convs (their own, so SEANet can run beside a flow step)
#define SC 60      // SEANet last stage: input rows per chunk
#define S0C 16     // SEANet stage 0: input rows per chunk (a whole frame: the transposed conv then streams its weights once per frame)
#define S1C 24     // SEANet stage 1: input rows per chunk (5 x S1C must be a multiple of SC)

void (*ph_after_scratch)(void);

// a16: the input comes as two int8 planes, hi and lo (value = hi * 256 + lo), both run through the kernel
typedef struct { int k, kp, n, np, a16, id; const int8_t *q; const float *s; const float *b; } lin_t;
// k: [H][cap/16][64][16] (16 positions per block, as a weight block), v: [H][4][cap][16]; ks, vs: [H][cap]
typedef struct { int H, cap; int8_t *k, *v; float *ks, *vs; int *pos; } kv_t;
#define MAXB(x, y) ((x) > (y) ? (x) : (y))
#define SEG_MAX 24
typedef struct { int r0, r1; float sc; int32_t mx; } seg_t;             // rows [r0, r1): real = value * sc, max |value| = mx
typedef struct { int16_t *d; int c, rows, nseg; seg_t seg[SEG_MAX]; } st16_t;
typedef struct { const int16_t *p; int rows; float sc; int32_t mx; } piece_t; // part of a conv's input, rows of c values

struct phonon {
    ph_opts_t opt;
    uint64_t rng;
    // flow LM
    const float *bos_in, *input_linear, *frame_bias, *voice, *time, *onw, *onb, *eos_w, *eos_b, *emb_std, *emb_mean;
    float eos_threshold;
    const int8_t *text_q; const float *text_s; int voice_len;
    struct { const float *n1w, *n1b, *n2w, *n2b; lin_t in, out, ff1, ff2; kv_t kv; } fl[FLN];
    lin_t fn_in, fn_cond, fn_fada, fn_fout;
    struct { lin_t ada, m0, m2; const float *lnw, *lnb; } fn[5];
    int flow_len, voice_end, frame;
    float prev[LD];
    // Mimi
    lin_t mup;
    struct { const float *n1w, *n1b, *n2w, *n2b, *ls1, *ls2; lin_t in, out, ff1, ff2; kv_t kv; } mt[MLN];
    lin_t c0, t[3], ra[3], rb[3], cout_;
    int mimi_pos;
    // shared scratch
    float rope_c[2 * MAXM][32], rope_s[2 * MAXM][32], inv_freq[32];
    int qpos[2 * MAXM], qoff;
    float *x, *h, *qkv, *att, *ff, *temb;    // transformer rows
    // The Mimi transformer and SEANet never run at the same time, so their scratch shares one arena
    // in internal RAM. A flow LM step (one row) has a small set of its own.
    struct { float *x, *h, *qkv, *ff; int8_t *xq; int32_t *acc; int8_t *aq[2]; int32_t *aacc[2]; int8_t *aP[2]; } big, small;
    float *fx, *fy, *fsy, *fa, *ft, *fu, *noise, *hn;  // flow net (m = 1)
    int8_t *xq; float xsc[512]; int32_t *acc, *cacc, *cacc2;
    int8_t *aq[2]; int32_t *aacc[2]; int8_t *aP[2];
    float red[2];
    int eos;
    // SEANet
    float *up_part, *mx, *mx2;                   // latent -> [16][128]
    void *win, *win0, *win1, *win2;
    // SEANet on int16 streams (sea16.inc)
    st16_t S0, S1, S2, S3, HB, HF;
    int16_t *hist16; float hist_sc[2]; int32_t hist_mx[2];
    int32_t *cmax, *cmax2, redi[2], *bacc, *bacc2; int16_t *E16, *M16, *B16; size_t win_lo;
    // Mimi transformer glue in int16 (mimi16.inc)
    float red2[2], attm[2][MAXM], attsp[2][MAXM]; int32_t attma[2][MAXM];
    int16_t (*rope_c16)[32], (*rope_s16)[32]; // [2 * MAXM][32], in internal RAM: the vector unit loads their rows
    struct { int sh1, sarm; float bs; int16_t *E, *M; } mplan[MLN][4]; // in, ff1, out (ls1 folded), ff2 (ls2)
    struct { int16_t *W, *B; float yb; } lnplan[MLN][2];
    st16_t X[2], HX; // the Mimi transformer's residual streams (one per frame of a pair) and SEANet's first conv's two history rows
    int8_t *wout; // the last SEANet conv's weights as one column (sea16.inc)
};

// ---------------------------------------------------------------- blob
typedef struct { char name[48]; uint32_t t, k, n, off, soff, boff; } ent_t;
static const ent_t *g_ents; static int g_nent; static const uint8_t *g_data;
static const ent_t *find(const char *nm) {
    for (int i = 0; i < g_nent; i++) if (!strcmp(g_ents[i].name, nm)) return &g_ents[i];
    printf("phonon: tensor %s missing\n", nm); abort();
}
static const float *F(const char *nm) { return (const float *)(g_data + find(nm)->off); }
static lin_t LIN(const char *nm) {
    const ent_t *e = find(nm); lin_t l; memset(&l, 0, sizeof l);
    if (e->t != 1) { printf("phonon: %s is not an int8 linear\n", nm); abort(); }
    l.b = e->boff == 0xFFFFFFFFu ? NULL : (const float *)(g_data + e->boff);
    l.kp = e->k & 0x3FFF; l.a16 = (e->k >> 15) & 1; l.k = e->k >> 16;
    l.n = e->n; l.np = (e->n + 15) & ~15; l.q = (const int8_t *)(g_data + e->off); l.s = (const float *)(g_data + e->soff);
    return l;
}
static const char *nm(const char *fmt, int i) { static char b[48]; snprintf(b, sizeof b, fmt, i); return b; }

// ---------------------------------------------------------------- helpers
static void split(int n, int part, int np, int *a, int *b) { *a = n * part / np; *b = n * (part + 1) / np; }
static inline float fexp(float x) { // 2^(x log2 e): integer part by rounding, degree-5 polynomial on [-0.5, 0.5]
    x = x < -87.f ? -87.f : x > 88.f ? 88.f : x;
    float t = x * 1.4426950409f, r = (t + 12582912.f) - 12582912.f, f = t - r;
    float p = 1.f + f * (0.6931472f + f * (0.2402265f + f * (0.0555041f + f * (0.0096181f + f * 0.0013334f))));
    union { float f; int32_t i; } u = { p }; u.i += (int32_t)r << 23; return u.f;
}
static inline float gelu(float x) {
    float u = 1.5957691f * x * (1.f + 0.044715f * x * x);
    return x / (1.f + fexp(-u));
}
static inline float silu(float x) { return x / (1.f + fexp(-x)); }
static void layer_norm(const float *x, float *y, int d, const float *w, const float *b, float eps) {
    // sum and sum of squares in one pass, two chains each
    float s0 = 0, s1 = 0, q0 = 0, q1 = 0;
    for (int i = 0; i < d; i += 2) { s0 += x[i]; s1 += x[i + 1]; q0 += x[i] * x[i]; q1 += x[i + 1] * x[i + 1]; }
    float m = (s0 + s1) / d, v = (q0 + q1) / d - m * m; v = v > 0 ? v : 0;
    float r = 1.f / sqrtf(v + eps);
    for (int i = 0; i < d; i++) y[i] = (x[i] - m) * r * (w ? w[i] : 1.f) + (b ? b[i] : 0.f);
}
static float maxabs(const float *x, int n) { // four chains: a single max chain stalls on every compare
    float m0 = 0, m1 = 0, m2 = 0, m3 = 0; int i = 0;
    for (; i + 4 <= n; i += 4) {
        float a = fabsf(x[i]), b = fabsf(x[i + 1]), c = fabsf(x[i + 2]), d = fabsf(x[i + 3]);
        m0 = a > m0 ? a : m0; m1 = b > m1 ? b : m1; m2 = c > m2 ? c : m2; m3 = d > m3 ? d : m3;
    }
    for (; i < n; i++) { float a = fabsf(x[i]); m0 = a > m0 ? a : m0; }
    m0 = m1 > m0 ? m1 : m0; m2 = m3 > m2 ? m3 : m2; return m2 > m0 ? m2 : m0;
}
static float quant_row(const float *restrict x, int k, int kp, int8_t *restrict q) {
    float mx = maxabs(x, k);
    float s = mx > 0 ? mx / 127.f : 1.f, inv = 1.f / s;
    for (int i = 0; i < k; i++) q[i] = (int8_t)lrintf(x[i] * inv);
    for (int i = k; i < kp; i++) q[i] = 0;
    return s;
}

// ---------------------------------------------------------------- gemm
#define RG 8 // rows per group: a group's rows and one weight block stay in L1 while they meet
#define KCH 256 // the longest k one kernel call takes (a 4 KB weight block)
#define BACC_BYTES (64 * 1024) // a big conv's accumulators (all its rows), one plane, in PSRAM
static int g_rg = RG; // rows per group (conv16 raises it to all rows for a big layer)
#ifndef ESP_PLATFORM
// the weight streamer (wstream.h) on the host: the chunks are used in place
static const ws_chunk_t *h_tape;
int ws_init(void) { return 1; }
void ws_begin(const ws_chunk_t *tape, int n) { h_tape = tape; (void)n; }
const void *ws_get(int i) { return h_tape[i].src; }
void ws_put(int i) { (void)i; }
#endif
// x2 / acc2 (NULL or not): a second activation plane through the same weight block while it is in L1
static void qgemm_rng2(const int8_t *x, const int8_t *x2, int xs, const int8_t *w, int kp, int bstride, int r0, int r1, int b0, int b1, int32_t *acc, int32_t *acc2, int ldc) {
    // k in chunks of at most 256 (the weight block a row group reuses then stays in the L1 cache)
    int kc = kp > KCH ? (kp + KCH - 1) / KCH : 1, kl = kp / kc;
    if (kc > 1 && (kp % kc || kl % 32)) { kc = 1; kl = kp; }
    for (int g = r0; g < r1; g += g_rg) {
        int g1 = g + g_rg < r1 ? g + g_rg : r1;
        for (int b = b0; b < b1; b++) for (int c = 0; c < kc; c++) {
            const int8_t *wb = w + (size_t)b * bstride + (size_t)c * kl * 16; size_t xo = (size_t)c * kl;
            if (c == 0) {
                for (int r = g; r < g1; r++) blk16_i32(x + (size_t)r * xs, wb, kl, acc + (size_t)r * ldc + b * 16);
                if (x2) for (int r = g; r < g1; r++) blk16_i32(x2 + (size_t)r * xs, wb, kl, acc2 + (size_t)r * ldc + b * 16);
            } else {
                for (int r = g; r < g1; r++) blk16_acc(x + (size_t)r * xs + xo, wb, kl, acc + (size_t)r * ldc + b * 16);
                if (x2) for (int r = g; r < g1; r++) blk16_acc(x2 + (size_t)r * xs + xo, wb, kl, acc2 + (size_t)r * ldc + b * 16);
            }
        }
    }
    pie_fence(); // the PIE stores must land before anyone reads acc
}
static void qgemm_rng(const int8_t *x, int xs, const int8_t *w, int kp, int bstride, int r0, int r1, int b0, int b1, int32_t *acc, int ldc) {
    qgemm_rng2(x, NULL, xs, w, kp, bstride, r0, r1, b0, b1, acc, NULL, ldc);
}
static void qgemm2(const int8_t *x, const int8_t *x2, int xs, int m, const int8_t *w, int kp, int nb, int bstride, int32_t *acc, int32_t *acc2, int ldc, int part, int np) {
    int a, b;
    if (nb >= 2 * np || m < 2 * np) { split(nb, part, np, &a, &b); qgemm_rng2(x, x2, xs, w, kp, bstride, 0, m, a, b, acc, acc2, ldc); }
    else { split(m, part, np, &a, &b); qgemm_rng2(x, x2, xs, w, kp, bstride, a, b, 0, nb, acc, acc2, ldc); }
}
static void use_set(phonon_t *ph, int small) {
    __typeof__(ph->big) *S = small ? &ph->small : &ph->big;
    ph->x = S->x; ph->h = S->h; ph->att = S->h; ph->qkv = S->qkv; ph->ff = S->ff; ph->xq = S->xq; ph->acc = S->acc;
    for (int c = 0; c < 2; c++) { ph->aq[c] = S->aq[c]; ph->aacc[c] = S->aacc[c]; ph->aP[c] = S->aP[c]; }
}
typedef struct { const lin_t *L; int b0, b1; } wsm_t; // a streamed chunk: blocks [b0, b1) of L
static size_t lin_bbytes(const lin_t *L) { return (size_t)L->kp * 16; }

// ---------------------------------------------------------------- linears
// The gemm of L over the int8 rows in xq (row stride kp, scales xsc), dequantized into y. With add,
// y += out * ls (ls NULL: 1): a residual add with its layer scale, without a pass of its own. Ends
// with a barrier.
static void lin_pre_x(phonon_t *ph, const lin_t *L, int m, float *y, int ys, int add, const float *ls, int part, int np) {
    int a, b;
    qgemm2(ph->xq, NULL, L->kp, m, L->q, L->kp, L->np / 16, L->kp * 16, ph->acc, NULL, L->np, part, np);
    if (m >= 4) ph_barrier(np);
    ph_barrier(np);
    if (add) {
        split(m * L->n >= 2 * np * 64 && m >= 2 * np ? m : 1, part, np, &a, &b);
        if (m < 2 * np) { // one row: split columns
            int c0, c1; split(L->n, part, np, &c0, &c1);
            for (int r = 0; r < m; r++) {
                const int32_t *ar = ph->acc + (size_t)r * L->np; float *yr = y + (size_t)r * ys, sx = ph->xsc[r];
                for (int j = c0; j < c1; j++) { float v = ar[j] * sx * L->s[j] + (L->b ? L->b[j] : 0.f); yr[j] += ls ? ls[j] * v : v; }
            }
        } else {
            const float *restrict sc = L->s; int n = L->n, np_ = L->np;
            for (int r = a; r < b; r++) {
                const int32_t *restrict ar = ph->acc + (size_t)r * np_; float *restrict yr = y + (size_t)r * ys, sx = ph->xsc[r];
                if (ls && !L->b) for (int j = 0; j < n; j++) yr[j] += ls[j] * ((float)ar[j] * sx * sc[j]);
                else for (int j = 0; j < n; j++) { float v = (float)ar[j] * sx * sc[j] + (L->b ? L->b[j] : 0.f); yr[j] += ls ? ls[j] * v : v; }
            }
        }
    } else if (m >= 2 * np) { // rows
        split(m, part, np, &a, &b);
        const float *restrict sc = L->s, *restrict bb = L->b; int n = L->n, np_ = L->np;
        for (int r = a; r < b; r++) {
            const int32_t *restrict ar = ph->acc + (size_t)r * np_; float *restrict yr = y + (size_t)r * ys, sx = ph->xsc[r];
            if (bb) for (int j = 0; j < n; j++) yr[j] = (float)ar[j] * sx * sc[j] + bb[j];
            else for (int j = 0; j < n; j++) yr[j] = (float)ar[j] * sx * sc[j];
        }
    } else { // columns
        split(L->n, part, np, &a, &b);
        for (int r = 0; r < m; r++) {
            const int32_t *ar = ph->acc + (size_t)r * L->np; float *yr = y + (size_t)r * ys, sx = ph->xsc[r];
            if (L->b) for (int j = a; j < b; j++) yr[j] = ar[j] * sx * L->s[j] + L->b[j];
            else for (int j = a; j < b; j++) yr[j] = ar[j] * sx * L->s[j];
        }
    }
    ph_barrier(np);
}
static void quant_rows(phonon_t *ph, const lin_t *L, const float *x, int xs, int m, int part, int np) {
    int a, b; split(m, part, np, &a, &b);
    for (int r = a; r < b; r++) ph->xsc[r] = quant_row(x + (size_t)r * xs, L->k, L->kp, ph->xq + (size_t)r * L->kp);
    ph_barrier(np);
}
// y[r][j] = x[r] . W[j] + b[j] for r < m (m <= 512 / rows of acc). Ends with a barrier.
static void lin(phonon_t *ph, const lin_t *L, const float *x, int xs, int m, float *y, int ys, int part, int np) {
    quant_rows(ph, L, x, xs, m, part, np);
    lin_pre_x(ph, L, m, y, ys, 0, NULL, part, np);
}
// y[r] += (x[r] . W + b) * ls (ls NULL: 1): a residual add folded into the dequantization
static void lin_add(phonon_t *ph, const lin_t *L, const float *x, int xs, int m, float *y, int ys, const float *ls, int part, int np) {
    quant_rows(ph, L, x, xs, m, part, np);
    lin_pre_x(ph, L, m, y, ys, 1, ls, part, np);
}

// ---------------------------------------------------------------- attention
static void kv_put(kv_t *c, int slot, int pos, const float *k, const float *v) {
    c->pos[slot] = pos;
    for (int h = 0; h < c->H; h++) {
        const float *kh = k + h * HD, *vh = v + h * HD;
        int8_t q[HD];
        c->ks[h * c->cap + slot] = quant_row(kh, HD, HD, q);
        int8_t *kb = c->k + ((size_t)(h * (c->cap / 16) + slot / 16) * HD) * 16 + slot % 16;
        for (int d = 0; d < HD; d++) kb[d * 16] = q[d];
        c->vs[h * c->cap + slot] = quant_row(vh, HD, HD, q);
        for (int d = 0; d < HD; d++) c->v[((size_t)(h * 4 + d / 16) * c->cap + slot) * 16 + d % 16] = q[d];
    }
}
// out[r][h*64..] = softmax(q k^T / 8) v over slots [0, nk) whose position p satisfies 0 <= p <= qpos[r]
// (empty slots hold -1). Heads are split over the cores.
static void attend(phonon_t *ph, kv_t *c, const float *q, int qs, int m, int nk, float *out, int os, int part, int np) {
    for (int h = part; h < c->H; h += np) {
        float *sc = (float *)ph->aacc[part]; // in place
        int32_t *acc = ph->aacc[part];
        float sq[MAXM];
        for (int r = 0; r < m; r++) sq[r] = quant_row(q + (size_t)r * qs + h * HD, HD, HD, ph->aq[part] + r * HD);
        qgemm_rng(ph->aq[part], HD, c->k + (size_t)h * (c->cap / 16) * HD * 16, HD, HD * 16, 0, m, 0, nk / 16, acc, nk);
        float sp[MAXM];
        const float *ks = c->ks + h * c->cap, *vs = c->vs + h * c->cap;
        for (int r = 0; r < m; r++) {
            float *sr = sc + r * nk, mx = -INFINITY, sum = 0;
            int qp = ph->qpos[ph->qoff + r];
            const int32_t *ar = acc + r * nk; float cs = sq[r] * 0.125f;
            // scores (masked ones marked by a NaN-free -1e30), their max
            for (int j = 0; j < nk; j++) {
                int p = c->pos[j];
                float v = (p < 0 || p > qp) ? -1e30f : ar[j] * cs * ks[j];
                sr[j] = v; mx = v > mx ? v : mx;
            }
            float pm = 0;
            for (int j = 0; j < nk; j++) { float e = fexp(sr[j] - mx); sum += e; e *= vs[j]; sr[j] = e; pm = e > pm ? e : pm; }
            sp[r] = pm > 0 ? pm / (127.f * sum) : 1.f;
            float ip = 127.f / (pm > 0 ? pm : 1.f);
            int8_t *P = ph->aP[part] + r * nk;
            for (int j = 0; j < nk; j++) P[j] = (int8_t)lrintf(sr[j] * ip);
        }
        qgemm_rng(ph->aP[part], nk, c->v + (size_t)h * 4 * c->cap * 16, nk, c->cap * 16, 0, m, 0, 4, acc, HD);
        for (int r = 0; r < m; r++) for (int d = 0; d < HD; d++) out[(size_t)r * os + h * HD + d] = acc[r * HD + d] * sp[r];
    }
    ph_barrier(np);
}
static void rope_tables(phonon_t *ph, int p0, int m, int part) {
    if (part == 0)
        for (int r = 0; r < m; r++) {
            ph->qpos[r] = p0 + r;
            for (int i = 0; i < 32; i++) {
                float a = (float)(p0 + r) * ph->inv_freq[i]; ph->rope_c[r][i] = cosf(a); ph->rope_s[r][i] = sinf(a);
                ph->rope_c16[r][i] = (int16_t)lrintf(ph->rope_c[r][i] * 32767.f); ph->rope_s16[r][i] = (int16_t)lrintf(ph->rope_s[r][i] * 32767.f);
            }
        }
}
static void rope(const phonon_t *ph, float *x, int r, int H) { // interleaved pairs within each head
    for (int h = 0; h < H; h++)
        for (int i = 0; i < 32; i++) {
            float *p = x + h * HD + 2 * i, a = p[0], b = p[1], c = ph->rope_c[r][i], s = ph->rope_s[r][i];
            p[0] = a * c - b * s; p[1] = a * s + b * c;
        }
}

// ---------------------------------------------------------------- flow LM
static void flow_tr(phonon_t *ph, float *x, int m, int part, int np) {
    int p0 = ph->flow_len, a, b, nk = (p0 + m + 31) & ~31;
    if (nk > FCAP) { printf("phonon: flow LM context full (%d)\n", p0 + m); abort(); }
    rope_tables(ph, p0, m, part);
    split(m, part, np, &a, &b);
    for (int L = 0; L < FLN; L++) {
        __typeof__(ph->fl[0]) *l = &ph->fl[L];
        for (int r = a; r < b; r++) layer_norm(x + r * FD, ph->h + r * FD, FD, l->n1w, l->n1b, 1e-5f);
        ph_barrier(np);
        lin(ph, &l->in, ph->h, FD, m, ph->qkv, 3 * FD, part, np);
        for (int r = a; r < b; r++) {
            float *q = ph->qkv + r * 3 * FD;
            rope(ph, q, r, FH); rope(ph, q + FD, r, FH);
            kv_put(&l->kv, p0 + r, p0 + r, q + FD, q + 2 * FD);
        }
        ph_barrier(np);
        attend(ph, &l->kv, ph->qkv, 3 * FD, m, nk, ph->att, FD, part, np);
        lin_add(ph, &l->out, ph->att, FD, m, x, FD, NULL, part, np);
        for (int r = a; r < b; r++) layer_norm(x + r * FD, ph->h + r * FD, FD, l->n2w, l->n2b, 1e-5f);
        ph_barrier(np);
        lin(ph, &l->ff1, ph->h, FD, m, ph->ff, FFF, part, np);
        { int i0, i1; split(m * FFF, part, np, &i0, &i1); for (int i = i0; i < i1; i++) ph->ff[i] = gelu(ph->ff[i]); }
        ph_barrier(np);
        lin_add(ph, &l->ff2, ph->ff, FFF, m, x, FD, NULL, part, np);
    }
    if (part == 0) ph->flow_len += m;
    ph_barrier(np);
}
static void prompt_rows(phonon_t *ph, const float *rows, int n, int part, int np) {
    for (int r0 = 0; r0 < n; r0 += FM) {
        int m = n - r0 < FM ? n - r0 : FM;
        if (part == 0) memcpy(ph->x, rows + (size_t)r0 * FD, (size_t)m * FD * 4);
        ph_barrier(np);
        flow_tr(ph, ph->x, m, part, np);
    }
}
void ph_prompt_voice(phonon_t *ph, int part, int np) {
    use_set(ph, 0);
    if (part == 0) ph->flow_len = 0;
    ph_barrier(np);
    prompt_rows(ph, ph->voice, ph->voice_len, part, np);
    if (part == 0) ph->voice_end = ph->flow_len;
    ph_barrier(np);
}
void ph_prompt_text(phonon_t *ph, const int *tokens, int n, int part, int np) {
    use_set(ph, 0);
    float *e = ph->temb; // [n <= 16 at a time][256]
    if (part == 0) { ph->flow_len = ph->voice_end; ph->frame = 0; }
    ph_barrier(np);
    for (int r0 = 0; r0 < n; r0 += MAXM) {
        int m = n - r0 < MAXM ? n - r0 : MAXM;
        if (part == 0)
            for (int r = 0; r < m; r++) {
                int t = tokens[r0 + r];
                for (int i = 0; i < FD; i++) e[r * FD + i] = ph->text_q[(size_t)t * FD + i] * ph->text_s[t];
            }
        ph_barrier(np);
        prompt_rows(ph, e, m, part, np);
    }
    ph_barrier(np);
}
static float gauss(phonon_t *ph) {
    uint64_t x = ph->rng; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; ph->rng = x;
    uint64_t y = x * 0x2545F4914F6CDD1DULL;
    float u1 = ((y >> 40) + 1) * (1.0f / 16777217.f), u2 = ((y >> 16) & 0xFFFFFF) * (1.0f / 16777216.f);
    return sqrtf(-2.f * logf(u1)) * cosf(6.2831853f * u2);
}
int ph_step(phonon_t *ph, float *latent, int part, int np) {
    use_set(ph, 1);
    float *x = ph->x;
    if (part == 0) {
        if (ph->frame == 0) memcpy(x, ph->bos_in, FD * 4);
        else for (int j = 0; j < FD; j++) { float s = 0; for (int i = 0; i < LD; i++) s += ph->input_linear[j * LD + i] * ph->prev[i]; x[j] = s; }
        for (int j = 0; j < FD; j++) x[j] += ph->frame_bias[j];
        float sd = sqrtf(ph->opt.temperature);
        for (int i = 0; i < LD; i++) ph->noise[i] = gauss(ph) * sd;
    }
    ph_barrier(np);
    flow_tr(ph, x, 1, part, np);
    if (part == 0) {
        layer_norm(x, ph->hn, FD, ph->onw, ph->onb, 1e-5f);
        float e = ph->eos_b[0]; for (int i = 0; i < FD; i++) e += ph->hn[i] * ph->eos_w[i];
        ph->eos = e > ph->eos_threshold;
    }
    ph_barrier(np);
    // flow net, one LSD step: latent = noise + v(noise, h, t)
    lin(ph, &ph->fn_in, ph->noise, LD, 1, ph->fx, FD, part, np);
    lin(ph, &ph->fn_cond, ph->hn, FD, 1, ph->fy, FD, part, np);
    if (part == 0) for (int i = 0; i < FD; i++) ph->fsy[i] = silu(ph->fy[i] + ph->time[i]);
    ph_barrier(np);
    for (int b = 0; b < 5; b++) {
        lin(ph, &ph->fn[b].ada, ph->fsy, FD, 1, ph->fa, 3 * FD, part, np);
        if (part == 0) {
            layer_norm(ph->fx, ph->ft, FD, ph->fn[b].lnw, ph->fn[b].lnb, 1e-6f);
            for (int i = 0; i < FD; i++) ph->ft[i] = ph->ft[i] * (1.f + ph->fa[FD + i]) + ph->fa[i];
        }
        ph_barrier(np);
        lin(ph, &ph->fn[b].m0, ph->ft, FD, 1, ph->fu, FD, part, np);
        if (part == 0) for (int i = 0; i < FD; i++) ph->fu[i] = silu(ph->fu[i]);
        ph_barrier(np);
        lin(ph, &ph->fn[b].m2, ph->fu, FD, 1, ph->ft, FD, part, np);
        if (part == 0) for (int i = 0; i < FD; i++) ph->fx[i] += ph->fa[2 * FD + i] * ph->ft[i];
        ph_barrier(np);
    }
    lin(ph, &ph->fn_fada, ph->fsy, FD, 1, ph->fa, 2 * FD, part, np);
    if (part == 0) {
        layer_norm(ph->fx, ph->ft, FD, NULL, NULL, 1e-6f);
        for (int i = 0; i < FD; i++) ph->ft[i] = ph->ft[i] * (1.f + ph->fa[FD + i]) + ph->fa[i];
    }
    ph_barrier(np);
    lin(ph, &ph->fn_fout, ph->ft, FD, 1, ph->fu, LD, part, np);
    if (part == 0) {
        for (int i = 0; i < LD; i++) ph->prev[i] = latent[i] = ph->noise[i] + ph->fu[i];
        ph->frame++;
    }
    ph_barrier(np);
    if (np > 1 && part != 0) memcpy(latent, ph->prev, LD * 4);
    return ph->eos;
}

// ---------------------------------------------------------------- Mimi
static void *zf(size_t n);
static void *zb(size_t n);
#include "sea16.inc"
#include "mimi16.inc"
static void mimi_in(phonon_t *ph, const float *latent, float *mx, int part, int np) {
    use_set(ph, 0);
    // latent -> [16][128]: one transposed conv (kernel 32, stride 16) folded by export.py: all 32 taps
    // x 128 into ff, then the overlap-add with the previous frame
    float z[LD];
    for (int i = 0; i < LD; i++) z[i] = latent[i] * ph->emb_std[i] + ph->emb_mean[i];
    int a, b; split(16 * MD, part, np, &a, &b);
    lin(ph, &ph->mup, z, LD, 1, ph->ff, 32 * MD, part, np);
    for (int j = a; j < b; j++) { mx[j] = ph->ff[j] + ph->up_part[j]; ph->up_part[j] = ph->ff[16 * MD + j]; }
    ph_barrier(np);
}
// the Mimi transformer for n (1 or 2) frames, as int16 streams
static void mimi_tr(phonon_t *ph, float **xs, int n, int part, int np) {
    st16_t *X[2] = { &ph->X[0], &ph->X[1] };
    for (int f = 0; f < n; f++) x16_from(ph, xs[f], X[f], part, np);
    mimi_tr16(ph, X, n, part, np);
}
void ph_decode_tr(phonon_t *ph, const float *latent, int part, int np) {
    ph_barrier(np);
    mimi_in(ph, latent, ph->mx, part, np);
    float *xs[1] = { ph->mx };
    mimi_tr(ph, xs, 1, part, np);
    ph_barrier(np);
}
void ph_decode2_tr(phonon_t *ph, const float *la, const float *lb, int part, int np) {
    ph_barrier(np);
    mimi_in(ph, la, ph->mx, part, np);
    mimi_in(ph, lb, ph->mx2, part, np);
    float *xs[2] = { ph->mx, ph->mx2 };
    mimi_tr(ph, xs, 2, part, np);
    ph_barrier(np);
}
void ph_decode_sea(phonon_t *ph, int which, float *pcm, int part, int np) {
    seanet16(ph, which, pcm, part, np);
    ph_barrier(np);
}
void ph_decode(phonon_t *ph, const float *latent, float *pcm, int part, int np) {
    ph_decode_tr(ph, latent, part, np);
    ph_decode_sea(ph, 0, pcm, part, np);
}

// ---------------------------------------------------------------- load
static void *zf(size_t n) { uint8_t *p = ph_alloc_fast(n + 80); memset(p, 0, n + 80); return p + ((16 - ((uintptr_t)p & 15)) & 15); } // 16-byte aligned for the vector loads
static void *zb(size_t n) { uint8_t *p = ph_alloc_big(n + 80); memset(p, 0, n + 80); return p + ((16 - ((uintptr_t)p & 15)) & 15); }
static void kv_init(kv_t *c, int H, int cap) {
    c->H = H; c->cap = cap;
    c->pos = zb(cap * sizeof(int));
    for (int i = 0; i < cap; i++) c->pos[i] = -1;
    c->k = zb((size_t)H * cap * HD); c->v = zb((size_t)H * cap * HD); c->ks = zb(H * cap * 4); c->vs = zb(H * cap * 4);
}
int ph_voice_len(const phonon_t *ph) { return ph->voice_len; }
phonon_t *ph_load(const void *blob, ph_opts_t o) {
    const uint8_t *p = blob;
    if (memcmp(p, "PHN1", 4)) { printf("phonon: not a blob\n"); return NULL; }
    g_nent = *(const uint32_t *)(p + 4);
    g_ents = (const ent_t *)(p + 8);
    size_t hdr = (8 + (size_t)g_nent * sizeof(ent_t) + 127) & ~(size_t)127;
    g_data = p + hdr;
    phonon_t *ph = zb(sizeof *ph); // in PSRAM: internal RAM goes to the buffers the kernels stream through
    ph->rope_c16 = zf(2 * MAXM * 32 * 2); ph->rope_s16 = zf(2 * MAXM * 32 * 2);
    ph->opt = o; ph->rng = o.seed ? o.seed : 1;
    ph->bos_in = F("bos_in"); ph->input_linear = F("input_linear"); ph->frame_bias = F("frame_bias");
    ph->voice = F("voice"); ph->voice_len = find("voice")->k / FD; ph->time = F("time");
    ph->onw = F("out_norm_w"); ph->onb = F("out_norm_b"); ph->eos_w = F("eos_w"); ph->eos_b = F("eos_b");
    ph->eos_threshold = F("eos_threshold")[0]; ph->emb_std = F("emb_std"); ph->emb_mean = F("emb_mean");
    const ent_t *te = find("text_emb");
    ph->text_q = (const int8_t *)(g_data + te->off); ph->text_s = (const float *)(g_data + te->soff);
    for (int i = 0; i < FLN; i++) {
        __typeof__(ph->fl[0]) *l = &ph->fl[i];
        l->n1w = F(nm("fl%d.n1w", i)); l->n1b = F(nm("fl%d.n1b", i)); l->n2w = F(nm("fl%d.n2w", i)); l->n2b = F(nm("fl%d.n2b", i));
        l->in = LIN(nm("fl%d.in", i)); l->out = LIN(nm("fl%d.out", i)); l->ff1 = LIN(nm("fl%d.ff1", i)); l->ff2 = LIN(nm("fl%d.ff2", i));
        kv_init(&l->kv, FH, FCAP);
    }
    ph->fn_in = LIN("fn.in"); ph->fn_cond = LIN("fn.cond"); ph->fn_fada = LIN("fn.fada"); ph->fn_fout = LIN("fn.fout");
    for (int i = 0; i < 5; i++) {
        ph->fn[i].ada = LIN(nm("fn%d.ada", i)); ph->fn[i].m0 = LIN(nm("fn%d.m0", i)); ph->fn[i].m2 = LIN(nm("fn%d.m2", i));
        ph->fn[i].lnw = F(nm("fn%d.lnw", i)); ph->fn[i].lnb = F(nm("fn%d.lnb", i));
    }
    ph->mup = LIN("mimi_up");
    for (int i = 0; i < MLN; i++) {
        __typeof__(ph->mt[0]) *l = &ph->mt[i];
        l->n1w = F(nm("mt%d.n1w", i)); l->n1b = F(nm("mt%d.n1b", i)); l->n2w = F(nm("mt%d.n2w", i)); l->n2b = F(nm("mt%d.n2b", i));
        l->ls1 = F(nm("mt%d.ls1", i)); l->ls2 = F(nm("mt%d.ls2", i));
        l->in = LIN(nm("mt%d.in", i)); l->out = LIN(nm("mt%d.out", i)); l->ff1 = LIN(nm("mt%d.ff1", i)); l->ff2 = LIN(nm("mt%d.ff2", i));
        kv_init(&l->kv, MH, MCAP);
    }
    ph->c0 = LIN("sea.c0"); ph->cout_ = LIN("sea.out"); ph->c0.id = 0; ph->cout_.id = 10;
    for (int s = 0; s < 3; s++) {
        ph->t[s] = LIN(nm("sea.t%d", s)); ph->t[s].id = 1 + s;
        ph->ra[s] = LIN(nm("sea.r%da", s)); ph->rb[s] = LIN(nm("sea.r%db", s)); ph->ra[s].id = 4 + s; ph->rb[s].id = 7 + s;
    }
    for (int i = 0; i < 32; i++) ph->inv_freq[i] = 1.f / powf(10000.f, i / 32.f);
    // scratch: one internal arena shared by SEANet and the Mimi transformer (never both at once)
    int any16 = ph->c0.a16 || ph->t[0].a16 || ph->t[1].a16 || ph->t[2].a16 || ph->ra[0].a16 || ph->ra[1].a16 || ph->ra[2].a16 || ph->rb[0].a16 || ph->rb[1].a16 || ph->rb[2].a16 || ph->cout_.a16;
    // in the arena: SEANet's accumulators and windows (its streams carry history rows, so they stay outside)
    size_t sea[] = { ACC_C * 4, any16 ? ACC_C * 4 : 0, (4 * SC + 2) * 32 * 2, (S1C + 1) * 128 * 2, (S0C + 1) * 256 * 2, (SC + 1) * 64 * 2 };
    // the Mimi transformer keeps its rows in int16 streams of its own and q, k, v and the feed-forward
    // in int16: x and h then serve only the flow prompt (FM rows), qkv and ff take int16
    size_t tr[] = { FM * FD * 4, FM * FD * 4, MAXB(MAXM * 3 * MD * 2, FM * 3 * FD * 4), MAXB(MAXM * MFF * 2, FM * FFF * 4),
                    MAXB(MAXM * MFF, FM * FFF), ACC_INTS * 4, MAXM * HD, MAXM * HD, MAXB(8 * MCAP, FM * FCAP) * 4, MAXB(8 * MCAP, FM * FCAP) * 4,
                    MAXB(8 * MCAP, FM * FCAP), MAXB(8 * MCAP, FM * FCAP) };
    size_t ssea = 0, str = 0;
    for (size_t i = 0; i < sizeof sea / sizeof sea[0]; i++) ssea += (sea[i] + 127) & ~(size_t)127;
    for (size_t i = 0; i < sizeof tr / sizeof tr[0]; i++) str += (tr[i] + 127) & ~(size_t)127;
    uint8_t *arena = (uint8_t *)zf((ssea > str ? ssea : str) + 128), *ap;
    arena = (uint8_t *)(((uintptr_t)arena + 127) & ~(uintptr_t)127); ap = arena; // cache-line aligned
    if (ph_after_scratch) ph_after_scratch(); // the weight streamer's slots, before the rest takes the remaining large blocks (sea16_init warns if a stream lands in PSRAM)
#define CARVE(n) (ap += ((n) + 127) & ~(size_t)127, (void *)(ap - (((n) + 127) & ~(size_t)127)))
    ph->cacc = CARVE(sea[0]); ph->cacc2 = any16 ? CARVE(sea[1]) : NULL;
    ph->win = CARVE(sea[2]); ph->win1 = CARVE(sea[3]); ph->win0 = CARVE(sea[4]); ph->win2 = CARVE(sea[5]);
    ap = arena;
    ph->big.x = CARVE(tr[0]); ph->big.h = CARVE(tr[1]); ph->big.qkv = CARVE(tr[2]); ph->big.ff = CARVE(tr[3]); ph->big.xq = CARVE(tr[4]); ph->big.acc = CARVE(tr[5]);
    ph->big.aq[0] = CARVE(tr[6]); ph->big.aq[1] = CARVE(tr[7]); ph->big.aacc[0] = CARVE(tr[8]); ph->big.aacc[1] = CARVE(tr[9]); ph->big.aP[0] = CARVE(tr[10]); ph->big.aP[1] = CARVE(tr[11]);
#undef CARVE
    // the flow step's own set (one row)
    ph->small.x = zf(FD * 4); ph->small.h = zf(FD * 4); ph->small.qkv = zf(3 * FD * 4); ph->small.ff = zf(FFF * 4); ph->small.xq = zf(FFF); ph->small.acc = zf(FFF * 4);
    for (int c = 0; c < 2; c++) { ph->small.aq[c] = zf(HD); ph->small.aacc[c] = zf(FCAP * 4); ph->small.aP[c] = zf(FCAP); }
    use_set(ph, 0);
    sea16_init(ph); mimi16_init(ph); mtape_build(ph);
    ph->fx = zf(FD * 4); ph->fy = zf(FD * 4); ph->fsy = zf(FD * 4); ph->fa = zf(3 * FD * 4); ph->ft = zf(FD * 4); ph->fu = zf(FD * 4);
    ph->noise = zf(LD * 4); ph->hn = zf(FD * 4);
    ph->up_part = zb(16 * MD * 4); ph->mx = zb(16 * MD * 4); ph->mx2 = zb(16 * MD * 4); // read a few times per frame: PSRAM is fine, internal RAM is scarce
    ph->temb = zb(MAXM * FD * 4);
    return ph;
}
void ph_mimi_stream_on(int on) { g_mws_on = on; }
