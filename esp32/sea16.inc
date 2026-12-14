// ================================================================ SEANet on int16 streams
// Included by phonon.c for the int8 blobs. Every stream between the convs is int16 with a float
// scale per segment of rows (the scale the conv epilogue chose for the rows it wrote at once), so
// nothing between the convs goes through float: an epilogue narrows the int32 accumulators to int16
// with a per-channel power of two and multiplier, and the next conv's prep rescales, applies the
// ELU and splits the values into the hi and lo int8 planes the kernel takes. The arithmetic is the
// PIE's (floor shifts, saturation to int16), so the board's vector loops and this C agree bit for bit.

static inline int32_t sat16i(int32_t x) { return x > 32767 ? 32767 : x < -32768 ? -32768 : x; }
static inline int32_t vmul16(int32_t a, int32_t b, int sar) { return sat16i((int32_t)(((int64_t)a * b) >> sar)); } // esp.vmul.s16
static inline int32_t vadd16(int32_t a, int32_t b) { return sat16i(a + b); }
static inline int32_t vsub16(int32_t a, int32_t b) { return sat16i(a - b); }

static void seg_set(st16_t *s, int r0, int r1, float sc, int32_t mx) { // rows [r0, r1) now carry this scale
    seg_t out[SEG_MAX + 2]; int n = 0;
    for (int i = 0; i < s->nseg; i++) {
        seg_t g = s->seg[i];
        if (g.r1 <= r0 || g.r0 >= r1) { out[n++] = g; continue; }
        if (g.r0 < r0) { seg_t a = g; a.r1 = r0; out[n++] = a; }
        if (g.r1 > r1) { seg_t b = g; b.r0 = r1; out[n++] = b; }
    }
    seg_t nw = { r0, r1, sc, mx }; out[n++] = nw;
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && out[j - 1].r0 > out[j].r0; j--) { seg_t t = out[j]; out[j] = out[j - 1]; out[j - 1] = t; }
    if (n > SEG_MAX) { printf("phonon: too many stream segments\n"); abort(); }
    memcpy(s->seg, out, n * sizeof(seg_t)); s->nseg = n;
}
static int pieces(const st16_t *s, int r0, int r1, piece_t *out) { // rows [r0, r1) as pieces, in order
    int n = 0, cov = 0;
    for (int i = 0; i < s->nseg; i++) {
        const seg_t *g = &s->seg[i]; int a = g->r0 > r0 ? g->r0 : r0, b = g->r1 < r1 ? g->r1 : r1;
        if (a >= b) continue;
        piece_t p = { s->d + (size_t)a * s->c, b - a, g->sc, g->mx }; out[n++] = p; cov += b - a;
    }
    if (cov != r1 - r0) { printf("phonon: stream rows %d..%d not covered (%d of %d)\n", r0, r1, cov, r1 - r0); abort(); }
    return n;
}
static int32_t max16(const int16_t *p, int n) { int32_t m = 0; for (int i = 0; i < n; i++) { int32_t v = p[i] < 0 ? -p[i] : p[i]; m = v > m ? v : m; } return m; }
static float seg_real_max(const st16_t *s, int r0, int r1) { // max |real| over rows [r0, r1)
    float m = 0;
    for (int i = 0; i < s->nseg; i++) { const seg_t *g = &s->seg[i]; if (g->r1 <= r0 || g->r0 >= r1) continue; float v = g->mx * g->sc; m = v > m ? v : m; }
    return m;
}
// a multiplier m >= 0 as M * 2^-sar with M <= 32767 and the largest sar <= 15 (M = floor, so x * M >> sar <= x * m)
static void fx_mul(float m, int32_t *M, int *sar) {
    int s = 15; while (s > 0 && m * (float)(1 << s) > 32767.f) s--;
    float v = floorf(m * (float)(1 << s)); *M = v > 32767.f ? 32767 : (int32_t)v; *sar = s;
}

// ---------------------------------------------------------------- ELU in int16
// e^-u for u = -t * s (t < 0): v = u / 16 in 1.15 (saturating: u >= 16 reads as 16), e^-v by a
// degree-4 polynomial, squared four times. ELU(t) = -(1 - e^-u) / s, as t vs that in a max (ELU >= x).
// Good to a few lsb when 1/s <= 4080 (the tensor's max is at least 8); below that the prep adds a
// second form for u <= 1, t * (1 - h(u)), h(u) = (u - 1 + e^-u) / u, exact where the first loses bits.
static const int16_t ELU_CP[5] = { 32767, -32751, 16241, -5042, 839 }; // e^-v on [0, 1], low degree first
static const int16_t ELU_CH[4] = { 16382, -5439, 1296, -184 };        // h(u) on [0, 1], u^1..u^4
#define ELU_FAST_INV 4080
typedef struct { int on, two; int32_t Mu, Mv, INV; int sar_u, sar_v; } elu16_t;
static void elu16_setup(elu16_t *e, float s) {
    e->on = 1;
    fx_mul(s * 2048.f, &e->Mv, &e->sar_v);
    float inv = 1.f / s; e->INV = inv > 32767.f ? 32767 : (int32_t)lrintf(inv);
    e->two = e->INV > ELU_FAST_INV;
    fx_mul(s * 32768.f, &e->Mu, &e->sar_u);
}
static inline int32_t elu16_fast(const elu16_t *e, int32_t t) { // what the PIE loop computes
    int32_t v = vmul16(t, -e->Mv, e->sar_v); v = v < 0 ? 0 : v;
    int32_t P = vmul16(ELU_CP[4], v, 15); P = vadd16(P, ELU_CP[3]); P = vmul16(P, v, 15); P = vadd16(P, ELU_CP[2]);
    P = vmul16(P, v, 15); P = vadd16(P, ELU_CP[1]); P = vmul16(P, v, 15); P = vadd16(P, ELU_CP[0]);
    int32_t E = vmul16(P, P, 15); E = vmul16(E, E, 15); E = vmul16(E, E, 15); E = vmul16(E, E, 15);
    int32_t e2 = vmul16(vsub16(32767, E), -e->INV, 15);
    return t > e2 ? t : e2;
}
static inline int32_t elu16_val(const elu16_t *e, int32_t t) {
    if (!e->two) return elu16_fast(e, t);
    int32_t u = vmul16(t, -e->Mu, e->sar_u);
    if (u > 32000) return elu16_fast(e, t);
    int32_t H = vmul16(ELU_CH[3], u, 15); H = vadd16(H, ELU_CH[2]); H = vmul16(H, u, 15); H = vadd16(H, ELU_CH[1]);
    H = vmul16(H, u, 15); H = vadd16(H, ELU_CH[0]); H = vmul16(H, u, 15);
    return t < 0 ? vmul16(t, vsub16(32767, H), 15) : t; // esp.vprelu.s16
}
// y rescaled by Mr * 2^-sar_r, the ELU when asked, then split: hi = (y + 128) >> 8, lo = y - 256 hi
static void prep16_rows_c(const int16_t *src, int n, int32_t Mr, int sar_r, const elu16_t *e, int8_t *hi, int8_t *lo) {
    for (int i = 0; i < n; i++) {
        int32_t y = vmul16(src[i], Mr, sar_r);
        if (e->on) y = elu16_val(e, y);
        int32_t yp = vadd16(y, 128), h = yp >> 8;
        hi[i] = (int8_t)h; lo[i] = (int8_t)(yp - (h << 8) - 128);
    }
}
#ifdef ESP_PLATFORM
static void prep16_rows_pie(const int16_t *src, int n, int32_t Mr, int sar_r, const elu16_t *e, int8_t *hi, int8_t *lo);
#endif
static void prep16_rows(const int16_t *src, int n, int32_t Mr, int sar_r, const elu16_t *e, int8_t *hi, int8_t *lo) {
#ifdef ESP_PLATFORM
    { int n16 = n & ~15; if (n16) prep16_rows_pie(src, n16, Mr, sar_r, e, hi, lo); src += n16; hi += n16; lo += n16; n -= n16; }
#endif
    prep16_rows_c(src, n, Mr, sar_r, e, hi, lo);
}
// The pieces (rows of c values, each at its scale) into L's window: hi plane at dst, lo plane after
// it. Returns the window's scale. A 16-bit layer reads both planes, the largest value as 32639; an
// int8 layer reads the hi plane alone, so its window is scaled to 32512 = 127 * 256 and the hi
// bytes, round(y / 256), are its int8 input at 256 times the scale.
static float prep16(phonon_t *ph, const piece_t *pc, int npc, int c, int elu, const lin_t *L, int8_t *dst, int part, int np) {
    int n = 0; float top = 0;
    for (int i = 0; i < npc; i++) { n += pc[i].rows * c; float m = pc[i].mx * pc[i].sc; top = m > top ? m : top; }
    float s = top > 0 ? top / (L->a16 ? 32639.f : 32512.f) : 1.f;
    elu16_t e; memset(&e, 0, sizeof e);
    if (elu) elu16_setup(&e, s);
    int8_t *lo = dst + n; int off = 0;
    ph->win_lo = n;
    for (int i = 0; i < npc; i++) {
        int32_t Mr; int sar; fx_mul(pc[i].mx > 0 ? pc[i].sc / s : 0.0, &Mr, &sar);
        int a, b; split(pc[i].rows, part, np, &a, &b);
        if (b > a) { prep16_rows(pc[i].p + (size_t)a * c, (b - a) * c, Mr, sar, &e, dst + off + a * c, lo + off + a * c); }
        off += pc[i].rows * c;
    }
    ph_barrier(np);
    return L->a16 ? s : s * 256.f;
}

// ---------------------------------------------------------------- conv epilogue in int16
// pass 1: hi <- (hi << 8) + lo (the 16-bit activation's two planes), and each column's max |value|
static inline void epi_comb_c(int32_t *hi, const int32_t *lo, int rows, int ldc, int c0, int c1, int32_t *cmax) {
    for (int j = c0; j < c1; j++) cmax[j] = 0;
    for (int r = 0; r < rows; r++) {
        int32_t *a = hi + (size_t)r * ldc; const int32_t *l = lo ? lo + (size_t)r * ldc : NULL;
        for (int j = c0; j < c1; j++) { int32_t v = lo ? (int32_t)((uint32_t)a[j] << 8) + l[j] : a[j]; a[j] = v; v = v < 0 ? -v : v; cmax[j] = v > cmax[j] ? v : cmax[j]; }
    }
}
// pass 2: y = ((acc >> sh1) * E >> 15) * M >> sarm + B [+ x * Ms >> sar_s], returning max |y|
static int32_t epi_out_c(const int32_t *acc, int rows, int ldc, int c0, int c1, int sh1, int sarm, const int16_t *E, const int16_t *M, const int16_t *B,
                         int16_t *y, int ys, const int16_t *x, int xs, int32_t Ms, int sar_s) {
    int32_t mx = 0;
    for (int r = 0; r < rows; r++) {
        const int32_t *a = acc + (size_t)r * ldc; int16_t *yr = y + (size_t)r * ys; const int16_t *xr = x ? x + (size_t)r * xs : NULL;
        for (int j = c0; j < c1; j++) {
            int32_t t = sat16i(a[j] >> sh1);
            t = vmul16(t, E[j], 15); t = vmul16(t, M[j], sarm);
            if (xr) t = vadd16(t, vmul16(xr[j], Ms, sar_s));
            t = vadd16(t, B[j]);
            yr[j] = (int16_t)t; int32_t v = t == -32768 ? 0 : t < 0 ? -t : t; mx = v > mx ? v : mx; // esp.vabs.16 leaves -32768 as is
        }
    }
    return mx;
}
#ifdef ESP_PLATFORM
#include "sea16_pie.h"
#define epi_comb epi_comb_pie
#define epi_out epi_out_pie
#else
#define epi_comb epi_comb_c
#define epi_out epi_out_c
#endif
typedef struct { int sh1, sarm; float sy; } eplan_t;
// From the reductions: the largest |acc| (sh1 narrows it to 15 bits), the bound on |y| in real units
// (its scale), and the largest per-channel factor (sarm keeps its multiplier in 15 bits).
static void epi_plan(eplan_t *pl, int32_t gmax, float bound, float cmaxf) {
    pl->sh1 = 0; while ((gmax >> pl->sh1) > 32767) pl->sh1++;
    pl->sy = bound > 0 ? bound / 32639.f : 1.f;
    float kmax = cmaxf * (float)(1 << pl->sh1) / pl->sy;
    pl->sarm = 15; while (pl->sarm > 0 && kmax * (float)(1 << pl->sarm) > 32767.f) pl->sarm--;
}
// columns [c0, c1): the power of two E (a right shift by e, exact) and multiplier M of each channel's
// factor c = sx * s_j, and its bias in output units
static void epi_cols(const eplan_t *pl, float sx, const float *s, const float *bias, int c0, int c1, int16_t *E, int16_t *M, int16_t *B) {
    float f = (float)(1 << pl->sh1) / pl->sy * sx * (float)(1 << pl->sarm), ib = 1.f / pl->sy;
    for (int j = c0; j < c1; j++) {
        float k = s[j] * f; int e = 0; // the multiplier at e = 0; e = 14 - floor(log2 k) puts it in [16384, 32768)
        union { float f; uint32_t u; } kb = { k };
        if (k > 0) { e = 14 - ((int)(kb.u >> 23) - 127); if (e < 0) e = 0; if (e > 15) e = 15; }
        E[j] = e ? (int16_t)(1 << (15 - e)) : 32767; // e = 0: as close to 1 as int16 gets (a - 1 for positive a)
        float m = k * (float)(1 << e) + 0.5f; M[j] = (int16_t)(m > 32767.f ? 32767 : (int)m);
        float b = bias ? bias[j] * ib : 0; b += b >= 0 ? 0.5f : -0.5f; B[j] = (int16_t)(b > 32767.f ? 32767 : b < -32768.f ? -32768 : (int)b);
    }
}
enum { K_STORE, K_ADD, K_PCM };
// x . w over kp (a multiple of 16) int8 values: the last conv has one output, which the 16-column gemm
// would compute 16 times over
static inline int32_t dot8(const int8_t *x, const int8_t *w, int kp) {
#ifdef ESP_PLATFORM
    register const int8_t *px __asm__("a0") = x; register const int8_t *pw __asm__("a1") = w; register int n __asm__("a2") = kp / 16;
    register int32_t r __asm__("a3"); register int z __asm__("a4") = 0;
    __asm__ volatile("esp.zero.xacc\n"
        "1:\n" "esp.vld.128.ip q0, %[x], 16\n" "esp.vld.128.ip q1, %[w], 16\n" "esp.vmulas.s8.xacc q0, q1\n"
        "addi %[n], %[n], -1\n" "bnez %[n], 1b\n"
        "esp.srs.s.xacc %[r], %[z]\n"
        : [x] "+r"(px), [w] "+r"(pw), [n] "+r"(n), [r] "=r"(r) : [z] "r"(z) : "memory");
    return r;
#else
    int32_t s = 0; for (int i = 0; i < kp; i++) s += x[i] * w[i]; return s;
#endif
}
// conv as a gemm over window rows (row t reads k = taps * cin values from win + t * rs; a 16-bit
// layer's lo plane follows the hi plane), its output into stream rows from orow0 (K_STORE), added
// to them (K_ADD), or as float samples (K_PCM, one output). sx is the window's scale.
static void conv16(phonon_t *ph, const lin_t *L, const int8_t *win, int rs, int m, float sx, int kind, st16_t *out, int orow0, float *pcm, int part, int np) {
    size_t lo_off = ph->win_lo; // the lo plane follows the hi plane (prep16 records its size)
    // a layer with big weights runs all its rows per weight block, so the block is streamed from PSRAM
    // once: its accumulators (m x np) live in PSRAM. A small layer's weights come cheap, so its rows
    // go through the internal accumulators in chunks.
    int big = (size_t)L->np * L->kp > 32768 && (size_t)m * L->np * 4 <= BACC_BYTES;
    int R = big ? m : ACC_C / L->np; if (R > m) R = m;
    int32_t *acc1 = big ? ph->bacc : ph->cacc, *acc2 = big ? ph->bacc2 : ph->cacc2;
    g_rg = big ? m : RG;
    int rpa = kind == K_PCM ? 1 : L->n / out->c; // output stream rows per acc row
    static float g_smax[11]; static int g_smax_ok[11]; // each layer's largest per-channel scale
    if (!g_smax_ok[L->id]) { float m = 0; for (int j = 0; j < L->n; j++) m = L->s[j] > m ? L->s[j] : m; g_smax[L->id] = m; g_smax_ok[L->id] = 1; }
    float smax = g_smax[L->id];
    int c0, c1; split(L->np / 8, part, np, &c0, &c1); c0 *= 8; c1 *= 8;
    for (int r0 = 0; r0 < m; r0 += R) {
        int r1 = r0 + R < m ? r0 + R : m, rows = r1 - r0;
        int byrows = !(L->np / 16 >= 2 * np || rows < 2 * np); // as qgemm2 splits the work: each core then handles the rows it computed
        int ra = 0, rb = rows, ec0 = c0, ec1 = c1;
        if (byrows) { split(rows, part, np, &ra, &rb); ec0 = 0; ec1 = L->np; }
        if (kind == K_PCM && L->n == 1 && ph->wout) { // one output: a dot product per row
            int a, b; split(rows, part, np, &a, &b);
            const int8_t *wh = win + (size_t)r0 * rs, *wl = win + lo_off + (size_t)r0 * rs;
            for (int r = a; r < b; r++) {
                int32_t v = dot8(wh + (size_t)r * rs, ph->wout, L->kp);
                if (L->a16) v = (int32_t)((uint32_t)v << 8) + dot8(wl + (size_t)r * rs, ph->wout, L->kp);
                pcm[r0 + r] = (float)v * sx * L->s[0] + L->b[0];
            }
            ph_barrier(np);
            continue;
        }
        qgemm2(win + (size_t)r0 * rs, L->a16 ? win + lo_off + (size_t)r0 * rs : NULL, rs, rows, L->q, L->kp, L->np / 16, L->kp * 16, acc1, acc2, L->np, part, np);
        ph_barrier(np);
        if (kind == K_PCM) {
            int a, b; split(rows, part, np, &a, &b);
            for (int r = a; r < b; r++) {
                int32_t v = L->a16 ? (int32_t)((uint32_t)acc1[(size_t)r * L->np] << 8) + acc2[(size_t)r * L->np] : acc1[(size_t)r * L->np];
                pcm[r0 + r] = (float)v * sx * L->s[0] + L->b[0];
            }
            ph_barrier(np);
            continue;
        }
        int o0 = orow0 + r0 * rpa, o1 = orow0 + r1 * rpa;
        eplan_t pl;
        // pass 1 on this core's part, then the reductions every core needs for the plan
        int32_t *cmax = byrows ? ph->cmax2 + part * 1536 : ph->cmax;
        epi_comb(acc1 + (size_t)ra * L->np, L->a16 ? acc2 + (size_t)ra * L->np : NULL, rb - ra, L->np, ec0, ec1, cmax);
        if (byrows) { // the columns' maxima over both cores' rows
            ph_barrier(np);
            for (int j = c0; j < c1; j++) { int32_t v = 0; for (int p = 0; p < np; p++) v = ph->cmax2[p * 1536 + j] > v ? ph->cmax2[p * 1536 + j] : v; ph->cmax[j] = v; }
        }
        int32_t gm = 0; float bd = 0;
        for (int j = c0; j < c1 && j < L->n; j++) { int32_t v = ph->cmax[j]; gm = v > gm ? v : gm; float b = v * sx * L->s[j] + (L->b ? fabsf(L->b[j]) : 0.f); bd = b > bd ? b : bd; }
        for (int j = L->n; j < c1; j++) { int32_t v = ph->cmax[j]; gm = v > gm ? v : gm; } // padding columns: zero weights, but keep sh1 honest
        ph->redi[part] = gm; ph->red[part] = bd;
        ph_barrier(np);
        gm = 0; bd = 0; for (int p = 0; p < np; p++) { gm = ph->redi[p] > gm ? ph->redi[p] : gm; bd = ph->red[p] > bd ? ph->red[p] : bd; }
        if (kind == K_ADD) bd += seg_real_max(out, o0, o1);
        epi_plan(&pl, gm, bd, smax * sx);
        epi_cols(&pl, sx, L->s, L->b, ec0, ec1 < L->n ? ec1 : L->n, ph->E16, ph->M16, ph->B16);
        for (int j = L->n; j < ec1; j++) { ph->E16[j] = 0; ph->M16[j] = 0; ph->B16[j] = 0; }
        if (byrows) ph_barrier(np); // both cores planned the same columns: fine either way, but the arrays must be complete
        int16_t *y = out->d + (size_t)o0 * out->c; int ys = L->n; int32_t mx = 0;
        if (kind == K_STORE) mx = epi_out(acc1 + (size_t)ra * L->np, rb - ra, L->np, ec0, ec1, pl.sh1, pl.sarm, ph->E16, ph->M16, ph->B16, y + (size_t)ra * ys, ys, NULL, 0, 0, 0);
        else { // the residual rows come in their segments' scales
            piece_t pc[SEG_MAX]; int n = pieces(out, o0 + ra, o0 + rb, pc), r = ra;
            for (int i = 0; i < n; i++) {
                int32_t Ms; int sar_s; fx_mul(pc[i].mx > 0 ? pc[i].sc / pl.sy : 0.0, &Ms, &sar_s);
                int32_t v = epi_out(acc1 + (size_t)r * L->np, pc[i].rows, L->np, ec0, ec1, pl.sh1, pl.sarm, ph->E16, ph->M16, ph->B16, y + (size_t)r * ys, ys, pc[i].p, ys, Ms, sar_s);
                mx = v > mx ? v : mx; r += pc[i].rows;
            }
        }
        ph->redi[part] = mx;
        ph_barrier(np);
        if (part == 0) { mx = 0; for (int p = 0; p < np; p++) mx = ph->redi[p] > mx ? ph->redi[p] : mx; seg_set(out, o0, o1, pl.sy, mx); }
    }
    g_rg = RG;
    ph_barrier(np);
}
// stream rows [h, h + 2) are the last two pre-residual rows of the previous call, rows [h + 2, h + 2 + T) this call's
static void resblock16(phonon_t *ph, int s, st16_t *st, int h, int T, int c, int part, int np) {
    st16_t *hb = &ph->HB; hb->c = c / 2; hb->rows = T; hb->nseg = 0;
    piece_t pc[SEG_MAX]; int n = pieces(st, h, h + 2 + T, pc);
    float sx = prep16(ph, pc, n, c, 1, &ph->ra[s], ph->win, part, np);
    conv16(ph, &ph->ra[s], ph->win, c, T, sx, K_STORE, hb, 0, NULL, part, np);
    n = pieces(hb, 0, T, pc);
    float sh = prep16(ph, pc, n, c / 2, 1, &ph->rb[s], ph->win, part, np);
    if (part == 0) { // the next call's history: this call's last two rows before the residual add
        memcpy(ph->hist16, st->d + (size_t)(h + T) * c, 2 * c * 2);
        piece_t hp[SEG_MAX]; int k = pieces(st, h + T, h + T + 2, hp), r = 0;
        for (int i = 0; i < k; i++) for (int j = 0; j < hp[i].rows; j++, r++) { ph->hist_sc[r] = hp[i].sc; ph->hist_mx[r] = max16(ph->hist16 + r * c, c); }
    }
    ph_barrier(np);
    conv16(ph, &ph->rb[s], ph->win, c / 2, T, sh, K_ADD, st, h + 2, NULL, part, np);
    if (part == 0) { memcpy(st->d + (size_t)h * c, ph->hist16, 2 * c * 2); seg_set(st, h, h + 1, ph->hist_sc[0], ph->hist_mx[0]); seg_set(st, h + 1, h + 2, ph->hist_sc[1], ph->hist_mx[1]); }
    ph_barrier(np);
}
// row `to` of the stream becomes a copy of row `from`, with its scale (a transposed conv's history row)
static void row_copy(st16_t *st, int to, int from) {
    memcpy(st->d + (size_t)to * st->c, st->d + (size_t)from * st->c, st->c * 2);
    piece_t p[SEG_MAX]; pieces(st, from, from + 1, p);
    seg_set(st, to, to + 1, p[0].sc, max16(st->d + (size_t)to * st->c, st->c));
}
// Stream layouts: S0 [1 + 16][256] (row 0: the previous frame's last row, t0's history);
// S1 [1 + 2 + 48][128] and S2 [1 + 2 + 60][64] (row 0: the previous chunk's last post-residual row for
// the next transposed conv; rows 1-2: the resblock's history); S3 [2 + 240][32]; HF [2][32]: the
// final conv's history. A transposed conv is a kernel-2 conv over its input rows (export.py), so it
// reads one history row and writes S rows per input row.
static void seanet16(phonon_t *ph, int which, float *pcm, int part, int np) {
    st16_t *S0 = &ph->S0, *S1 = &ph->S1, *S2 = &ph->S2, *S3 = &ph->S3, *HF = &ph->HF, *X = &ph->X[which], *HX = &ph->HX;
    piece_t pc[SEG_MAX]; int n;
    // first conv, 128 -> 256, kernel 3, from the Mimi transformer's int16 frame: window = 2 history rows + 16 new
    n = pieces(HX, 0, 2, pc); n += pieces(X, 0, 16, pc + n);
    float sx = prep16(ph, pc, n, MD, 0, &ph->c0, ph->win, part, np);
    conv16(ph, &ph->c0, ph->win, MD, 16, sx, K_STORE, S0, 1, NULL, part, np);
    if (part == 0) { // the next frame's history: this frame's last two rows
        memcpy(HX->d, X->d + 14 * MD, 2 * MD * 2);
        for (int r = 0; r < 2; r++) seg_set(HX, r, r + 1, X->seg[0].sc, max16(HX->d + r * MD, MD));
    }
    for (int h0 = 0; h0 < 16 / S0C; h0++) {
        n = pieces(S0, h0 * S0C, h0 * S0C + S0C + 1, pc);
        sx = prep16(ph, pc, n, 256, 1, &ph->t[0], ph->win0, part, np);
        conv16(ph, &ph->t[0], ph->win0, 256, S0C, sx, K_STORE, S1, 3, NULL, part, np);
        resblock16(ph, 0, S1, 1, 6 * S0C, 128, part, np);
        for (int c1 = 0; c1 < 6 * S0C / S1C; c1++) {
            n = pieces(S1, c1 ? 3 + c1 * S1C - 1 : 0, c1 ? 3 + c1 * S1C : 1, pc);
            n += pieces(S1, 3 + c1 * S1C, 3 + c1 * S1C + S1C, pc + n);
            float s1x = prep16(ph, pc, n, 128, 1, &ph->t[1], ph->win1, part, np);
            conv16(ph, &ph->t[1], ph->win1, 128, S1C, s1x, K_STORE, S2, 3, NULL, part, np);
            resblock16(ph, 1, S2, 1, 5 * S1C, 64, part, np);
            for (int c2 = 0; c2 < 5 * S1C / SC; c2++) {
                n = pieces(S2, c2 ? 3 + c2 * SC - 1 : 0, c2 ? 3 + c2 * SC : 1, pc);
                n += pieces(S2, 3 + c2 * SC, 3 + c2 * SC + SC, pc + n);
                float s2x = prep16(ph, pc, n, 64, 1, &ph->t[2], ph->win2, part, np);
                conv16(ph, &ph->t[2], ph->win2, 64, SC, s2x, K_STORE, S3, 2, NULL, part, np);
                resblock16(ph, 2, S3, 0, 4 * SC, 32, part, np);
                // final conv 32 -> 1, kernel 3, over its own two history rows
                n = pieces(HF, 0, 2, pc); n += pieces(S3, 2, 2 + 4 * SC, pc + n);
                float fx = prep16(ph, pc, n, 32, 1, &ph->cout_, ph->win, part, np);
                conv16(ph, &ph->cout_, ph->win, 32, 4 * SC, fx, K_PCM, NULL, 0, pcm + ((h0 * 6 * S0C + c1 * S1C) * 5 + c2 * SC) * 4, part, np);
                if (part == 0) { // the final conv's history: the last two post-residual rows
                    memcpy(HF->d, S3->d + (size_t)(4 * SC) * 32, 2 * 32 * 2);
                    piece_t hp[SEG_MAX]; int k = pieces(S3, 4 * SC, 4 * SC + 2, hp), r = 0;
                    for (int i = 0; i < k; i++) for (int j = 0; j < hp[i].rows; j++, r++) seg_set(HF, r, r + 1, hp[i].sc, max16(HF->d + r * 32, 32));
                }
                ph_barrier(np);
            }
            if (part == 0) row_copy(S2, 0, 3 + 5 * S1C - 1);
            ph_barrier(np);
        }
        if (part == 0) row_copy(S1, 0, 3 + 6 * S0C - 1);
        ph_barrier(np);
    }
    if (part == 0) row_copy(S0, 0, 16);
    ph_barrier(np);
}
static void st16_init(st16_t *s, int rows, int c) { s->d = zf((size_t)rows * c * 2); s->c = c; s->rows = rows; s->nseg = 0; seg_set(s, 0, rows, 1.f, 0); }
static void sea16_init(phonon_t *ph) {
    st16_init(&ph->S0, 1 + 16, 256); st16_init(&ph->S1, 3 + 6 * S0C, 128); st16_init(&ph->S2, 3 + 5 * S1C, 64); st16_init(&ph->S3, 2 + 4 * SC, 32);
    st16_init(&ph->HF, 2, 32); ph->HB.d = zf(MAXB(6 * S0C * 64, MAXB(5 * S1C * 32, 4 * SC * 16)) * 2);
    st16_init(&ph->X[0], 16, MD); st16_init(&ph->X[1], 16, MD); st16_init(&ph->HX, 2, MD);
    ph->hist16 = zf(2 * 128 * 2);
    ph->cmax = zf(1536 * 4); ph->cmax2 = zf(2 * 1536 * 4); ph->E16 = zf(1536 * 2); ph->M16 = zf(1536 * 2); ph->B16 = zf(1536 * 2);
    ph->bacc = zb(BACC_BYTES); ph->bacc2 = zb(BACC_BYTES);
    if (ph->cout_.n == 1 && ph->cout_.kp % 16 == 0 && ph->cout_.np == 16) { // the last conv's one column, contiguous
        ph->wout = zf(ph->cout_.kp);
        for (int i = 0; i < ph->cout_.kp; i++) ph->wout[i] = ph->cout_.q[(size_t)i * 16];
    }
#ifdef ESP_PLATFORM
    // These must be in internal RAM: with the streams in PSRAM the board's output is wrong (a hazard
    // between the vector unit's stores and later loads that only shows there; not found yet)
    const void *need[] = { ph->S0.d, ph->S1.d, ph->S2.d, ph->S3.d, ph->HF.d, ph->HB.d, ph->X[0].d, ph->X[1].d, ph->HX.d, ph->hist16 };
    for (size_t i = 0; i < sizeof need / sizeof need[0]; i++)
        if ((uintptr_t)need[i] < 0x4FF00000 || (uintptr_t)need[i] >= 0x4FFC0000) printf("WARNING: SEANet buffer %d is not in internal RAM (%p): the output will be wrong\n", (int)i, need[i]);
#endif
}
