// The Mimi transformer's int16 glue on the PIE vector unit: the same arithmetic as the C in mimi16.inc.
#pragma once

// pass 2 of a linear's epilogue with per-row factors R: y = (((acc >> sh1) * E >> 15) * M >> sarm) * R_r >> 15
static void epi_out_r_pie(const int32_t *acc, int rows, int ldc, int c0, int c1, int sh1, int sarm, const int16_t *E, const int16_t *M, const int16_t *R, int16_t *y, int ys) {
    int16_t cst[16] __attribute__((aligned(16)));
    for (int j = c0; j < c1; j += 8) {
        memcpy(cst, E + j, 16); memcpy(cst + 8, M + j, 16);
        register const int32_t *pa_ __asm__("a0") = acc + j; register int16_t *py_ __asm__("a1") = y + j;
        register int sa_ __asm__("a2") = ldc * 4 - 16; register int sy_ __asm__("a3") = ys * 2;
        register int sar_ __asm__("a4"); register const int16_t *pc_ __asm__("a5") = cst; register const int16_t *pr_ __asm__("s0") = R;
        int cnt = rows >> 1, odd = rows & 1;
        __asm__ volatile(
            "esp.vld.128.ip q4, %[c], 16\n" "esp.vld.128.ip q5, %[c], 16\n"
            "beqz %[n], 2f\n"
            "1:\n"
            "esp.vld.128.ip q0, %[a], 16\n" "esp.vld.128.xp q1, %[a], %[sa]\n"
            "esp.vld.128.ip q2, %[a], 16\n" "esp.vld.128.xp q3, %[a], %[sa]\n"
            "mv %[sar], %[sh1]\n" "esp.movx.w.sar %[sar]\n"
            "esp.vsr.s32 q0, q0\n" "esp.vsr.s32 q1, q1\n" "esp.vsr.s32 q2, q2\n" "esp.vsr.s32 q3, q3\n"
            "esp.vunzip.16 q0, q1\n" "esp.vunzip.16 q2, q3\n"
            "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n"
            "esp.vmul.s16 q0, q0, q4\n" "esp.vmul.s16 q2, q2, q4\n"
            "mv %[sar], %[sm]\n" "esp.movx.w.sar %[sar]\n"
            "esp.vmul.s16 q0, q0, q5\n" "esp.vmul.s16 q2, q2, q5\n"
            "esp.vldbc.16.ip q6, %[r], 2\n" "esp.vldbc.16.ip q7, %[r], 2\n"
            "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n"
            "esp.vmul.s16 q0, q0, q6\n" "esp.vmul.s16 q2, q2, q7\n"
            "esp.vst.128.xp q0, %[y], %[sy]\n" "esp.vst.128.xp q2, %[y], %[sy]\n"
            "addi %[n], %[n], -1\n" "bnez %[n], 1b\n"
            "2:\n" "beqz %[odd], 3f\n"
            "esp.vld.128.ip q0, %[a], 16\n" "esp.vld.128.xp q1, %[a], %[sa]\n"
            "mv %[sar], %[sh1]\n" "esp.movx.w.sar %[sar]\n"
            "esp.vsr.s32 q0, q0\n" "esp.vsr.s32 q1, q1\n" "esp.vunzip.16 q0, q1\n"
            "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q0, q0, q4\n"
            "mv %[sar], %[sm]\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q0, q0, q5\n"
            "esp.vldbc.16.ip q6, %[r], 2\n" "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q0, q0, q6\n"
            "esp.vst.128.xp q0, %[y], %[sy]\n"
            "3:\n" "fence rw, rw\n"
            : [a] "+r"(pa_), [y] "+r"(py_), [c] "+r"(pc_), [r] "+r"(pr_), [n] "+r"(cnt), [sar] "=&r"(sar_)
            : [sa] "r"(sa_), [sy] "r"(sy_), [sh1] "r"(sh1), [sm] "r"(sarm), [odd] "r"(odd) : "memory");
    }
}
// n (a multiple of 8) values to int8: q = (x + h) * F >> sar
static void quant16_pie(const int16_t *x, int n, int32_t F, int sar, int32_t h, int8_t *q) {
    int16_t cst[16] __attribute__((aligned(16)));
    for (int i = 0; i < 8; i++) { cst[i] = (int16_t)F; cst[8 + i] = (int16_t)h; }
    register const int16_t *px_ __asm__("a0") = x; register int8_t *pq_ __asm__("a1") = q; register const int16_t *pc_ __asm__("a2") = cst; register int sar_ __asm__("a3") = sar;
    int cnt = n >> 4, odd = n & 8;
    __asm__ volatile(
        "esp.movx.w.sar %[sar]\n" "esp.vld.128.ip q6, %[c], 16\n" "esp.vld.128.ip q7, %[c], 16\n"
        "beqz %[n], 2f\n"
        "1:\n"
        "esp.vld.128.ip q0, %[x], 16\n" "esp.vld.128.ip q1, %[x], 16\n"
        "esp.vadd.s16 q0, q0, q7\n" "esp.vadd.s16 q1, q1, q7\n"
        "esp.vmul.s16 q0, q0, q6\n" "esp.vmul.s16 q1, q1, q6\n"
        "esp.vunzip.8 q0, q1\n" "esp.vst.128.ip q0, %[q], 16\n"
        "addi %[n], %[n], -1\n" "bnez %[n], 1b\n"
        "2:\n" "beqz %[odd], 3f\n"
        "esp.vld.128.ip q0, %[x], 16\n" "esp.vadd.s16 q0, q0, q7\n" "esp.vmul.s16 q0, q0, q6\n" "esp.vunzip.8 q0, q1\n" "esp.vst.l.64.ip q0, %[q], 8\n"
        "3:\n" "fence rw, rw\n"
        : [x] "+r"(px_), [q] "+r"(pq_), [c] "+r"(pc_), [n] "+r"(cnt) : [sar] "r"(sar_), [odd] "r"(odd) : "memory");
}
// max |x| over n (a multiple of 8) values (-32768 counts as nothing, as esp.vabs.16 leaves it)
static int32_t max16_pie(const int16_t *x, int n) {
    int16_t out[8] __attribute__((aligned(16)));
    register const int16_t *px_ __asm__("a0") = x; register int16_t *po_ __asm__("a1") = out;
    int cnt = n >> 4, odd = n & 8;
    __asm__ volatile(
        "esp.zero.q q7\n" "beqz %[n], 2f\n"
        "1:\n"
        "esp.vld.128.ip q0, %[x], 16\n" "esp.vld.128.ip q1, %[x], 16\n"
        "esp.vabs.16 q0, q0\n" "esp.vabs.16 q1, q1\n" "esp.vmax.s16 q7, q7, q0\n" "esp.vmax.s16 q7, q7, q1\n"
        "addi %[n], %[n], -1\n" "bnez %[n], 1b\n"
        "2:\n" "beqz %[odd], 3f\n"
        "esp.vld.128.ip q0, %[x], 16\n" "esp.vabs.16 q0, q0\n" "esp.vmax.s16 q7, q7, q0\n"
        "3:\n" "esp.vst.128.ip q7, %[o], 16\n" "fence rw, rw\n"
        : [x] "+r"(px_), [o] "+r"(po_), [n] "+r"(cnt) : [odd] "r"(odd) : "memory");
    int32_t m = 0; for (int i = 0; i < 8; i++) m = out[i] > m ? out[i] : m;
    return m;
}
static void rope16_pie(int16_t *x, const int16_t *c, const int16_t *s, int H) {
    for (int hh = 0; hh < H; hh++) {
        register int16_t *px_ __asm__("a0") = x + hh * HD; register int16_t *pw_ __asm__("a1") = x + hh * HD;
        register const int16_t *pc_ __asm__("a2") = c, *ps_ __asm__("a3") = s; register int sar_ __asm__("a4") = 15;
        int cnt = 4;
        __asm__ volatile(
            "esp.movx.w.sar %[sar]\n"
            "1:\n"
            "esp.vld.128.ip q0, %[x], 16\n" "esp.vld.128.ip q1, %[x], 16\n" "esp.vunzip.16 q0, q1\n"
            "esp.vld.128.ip q2, %[c], 16\n" "esp.vld.128.ip q3, %[s], 16\n"
            "esp.vmul.s16 q4, q0, q2\n" "esp.vmul.s16 q5, q1, q3\n" "esp.vsub.s16 q4, q4, q5\n"
            "esp.vmul.s16 q5, q0, q3\n" "esp.vmul.s16 q6, q1, q2\n" "esp.vadd.s16 q5, q5, q6\n"
            "esp.vzip.16 q4, q5\n" "esp.vst.128.ip q4, %[w], 16\n" "esp.vst.128.ip q5, %[w], 16\n"
            "addi %[n], %[n], -1\n" "bnez %[n], 1b\n" "fence rw, rw\n"
            : [x] "+r"(px_), [w] "+r"(pw_), [c] "+r"(pc_), [s] "+r"(ps_), [n] "+r"(cnt) : [sar] "r"(sar_) : "memory");
    }
}
// lanes [i0, 16) and [0, i1) of a 16-lane block, as two 8-lane halves
static int16_t g_lomask[17][16] __attribute__((aligned(16))), g_himask[17][16] __attribute__((aligned(16)));
static int g_masks_ok;
static void masks_init(void) { // identical on every core, so a race here is harmless
    for (int k = 0; k <= 16; k++) for (int i = 0; i < 16; i++) { g_lomask[k][i] = i >= k ? -1 : 0; g_himask[k][i] = i < k ? -1 : 0; }
    g_masks_ok = 1;
}
// one row's softmax (see softmax16_c): scores narrowed, scaled, masked and their max (pass 1), then
// the weights e^-(d/16) by the e^-v polynomial squared four times, their sum in the QACC, the
// probabilities to int8 (pass 2)
static void softmax16_pie(const int32_t *acc, int nb, int sh, const int16_t *Mb, int sarm, const int *i0, const int *i1, const int16_t *mv, int8_t *P, int32_t *sum) {
    if (!g_masks_ok) masks_init();
    int16_t s[MCAP] __attribute__((aligned(16))), cst[32] __attribute__((aligned(16)));
    int64_t qa[8] __attribute__((aligned(16)));
    { // pass 1
        register const int32_t *pa_ __asm__("a0") = acc; register int16_t *ps_ __asm__("a1") = s; register const int16_t *pm_ __asm__("a2") = Mb;
        register const int16_t *pl_ __asm__("a3"), *ph_ __asm__("a4"); register int sar_ __asm__("a5"); register int16_t *po_ __asm__("s0") = cst;
        for (int i = 0; i < 8; i++) cst[i] = -32768;
        __asm__ volatile("esp.vld.128.ip q7, %[o], 16\n" "esp.orq q6, q7, q7\n" : [o] "+r"(po_) :: "memory"); // q7 = -32768s (masked lanes), q6 = the running max
        for (int b = 0; b < nb; b++) {
            pl_ = g_lomask[i0[b]]; ph_ = g_himask[i1[b]];
            __asm__ volatile(
                "esp.vld.128.ip q0, %[a], 16\n" "esp.vld.128.ip q1, %[a], 16\n" "esp.vld.128.ip q2, %[a], 16\n" "esp.vld.128.ip q3, %[a], 16\n"
                "mv %[sar], %[sh]\n" "esp.movx.w.sar %[sar]\n"
                "esp.vsr.s32 q0, q0\n" "esp.vsr.s32 q1, q1\n" "esp.vsr.s32 q2, q2\n" "esp.vsr.s32 q3, q3\n"
                "esp.vunzip.16 q0, q1\n" "esp.vunzip.16 q2, q3\n"
                "esp.vldbc.16.ip q4, %[m], 2\n" "mv %[sar], %[sm]\n" "esp.movx.w.sar %[sar]\n"
                "esp.vmul.s16 q0, q0, q4\n" "esp.vmul.s16 q2, q2, q4\n"
                "esp.vld.128.ip q1, %[l], 16\n" "esp.vld.128.ip q3, %[h], 16\n" "esp.andq q1, q1, q3\n"   // lanes 0-7 valid
                "esp.vld.128.ip q4, %[l], -16\n" "esp.vld.128.ip q5, %[h], -16\n" "esp.andq q4, q4, q5\n" // lanes 8-15
                "esp.andq q0, q0, q1\n" "esp.notq q1, q1\n" "esp.andq q1, q1, q7\n" "esp.orq q0, q0, q1\n"
                "esp.andq q2, q2, q4\n" "esp.notq q4, q4\n" "esp.andq q4, q4, q7\n" "esp.orq q2, q2, q4\n"
                "esp.vmax.s16 q6, q6, q0\n" "esp.vmax.s16 q6, q6, q2\n"
                "esp.vst.128.ip q0, %[s], 16\n" "esp.vst.128.ip q2, %[s], 16\n"
                : [a] "+r"(pa_), [s] "+r"(ps_), [m] "+r"(pm_), [l] "+r"(pl_), [h] "+r"(ph_), [sar] "=&r"(sar_) : [sh] "r"(sh), [sm] "r"(sarm) : "memory");
        }
        __asm__ volatile("esp.vst.128.ip q6, %[o], 16\n" "fence rw, rw\n" : [o] "+r"(po_) :: "memory"); // the max lanes land at cst[8..15]
    }
    int32_t mx = -32768; for (int i = 8; i < 16; i++) mx = cst[i] > mx ? cst[i] : mx;
    { // pass 2
        for (int i = 0; i < 8; i++) { cst[i] = (int16_t)mx; cst[8 + i] = 255; cst[16 + i] = 128; cst[24 + i] = 1; }
        static const int16_t k2[8] __attribute__((aligned(16))) = { ELU_CP[4], ELU_CP[3], ELU_CP[2], ELU_CP[1], ELU_CP[0], 129, 127, 0 };
        register const int16_t *ps_ __asm__("a0") = s; register int8_t *pp_ __asm__("a1") = P; register const int16_t *pm_ __asm__("a2") = mv;
        register const int16_t *pc_ __asm__("a3") = cst, *pk_ __asm__("a4") = k2; register int sar_ __asm__("a5") = 15; register int64_t *pq_ __asm__("s0") = qa;
        __asm__ volatile("esp.zero.qacc\n" "esp.movx.w.sar %[sar]\n" :: [sar] "r"(sar_) : "memory");
        for (int b = 0; b < nb; b++) {
            __asm__ volatile(
                "esp.vld.128.ip q0, %[s], 16\n" "esp.vld.128.ip q1, %[s], 16\n"
                "esp.vld.128.ip q7, %[c], 16\n" "esp.vsub.s16 q0, q7, q0\n" "esp.vsub.s16 q1, q7, q1\n"           // d = mx - s
                "esp.vld.128.ip q7, %[c], 16\n" "esp.vmin.s16 q0, q0, q7\n" "esp.vmin.s16 q1, q1, q7\n"           // min 255
                "li %[sar], 0\n" "esp.movx.w.sar %[sar]\n"
                "esp.vld.128.ip q7, %[c], 16\n" "esp.vmul.s16 q0, q0, q7\n" "esp.vmul.s16 q1, q1, q7\n"           // v = d * 128
                "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n"
                "esp.vldbc.16.ip q7, %[k], 2\n" "esp.vmul.s16 q2, q7, q0\n" "esp.vmul.s16 q3, q7, q1\n"
                "esp.vldbc.16.ip q7, %[k], 2\n" "esp.vadd.s16 q2, q2, q7\n" "esp.vadd.s16 q3, q3, q7\n" "esp.vmul.s16 q2, q2, q0\n" "esp.vmul.s16 q3, q3, q1\n"
                "esp.vldbc.16.ip q7, %[k], 2\n" "esp.vadd.s16 q2, q2, q7\n" "esp.vadd.s16 q3, q3, q7\n" "esp.vmul.s16 q2, q2, q0\n" "esp.vmul.s16 q3, q3, q1\n"
                "esp.vldbc.16.ip q7, %[k], 2\n" "esp.vadd.s16 q2, q2, q7\n" "esp.vadd.s16 q3, q3, q7\n" "esp.vmul.s16 q2, q2, q0\n" "esp.vmul.s16 q3, q3, q1\n"
                "esp.vldbc.16.ip q7, %[k], 2\n" "esp.vadd.s16 q2, q2, q7\n" "esp.vadd.s16 q3, q3, q7\n"
                "esp.vmul.s16 q2, q2, q2\n" "esp.vmul.s16 q3, q3, q3\n" "esp.vmul.s16 q2, q2, q2\n" "esp.vmul.s16 q3, q3, q3\n"
                "esp.vmul.s16 q2, q2, q2\n" "esp.vmul.s16 q3, q3, q3\n" "esp.vmul.s16 q2, q2, q2\n" "esp.vmul.s16 q3, q3, q3\n" // E
                "esp.vld.128.ip q7, %[c], -48\n" "esp.vmulas.s16.qacc q2, q7\n" "esp.vmulas.s16.qacc q3, q7\n" // sum += E (the ones at cst[24]; back to cst)
                "esp.vldbc.16.ip q7, %[m], 2\n" "esp.vmul.s16 q2, q2, q7\n" "esp.vmul.s16 q3, q3, q7\n"           // e' = E * mv
                "esp.vldbc.16.ip q7, %[k], 2\n" "esp.vadd.s16 q2, q2, q7\n" "esp.vadd.s16 q3, q3, q7\n"           // + 129
                "esp.vldbc.16.ip q7, %[k], -12\n" "esp.vmul.s16 q2, q2, q7\n" "esp.vmul.s16 q3, q3, q7\n"         // * 127 >> 15
                "esp.vunzip.8 q2, q3\n" "esp.vst.128.ip q2, %[p], 16\n"
                : [s] "+r"(ps_), [p] "+r"(pp_), [m] "+r"(pm_), [c] "+r"(pc_), [k] "+r"(pk_), [sar] "+r"(sar_) :: "memory");
        }
        __asm__ volatile("esp.st.qacc.l.l.128.ip %[q], 16\n" "esp.st.qacc.l.h.128.ip %[q], 16\n" "esp.st.qacc.h.l.128.ip %[q], 16\n" "esp.st.qacc.h.h.128.ip %[q], 16\n" "fence rw, rw\n" : [q] "+r"(pq_) :: "memory");
    }
    int64_t t = 0; for (int i = 0; i < 8; i++) t += qa[i];
    *sum = (int32_t)t;
}

// pass 2 with per-row factors and the residual added in place (see epi_out_ra_c); returns max |y|
static int32_t epi_out_ra_pie(const int32_t *acc, int rows, int ldc, int c0, int c1, int sh1, int sarm, const int16_t *E, const int16_t *M, const int16_t *R, int16_t *y, int ys, int32_t Ms, int sar_s) {
    int32_t mx = 0;
    int16_t cst[32] __attribute__((aligned(16)));
    for (int j = c0; j < c1; j += 8) {
        memcpy(cst, E + j, 16); memcpy(cst + 8, M + j, 16);
        for (int i = 0; i < 8; i++) cst[16 + i] = (int16_t)Ms;
        register const int32_t *pa_ __asm__("a0") = acc + j; register int16_t *py_ __asm__("a1") = y + j;
        register int sa_ __asm__("a2") = ldc * 4 - 16; register int sy_ __asm__("a3") = ys * 2;
        register int sar_ __asm__("a4"); register int16_t *pc_ __asm__("a5") = cst; register const int16_t *pr_ __asm__("s0") = R;
        int cnt = rows;
        __asm__ volatile(
            "esp.vld.128.ip q4, %[c], 16\n" "esp.vld.128.ip q5, %[c], 16\n" "esp.vld.128.ip q3, %[c], -32\n" "esp.zero.q q7\n"
            "1:\n"
            "esp.vld.128.ip q0, %[a], 16\n" "esp.vld.128.xp q1, %[a], %[sa]\n"
            "esp.vld.128.ip q2, %[y], 16\n"
            "mv %[sar], %[sh1]\n" "esp.movx.w.sar %[sar]\n"
            "esp.vsr.s32 q0, q0\n" "esp.vsr.s32 q1, q1\n" "esp.vunzip.16 q0, q1\n"
            "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q0, q0, q4\n"
            "mv %[sar], %[sm]\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q0, q0, q5\n"
            "esp.vldbc.16.ip q6, %[r], 2\n" "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q0, q0, q6\n"
            "mv %[sar], %[ss]\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q2, q2, q3\n"
            "esp.vadd.s16 q0, q0, q2\n"
            "addi %[y], %[y], -16\n" "esp.vst.128.xp q0, %[y], %[sy]\n"
            "esp.vabs.16 q1, q0\n" "esp.vmax.s16 q7, q7, q1\n"
            "addi %[n], %[n], -1\n" "bnez %[n], 1b\n"
            "esp.vst.128.ip q7, %[c], 16\n" "fence rw, rw\n"
            : [a] "+r"(pa_), [y] "+r"(py_), [c] "+r"(pc_), [r] "+r"(pr_), [n] "+r"(cnt), [sar] "=&r"(sar_)
            : [sa] "r"(sa_), [sy] "r"(sy_), [sh1] "r"(sh1), [sm] "r"(sarm), [ss] "r"(sar_s) : "memory");
        for (int i = 0; i < 8; i++) mx = cst[i] > mx ? cst[i] : mx; // q7 landed at cst[0..7]
    }
    return mx;
}
// the sum and sum of squares of d (a multiple of 8) values, in the QACC's 64-bit lanes
static void ln16_stats_pie(const int16_t *x, int d, int64_t *s, int64_t *ss) {
    static const int16_t ones[8] __attribute__((aligned(16))) = { 1, 1, 1, 1, 1, 1, 1, 1 };
    int64_t qa[8] __attribute__((aligned(16)));
    register const int16_t *px_ __asm__("a0") = x, *po_ __asm__("a1") = ones; register int64_t *pq_ __asm__("a2") = qa;
    int cnt = d >> 3;
    __asm__ volatile(
        "esp.vld.128.ip q7, %[o], 16\n" "esp.zero.qacc\n"
        "1:\n" "esp.vld.128.ip q0, %[x], 16\n" "esp.vmulas.s16.qacc q0, q7\n" "addi %[n], %[n], -1\n" "bnez %[n], 1b\n"
        "esp.st.qacc.l.l.128.ip %[q], 16\n" "esp.st.qacc.l.h.128.ip %[q], 16\n" "esp.st.qacc.h.l.128.ip %[q], 16\n" "esp.st.qacc.h.h.128.ip %[q], -48\n" "fence rw, rw\n"
        : [x] "+r"(px_), [o] "+r"(po_), [q] "+r"(pq_), [n] "+r"(cnt) :: "memory");
    int64_t a = 0; for (int i = 0; i < 8; i++) a += qa[i];
    px_ = x; cnt = d >> 3;
    __asm__ volatile(
        "esp.zero.qacc\n"
        "1:\n" "esp.vld.128.ip q0, %[x], 16\n" "esp.vmulas.s16.qacc q0, q0\n" "addi %[n], %[n], -1\n" "bnez %[n], 1b\n"
        "esp.st.qacc.l.l.128.ip %[q], 16\n" "esp.st.qacc.l.h.128.ip %[q], 16\n" "esp.st.qacc.h.l.128.ip %[q], 16\n" "esp.st.qacc.h.h.128.ip %[q], -48\n" "fence rw, rw\n"
        : [x] "+r"(px_), [q] "+r"(pq_), [n] "+r"(cnt) :: "memory");
    int64_t b = 0; for (int i = 0; i < 8; i++) b += qa[i];
    *s = a; *ss = b;
}
// z = ((x >> 1) - mh) * R >> sar, y = z * W >> 15 + B over d (a multiple of 8) values; returns max |y|
static int32_t ln16_norm_pie(const int16_t *x, int d, int32_t mh, int32_t R, int sar, const int16_t *W, const int16_t *B, int16_t *y) {
    int16_t cst[24] __attribute__((aligned(16)));
    for (int i = 0; i < 8; i++) { cst[i] = 16384; cst[8 + i] = (int16_t)mh; cst[16 + i] = (int16_t)R; }
    register const int16_t *px_ __asm__("a0") = x, *pw_ __asm__("a1") = W, *pb_ __asm__("a2") = B; register int16_t *py_ __asm__("a3") = y;
    register int sar_ __asm__("a4"); register int16_t *pc_ __asm__("a5") = cst;
    int cnt = d >> 3;
    __asm__ volatile(
        "esp.vld.128.ip q4, %[c], 16\n" "esp.vld.128.ip q5, %[c], 16\n" "esp.vld.128.ip q6, %[c], -32\n" "esp.zero.q q7\n"
        "1:\n"
        "esp.vld.128.ip q0, %[x], 16\n"
        "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q0, q0, q4\n" "esp.vsub.s16 q0, q0, q5\n"
        "mv %[sar], %[sr]\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q0, q0, q6\n"
        "esp.vld.128.ip q1, %[w], 16\n" "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q0, q0, q1\n"
        "esp.vld.128.ip q1, %[b], 16\n" "esp.vadd.s16 q0, q0, q1\n"
        "esp.vst.128.ip q0, %[y], 16\n" "esp.vabs.16 q1, q0\n" "esp.vmax.s16 q7, q7, q1\n"
        "addi %[n], %[n], -1\n" "bnez %[n], 1b\n"
        "esp.vst.128.ip q7, %[c], 16\n" "fence rw, rw\n"
        : [x] "+r"(px_), [w] "+r"(pw_), [b] "+r"(pb_), [y] "+r"(py_), [c] "+r"(pc_), [n] "+r"(cnt), [sar] "=&r"(sar_) : [sr] "r"(sar) : "memory");
    int32_t mx = 0; for (int i = 0; i < 8; i++) mx = cst[i] > mx ? cst[i] : mx;
    return mx;
}
// GELU over n (a multiple of 8) values (see gelu16_rows_c), 8 per iteration
static void gelu16_rows_pie(const int16_t *x, int n, int32_t Fs, int sar_s, int16_t *y) {
    int16_t cst[16] __attribute__((aligned(16)));
    cst[0] = (int16_t)Fs; cst[1] = 23446; cst[2] = 8192; cst[3] = 26146; cst[4] = ELU_CP[4]; cst[5] = ELU_CP[3]; cst[6] = ELU_CP[2]; cst[7] = ELU_CP[1]; cst[8] = ELU_CP[0];
    cst[9] = GELU_CI[3]; cst[10] = GELU_CI[2]; cst[11] = GELU_CI[1]; cst[12] = GELU_CI[0]; cst[13] = 32767;
    register const int16_t *px_ __asm__("a0") = x; register int16_t *py_ __asm__("a1") = y; register const int16_t *pc_ __asm__("a2") = cst; register int sar_ __asm__("a3");
    int cnt = n >> 3;
    __asm__ volatile(
        "esp.zero.q q6\n"
        "1:\n"
        "esp.vld.128.ip q0, %[x], 16\n"                                                            // x
        "esp.vldbc.16.ip q7, %[c], 2\n" "mv %[sar], %[ss]\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q1, q0, q7\n" // xs
        "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n"
        "esp.vmul.s16 q2, q1, q1\n"                                                                // x2
        "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vmul.s16 q2, q2, q7\n" "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q2, q2, q7\n" // 0.25 + 0.7155 x2
        "esp.vmul.s16 q2, q2, q1\n" "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vmul.s16 q1, q2, q7\n"    // v = u / 64
        "esp.vabs.16 q2, q1\n"                                                                     // a = |v|
        "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vmul.s16 q3, q7, q2\n"
        "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q3, q3, q7\n" "esp.vmul.s16 q3, q3, q2\n"
        "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q3, q3, q7\n" "esp.vmul.s16 q3, q3, q2\n"
        "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q3, q3, q7\n" "esp.vmul.s16 q3, q3, q2\n"
        "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q3, q3, q7\n"                                // P
        "esp.vmul.s16 q3, q3, q3\n" "esp.vmul.s16 q3, q3, q3\n" "esp.vmul.s16 q3, q3, q3\n" "esp.vmul.s16 q3, q3, q3\n" "esp.vmul.s16 q3, q3, q3\n" "esp.vmul.s16 q3, q3, q3\n" // E = P^64
        "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vmul.s16 q2, q7, q3\n"
        "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q2, q2, q7\n" "esp.vmul.s16 q2, q2, q3\n"
        "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q2, q2, q7\n" "esp.vmul.s16 q2, q2, q3\n"
        "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q2, q2, q7\n"                                // S = 1 / (1 + E)
        "esp.vldbc.16.ip q7, %[c], -26\n" "esp.vsub.s16 q3, q7, q2\n"                             // 1 - S
        "esp.vcmp.lt.s16 q4, q1, q6\n" "esp.xorq q3, q3, q2\n" "esp.andq q3, q3, q4\n" "esp.xorq q2, q2, q3\n" // v < 0 ? 1 - S : S
        "esp.vmul.s16 q0, q0, q2\n" "esp.vst.128.ip q0, %[y], 16\n"
        "addi %[n], %[n], -1\n" "bnez %[n], 1b\n" "fence rw, rw\n"
        : [x] "+r"(px_), [y] "+r"(py_), [c] "+r"(pc_), [n] "+r"(cnt), [sar] "=&r"(sar_) : [ss] "r"(sar_s) : "memory");
}
