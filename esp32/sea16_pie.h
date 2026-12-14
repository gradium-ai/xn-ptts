// The int16 SEANet glue on the ESP32-P4's PIE vector unit: the same arithmetic as the C in sea16.inc.
// PIE instructions can only name x8-x15 (s0, s1, a0-a5), so every pointer or SAR value they read is
// pinned to one of those.
#pragma once

// pass 1 over columns [c0, c1) (multiples of 8): hi <- (hi << 8) + lo, cmax[j] = max |hi| over the rows
static void epi_comb_pie(int32_t *hi, const int32_t *lo, int rows, int ldc, int c0, int c1, int32_t *cmax) {
    for (int j = c0; j < c1; j += 8) {
        register int32_t *ph_ __asm__("a0") = hi + j; register const int32_t *pl_ __asm__("a1") = lo ? lo + j : NULL;
        register int32_t *pw_ __asm__("a2") = hi + j; register int st_ __asm__("a3") = ldc * 4 - 16;
        register int32_t *pm_ __asm__("a4") = cmax + j; register int sar_ __asm__("a5") = 8;
        int cnt = rows;
        if (lo) __asm__ volatile(
            "esp.movx.w.sar %[sar]\n" "esp.zero.q q4\n" "esp.zero.q q5\n"
            "1:\n"
            "esp.vld.128.ip q0, %[h], 16\n" "esp.vld.128.xp q1, %[h], %[st]\n"
            "esp.vld.128.ip q2, %[l], 16\n" "esp.vld.128.xp q3, %[l], %[st]\n"
            "esp.vsl.32 q0, q0\n" "esp.vsl.32 q1, q1\n"
            "esp.vadd.s32 q0, q0, q2\n" "esp.vadd.s32 q1, q1, q3\n"
            "esp.vst.128.ip q0, %[w], 16\n" "esp.vst.128.xp q1, %[w], %[st]\n"
            "esp.vabs.32 q0, q0\n" "esp.vabs.32 q1, q1\n"
            "esp.vmax.s32 q4, q4, q0\n" "esp.vmax.s32 q5, q5, q1\n"
            "addi %[c], %[c], -1\n" "bnez %[c], 1b\n"
            "esp.vst.128.ip q4, %[m], 16\n" "esp.vst.128.ip q5, %[m], 16\n" "fence rw, rw\n"
            : [h] "+r"(ph_), [l] "+r"(pl_), [w] "+r"(pw_), [m] "+r"(pm_), [c] "+r"(cnt) : [st] "r"(st_), [sar] "r"(sar_) : "memory");
        else __asm__ volatile(
            "esp.zero.q q4\n" "esp.zero.q q5\n"
            "1:\n"
            "esp.vld.128.ip q0, %[h], 16\n" "esp.vld.128.xp q1, %[h], %[st]\n"
            "esp.vabs.32 q0, q0\n" "esp.vabs.32 q1, q1\n"
            "esp.vmax.s32 q4, q4, q0\n" "esp.vmax.s32 q5, q5, q1\n"
            "addi %[c], %[c], -1\n" "bnez %[c], 1b\n"
            "esp.vst.128.ip q4, %[m], 16\n" "esp.vst.128.ip q5, %[m], 16\n" "fence rw, rw\n"
            : [h] "+r"(ph_), [m] "+r"(pm_), [c] "+r"(cnt) : [st] "r"(st_) : "memory");
    }
}
// pass 2: y = ((acc >> sh1) * E >> 15) * M >> sarm + B [+ x * Ms >> sar_s] over columns [c0, c1), returning max |y|
static int32_t epi_out_pie(const int32_t *acc, int rows, int ldc, int c0, int c1, int sh1, int sarm, const int16_t *E, const int16_t *M, const int16_t *B,
                           int16_t *y, int ys, const int16_t *x, int xs, int32_t Ms, int sar_s) {
    int32_t mx = 0;
    int16_t cst[40] __attribute__((aligned(16)));
    for (int j = c0; j < c1; j += 8) {
        memcpy(cst, E + j, 16); memcpy(cst + 8, M + j, 16); memcpy(cst + 16, B + j, 16);
        for (int i = 0; i < 8; i++) cst[24 + i] = (int16_t)Ms;
        register const int32_t *pa_ __asm__("a0") = acc + j; register int16_t *py_ __asm__("a1") = y + j;
        register int sa_ __asm__("a2") = ldc * 4 - 16; register int sy_ __asm__("a3") = ys * 2;
        register int sar_ __asm__("a4"); register int16_t *pc_ __asm__("a5") = cst;
        if (x && x != y) return epi_out_c(acc, rows, ldc, c0, c1, sh1, sarm, E, M, B, y, ys, x, xs, Ms, sar_s); // the vector loop adds in place
        if (!x) {
            int cnt = rows >> 1, odd = rows & 1;
            __asm__ volatile(
                "esp.vld.128.ip q4, %[c], 16\n" "esp.vld.128.ip q5, %[c], 16\n" "esp.vld.128.ip q6, %[c], 16\n" "esp.vld.128.ip q3, %[c], 16\n" "esp.zero.q q7\n"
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
                "esp.vadd.s16 q0, q0, q6\n" "esp.vadd.s16 q2, q2, q6\n"
                "esp.vst.128.xp q0, %[y], %[sy]\n" "esp.vst.128.xp q2, %[y], %[sy]\n"
                "esp.vabs.16 q1, q0\n" "esp.vabs.16 q3, q2\n"
                "esp.vmax.s16 q7, q7, q1\n" "esp.vmax.s16 q7, q7, q3\n"
                "addi %[n], %[n], -1\n" "bnez %[n], 1b\n"
                "2:\n" "beqz %[odd], 3f\n"
                "esp.vld.128.ip q0, %[a], 16\n" "esp.vld.128.xp q1, %[a], %[sa]\n"
                "mv %[sar], %[sh1]\n" "esp.movx.w.sar %[sar]\n"
                "esp.vsr.s32 q0, q0\n" "esp.vsr.s32 q1, q1\n" "esp.vunzip.16 q0, q1\n"
                "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q0, q0, q4\n"
                "mv %[sar], %[sm]\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q0, q0, q5\n"
                "esp.vadd.s16 q0, q0, q6\n" "esp.vst.128.xp q0, %[y], %[sy]\n"
                "esp.vabs.16 q1, q0\n" "esp.vmax.s16 q7, q7, q1\n"
                "3:\n" "esp.vst.128.ip q7, %[c], 16\n" "fence rw, rw\n"
                : [a] "+r"(pa_), [y] "+r"(py_), [c] "+r"(pc_), [n] "+r"(cnt), [sar] "=&r"(sar_)
                : [sa] "r"(sa_), [sy] "r"(sy_), [sh1] "r"(sh1), [sm] "r"(sarm), [odd] "r"(odd) : "memory");
        } else {
            int cnt = rows;
            __asm__ volatile(
                "esp.vld.128.ip q4, %[c], 16\n" "esp.vld.128.ip q5, %[c], 16\n" "esp.vld.128.ip q6, %[c], 16\n" "esp.vld.128.ip q3, %[c], 16\n" "esp.zero.q q7\n"
                "1:\n"
                "esp.vld.128.ip q0, %[a], 16\n" "esp.vld.128.xp q1, %[a], %[sa]\n"
                "esp.vld.128.ip q2, %[y], 16\n"
                "mv %[sar], %[sh1]\n" "esp.movx.w.sar %[sar]\n"
                "esp.vsr.s32 q0, q0\n" "esp.vsr.s32 q1, q1\n" "esp.vunzip.16 q0, q1\n"
                "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q0, q0, q4\n"
                "mv %[sar], %[sm]\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q0, q0, q5\n"
                "mv %[sar], %[ss]\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q2, q2, q3\n"
                "esp.vadd.s16 q0, q0, q2\n" "esp.vadd.s16 q0, q0, q6\n"
                "addi %[y], %[y], -16\n" "esp.vst.128.xp q0, %[y], %[sy]\n"
                "esp.vabs.16 q1, q0\n" "esp.vmax.s16 q7, q7, q1\n"
                "addi %[n], %[n], -1\n" "bnez %[n], 1b\n"
                "esp.vst.128.ip q7, %[c], 16\n" "fence rw, rw\n"
                : [a] "+r"(pa_), [y] "+r"(py_), [c] "+r"(pc_), [n] "+r"(cnt), [sar] "=&r"(sar_)
                : [sa] "r"(sa_), [sy] "r"(sy_), [sh1] "r"(sh1), [sm] "r"(sarm), [ss] "r"(sar_s) : "memory");
        }
        for (int i = 0; i < 8; i++) mx = cst[32 + i] > mx ? cst[32 + i] : mx; // q7 landed after the four constants
    }
    return mx;
}
// n (a multiple of 16) values: y = src * Mr >> sar_r, the ELU when on, hi = (y + 128) >> 8, lo = y - 256 hi
static void prep16_rows_pie(const int16_t *src, int n, int32_t Mr, int sar_r, const elu16_t *e, int8_t *hi, int8_t *lo) {
    int16_t cst[20] __attribute__((aligned(16)));
    register const int16_t *ps_ __asm__("a0") = src; register int8_t *ph_ __asm__("a1") = hi, *pl_ __asm__("a2") = lo;
    register const int16_t *pc_ __asm__("a3") = cst; register int sar_ __asm__("a4");
    int cnt = n >> 4;
    if (e->on && e->two) { // both forms, 8 values per iteration: t * (1 - h(u)) where u <= 1, the e^-u form past it
        cst[0] = (int16_t)Mr; cst[1] = (int16_t)-e->Mu; cst[2] = ELU_CH[3]; cst[3] = ELU_CH[2]; cst[4] = ELU_CH[1]; cst[5] = ELU_CH[0]; cst[6] = 32767; cst[7] = 32000;
        cst[8] = (int16_t)-e->Mv; cst[9] = ELU_CP[4]; cst[10] = ELU_CP[3]; cst[11] = ELU_CP[2]; cst[12] = ELU_CP[1]; cst[13] = ELU_CP[0]; cst[14] = 32767; cst[15] = (int16_t)-e->INV;
        cst[16] = 128; cst[17] = (int16_t)0x8080;
        cnt = n >> 3;
        __asm__ volatile(
            "esp.zero.q q6\n"
            "1:\n"
            "esp.vld.128.ip q0, %[s], 16\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "mv %[sar], %[sr]\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q0, q0, q7\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "mv %[sar], %[su]\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q1, q0, q7\n"
            "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vmul.s16 q2, q7, q1\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q2, q2, q7\n" "esp.vmul.s16 q2, q2, q1\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q2, q2, q7\n" "esp.vmul.s16 q2, q2, q1\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q2, q2, q7\n" "esp.vmul.s16 q2, q2, q1\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vsub.s16 q2, q7, q2\n"
            "esp.vprelu.s16 q2, q0, q2, %[sar]\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vcmp.gt.s16 q1, q1, q7\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "mv %[sar], %[sv]\n" "esp.movx.w.sar %[sar]\n" "esp.vmul.s16 q3, q0, q7\n" "esp.vmax.s16 q3, q3, q6\n"
            "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vmul.s16 q4, q7, q3\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q4, q4, q7\n" "esp.vmul.s16 q4, q4, q3\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q4, q4, q7\n" "esp.vmul.s16 q4, q4, q3\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q4, q4, q7\n" "esp.vmul.s16 q4, q4, q3\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q4, q4, q7\n"
            "esp.vmul.s16 q4, q4, q4\n" "esp.vmul.s16 q4, q4, q4\n" "esp.vmul.s16 q4, q4, q4\n" "esp.vmul.s16 q4, q4, q4\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vsub.s16 q4, q7, q4\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vmul.s16 q4, q4, q7\n"
            "esp.vmax.s16 q4, q0, q4\n"
            "esp.xorq q4, q4, q2\n" "esp.andq q4, q4, q1\n" "esp.xorq q2, q2, q4\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q2, q2, q7\n"
            "esp.vunzip.8 q2, q3\n"
            "esp.vldbc.16.ip q7, %[c], -34\n" "esp.xorq q2, q2, q7\n"
            "esp.vst.l.64.ip q3, %[h], 8\n" "esp.vst.l.64.ip q2, %[l], 8\n"
            "addi %[n], %[n], -1\n" "bnez %[n], 1b\n" "fence rw, rw\n"
            : [s] "+r"(ps_), [h] "+r"(ph_), [l] "+r"(pl_), [c] "+r"(pc_), [n] "+r"(cnt), [sar] "=&r"(sar_)
            : [sr] "r"(sar_r), [su] "r"(e->sar_u), [sv] "r"(e->sar_v) : "memory");
    } else if (e->on) {
        cst[0] = (int16_t)Mr; cst[1] = (int16_t)-e->Mv; cst[2] = ELU_CP[4]; cst[3] = ELU_CP[3]; cst[4] = ELU_CP[2]; cst[5] = ELU_CP[1]; cst[6] = ELU_CP[0];
        cst[7] = 32767; cst[8] = (int16_t)-e->INV; cst[9] = 128; cst[10] = (int16_t)0x8080;
        __asm__ volatile(
            "1:\n"
            "esp.vld.128.ip q0, %[s], 16\n" "esp.vld.128.ip q1, %[s], 16\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "mv %[sar], %[sr]\n" "esp.movx.w.sar %[sar]\n"
            "esp.vmul.s16 q0, q0, q7\n" "esp.vmul.s16 q1, q1, q7\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "mv %[sar], %[sv]\n" "esp.movx.w.sar %[sar]\n"
            "esp.vmul.s16 q2, q0, q7\n" "esp.vmul.s16 q3, q1, q7\n"
            "esp.zero.q q6\n" "esp.vmax.s16 q2, q2, q6\n" "esp.vmax.s16 q3, q3, q6\n"
            "li %[sar], 15\n" "esp.movx.w.sar %[sar]\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vmul.s16 q4, q7, q2\n" "esp.vmul.s16 q5, q7, q3\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q4, q4, q7\n" "esp.vadd.s16 q5, q5, q7\n" "esp.vmul.s16 q4, q4, q2\n" "esp.vmul.s16 q5, q5, q3\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q4, q4, q7\n" "esp.vadd.s16 q5, q5, q7\n" "esp.vmul.s16 q4, q4, q2\n" "esp.vmul.s16 q5, q5, q3\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q4, q4, q7\n" "esp.vadd.s16 q5, q5, q7\n" "esp.vmul.s16 q4, q4, q2\n" "esp.vmul.s16 q5, q5, q3\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q4, q4, q7\n" "esp.vadd.s16 q5, q5, q7\n"
            "esp.vmul.s16 q4, q4, q4\n" "esp.vmul.s16 q5, q5, q5\n" "esp.vmul.s16 q4, q4, q4\n" "esp.vmul.s16 q5, q5, q5\n"
            "esp.vmul.s16 q4, q4, q4\n" "esp.vmul.s16 q5, q5, q5\n" "esp.vmul.s16 q4, q4, q4\n" "esp.vmul.s16 q5, q5, q5\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vsub.s16 q4, q7, q4\n" "esp.vsub.s16 q5, q7, q5\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vmul.s16 q4, q4, q7\n" "esp.vmul.s16 q5, q5, q7\n"
            "esp.vmax.s16 q0, q0, q4\n" "esp.vmax.s16 q1, q1, q5\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q0, q0, q7\n" "esp.vadd.s16 q1, q1, q7\n"
            "esp.vunzip.8 q0, q1\n"
            "esp.vldbc.16.ip q7, %[c], -20\n" "esp.xorq q0, q0, q7\n"
            "esp.vst.128.ip q1, %[h], 16\n" "esp.vst.128.ip q0, %[l], 16\n"
            "addi %[n], %[n], -1\n" "bnez %[n], 1b\n" "fence rw, rw\n"
            : [s] "+r"(ps_), [h] "+r"(ph_), [l] "+r"(pl_), [c] "+r"(pc_), [n] "+r"(cnt), [sar] "=&r"(sar_)
            : [sr] "r"(sar_r), [sv] "r"(e->sar_v) : "memory");
    } else {
        cst[0] = (int16_t)Mr; cst[1] = 128; cst[2] = (int16_t)0x8080;
        __asm__ volatile(
            "mv %[sar], %[sr]\n" "esp.movx.w.sar %[sar]\n"
            "1:\n"
            "esp.vld.128.ip q0, %[s], 16\n" "esp.vld.128.ip q1, %[s], 16\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vmul.s16 q0, q0, q7\n" "esp.vmul.s16 q1, q1, q7\n"
            "esp.vldbc.16.ip q7, %[c], 2\n" "esp.vadd.s16 q0, q0, q7\n" "esp.vadd.s16 q1, q1, q7\n"
            "esp.vunzip.8 q0, q1\n"
            "esp.vldbc.16.ip q7, %[c], -4\n" "esp.xorq q0, q0, q7\n"
            "esp.vst.128.ip q1, %[h], 16\n" "esp.vst.128.ip q0, %[l], 16\n"
            "addi %[n], %[n], -1\n" "bnez %[n], 1b\n" "fence rw, rw\n"
            : [s] "+r"(ps_), [h] "+r"(ph_), [l] "+r"(pl_), [c] "+r"(pc_), [n] "+r"(cnt), [sar] "=&r"(sar_)
            : [sr] "r"(sar_r) : "memory");
    }
}
