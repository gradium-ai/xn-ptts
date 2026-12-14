// The int8 gemm kernels on the ESP32-P4's PIE vector unit: 16 int32 outputs of x[0..kp) . W[kp][16].
#pragma once
#include <stdint.h>
// kp % 32 == 0: four W registers loaded two ahead, x double-buffered (reads 32 bytes past w, 16 past x)
static inline void blk16_c(const int8_t *x, const int8_t *w, int kp, int32_t *y) {
    register const int8_t *px __asm__("a0") = x; register const int8_t *pw __asm__("a1") = w;
    register int cnt __asm__("a2") = kp >> 5; register int32_t *py __asm__("a4") = y;
    __asm__ volatile("esp.zero.qacc\n" "esp.vld.128.ip q0, %[w], 16\n" "esp.vld.128.ip q1, %[w], 16\n" "esp.vld.128.ip q6, %[x], 16\n" "1:\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q6, 0\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q6, 1\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q6, 2\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q6, 3\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q6, 4\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q6, 5\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q6, 6\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q6, 7\n"
        "esp.vld.128.ip q7, %[x], 16\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q6, 8\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q6, 9\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q6, 10\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q6, 11\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q6, 12\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q6, 13\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q6, 14\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q6, 15\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q7, 0\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q7, 1\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q7, 2\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q7, 3\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q7, 4\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q7, 5\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q7, 6\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q7, 7\n"
        "esp.vld.128.ip q6, %[x], 16\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q7, 8\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q7, 9\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q7, 10\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q7, 11\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q7, 12\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q7, 13\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q7, 14\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q7, 15\n"
        "addi %[c], %[c], -1\n" "bnez %[c], 1b\n" "esp.st.qacc.l.l.128.ip %[y], 16\n" "esp.st.qacc.l.h.128.ip %[y], 16\n" "esp.st.qacc.h.l.128.ip %[y], 16\n" "esp.st.qacc.h.h.128.ip %[y], 16\n"
        : [x] "+r"(px), [w] "+r"(pw), [c] "+r"(cnt), [y] "+r"(py) :: "memory");
}
// kp % 16 == 0
static inline void blk16_b(const int8_t *x, const int8_t *w, int kp, int32_t *y) {
    register const int8_t *px __asm__("a0") = x; register const int8_t *pw __asm__("a1") = w;
    register int cnt __asm__("a2") = kp >> 4; register int32_t *py __asm__("a4") = y;
    __asm__ volatile("esp.zero.qacc\n" "esp.vld.128.ip q0, %[w], 16\n" "esp.vld.128.ip q1, %[w], 16\n" "1:\n" "esp.vld.128.ip q6, %[x], 16\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q6, 0\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q6, 1\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q6, 2\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q6, 3\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q6, 4\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q6, 5\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q6, 6\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q6, 7\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q6, 8\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q6, 9\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q6, 10\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q6, 11\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q6, 12\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q6, 13\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q6, 14\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q6, 15\n"
        "addi %[c], %[c], -1\n" "bnez %[c], 1b\n" "esp.st.qacc.l.l.128.ip %[y], 16\n" "esp.st.qacc.l.h.128.ip %[y], 16\n" "esp.st.qacc.h.l.128.ip %[y], 16\n" "esp.st.qacc.h.h.128.ip %[y], 16\n"
        : [x] "+r"(px), [w] "+r"(pw), [c] "+r"(cnt), [y] "+r"(py) :: "memory");
}
// as blk16_c, accumulating onto y (kp % 32 == 0)
static inline void blk16_c_acc(const int8_t *x, const int8_t *w, int kp, int32_t *y) {
    register const int8_t *px __asm__("a0") = x; register const int8_t *pw __asm__("a1") = w;
    register int cnt __asm__("a2") = kp >> 5; register int32_t *py __asm__("a4") = y;
    __asm__ volatile("esp.ld.qacc.l.l.128.ip %[y], 16\n" "esp.ld.qacc.l.h.128.ip %[y], 16\n" "esp.ld.qacc.h.l.128.ip %[y], 16\n" "esp.ld.qacc.h.h.128.ip %[y], -48\n" "esp.vld.128.ip q0, %[w], 16\n" "esp.vld.128.ip q1, %[w], 16\n" "esp.vld.128.ip q6, %[x], 16\n" "1:\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q6, 0\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q6, 1\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q6, 2\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q6, 3\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q6, 4\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q6, 5\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q6, 6\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q6, 7\n"
        "esp.vld.128.ip q7, %[x], 16\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q6, 8\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q6, 9\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q6, 10\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q6, 11\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q6, 12\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q6, 13\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q6, 14\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q6, 15\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q7, 0\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q7, 1\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q7, 2\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q7, 3\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q7, 4\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q7, 5\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q7, 6\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q7, 7\n"
        "esp.vld.128.ip q6, %[x], 16\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q7, 8\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q7, 9\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q7, 10\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q7, 11\n"
        "esp.vsmulas.s8.qacc.ld.incp q2, %[w], q0, q7, 12\n"
        "esp.vsmulas.s8.qacc.ld.incp q3, %[w], q1, q7, 13\n"
        "esp.vsmulas.s8.qacc.ld.incp q0, %[w], q2, q7, 14\n"
        "esp.vsmulas.s8.qacc.ld.incp q1, %[w], q3, q7, 15\n"
        "addi %[c], %[c], -1\n" "bnez %[c], 1b\n" "esp.st.qacc.l.l.128.ip %[y], 16\n" "esp.st.qacc.l.h.128.ip %[y], 16\n" "esp.st.qacc.h.l.128.ip %[y], 16\n" "esp.st.qacc.h.h.128.ip %[y], 16\n"
        : [x] "+r"(px), [w] "+r"(pw), [c] "+r"(cnt), [y] "+r"(py) :: "memory");
}
static inline void pie_fence(void) { __asm__ volatile("fence rw, rw" ::: "memory"); }
static inline void blk16_i32(const int8_t *x, const int8_t *w, int kp, int32_t *y) {
    if (kp % 32 == 0) blk16_c(x, w, kp, y); else blk16_b(x, w, kp, y);
}
static inline void blk16_acc(const int8_t *x, const int8_t *w, int kp, int32_t *y) { blk16_c_acc(x, w, kp, y); } // kp % 32 == 0 (qgemm_rng2 keeps it so)
