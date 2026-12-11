// The fp16 storage type: host buffers for float tensors are always fp16.
#pragma once

#include <cstddef>

#if defined(_MSC_VER) && !defined(__clang__)
#error "MSVC has no fp16 type: build with clang (clang-cl, or Visual Studio's ClangCL toolset)"
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace phonon {

// GCC only has _Float16 in C++ from version 13; __fp16 is the arm64 storage type
// both GCC and clang know, and converts to and from float.
#if defined(__aarch64__) || defined(_M_ARM64)
using f16 = __fp16;
#else
using f16 = _Float16;
#endif

inline void f16_to_f32(const f16* src, float* dst, size_t n) {
  size_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
  const auto* s = reinterpret_cast<const float16_t*>(src);
  for (; i + 8 <= n; i += 8) {
    float16x8_t v = vld1q_f16(s + i);
    vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(v)));
    vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(v)));
  }
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(dst + i, vcvt_f32_f16(vld1_f16(s + i)));
  }
#endif
  for (; i < n; i++) dst[i] = float(src[i]);
}

inline void f32_to_f16(const float* src, f16* dst, size_t n) {
  size_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
  auto* d = reinterpret_cast<float16_t*>(dst);
  for (; i + 8 <= n; i += 8) {
    float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
    float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
    vst1q_f16(d + i, vcombine_f16(lo, hi));
  }
  for (; i + 4 <= n; i += 4) {
    vst1_f16(d + i, vcvt_f16_f32(vld1q_f32(src + i)));
  }
#endif
  for (; i < n; i++) dst[i] = f16(src[i]);
}

}  // namespace phonon
