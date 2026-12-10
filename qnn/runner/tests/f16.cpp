#include "f16.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

static uint32_t bits32(float x) {
  uint32_t b;
  std::memcpy(&b, &x, sizeof(b));
  return b;
}

static uint16_t bits16(phonon::f16 x) {
  uint16_t b;
  std::memcpy(&b, &x, sizeof(b));
  return b;
}

int main() {
  for (size_t n : {0u, 1u, 3u, 4u, 7u, 8u, 9u, 15u, 16u, 1920u}) {
    std::vector<float> src(n);
    for (size_t i = 0; i < n; i++) {
      // Mix positive, negative, zero, tiny, and >1 values.
      src[i] = (i % 7 == 0) ? 0.0f : (std::sin(float(i) * 0.137f) * (i % 5 == 0 ? 12.5f : 0.75f));
    }
    std::vector<phonon::f16> half_vec(n), half_ref(n);
    phonon::f32_to_f16(src.data(), half_vec.data(), n);
    for (size_t i = 0; i < n; i++) half_ref[i] = phonon::f16(src[i]);
    for (size_t i = 0; i < n; i++) {
      if (bits16(half_vec[i]) != bits16(half_ref[i])) {
        std::cerr << "f32_to_f16 mismatch at n=" << n << " i=" << i << "\n";
        return 1;
      }
    }

    std::vector<float> dst_vec(n), dst_ref(n);
    phonon::f16_to_f32(half_vec.data(), dst_vec.data(), n);
    for (size_t i = 0; i < n; i++) dst_ref[i] = float(half_vec[i]);
    for (size_t i = 0; i < n; i++) {
      if (bits32(dst_vec[i]) != bits32(dst_ref[i])) {
        std::cerr << "f16_to_f32 mismatch at n=" << n << " i=" << i << "\n";
        return 2;
      }
    }
  }
  std::cout << "f16 checks passed\n";
}
