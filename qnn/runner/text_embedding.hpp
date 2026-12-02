// Prefill's input: a chunk's token ids looked up in the bundle's text table.
#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace phonon {

// Writes the rows of `ids[0..count)` from `table` ([vocab, dim], row major) into `out`
// ([rows, dim]), and zeros into the rows after them. The graph itself has no lookup: AI Hub's
// converter has compiled each form of it wrongly on the device.
template <typename T>
void embed_tokens(const T* table, size_t vocab, size_t dim, const int* ids, size_t count, T* out,
                  size_t rows) {
  if (count > rows) throw std::runtime_error("more tokens than prefill takes");
  for (size_t i = 0; i < count; i++) {
    if (ids[i] < 0 || size_t(ids[i]) >= vocab)
      throw std::runtime_error("token id " + std::to_string(ids[i]) + " is outside the text table");
    std::copy(table + size_t(ids[i]) * dim, table + (size_t(ids[i]) + 1) * dim, out + i * dim);
  }
  std::fill(out + count * dim, out + rows * dim, T(0));
}

}  // namespace phonon
