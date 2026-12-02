#include "text_embedding.hpp"
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
  // Three rows of two: row r is {10r, 10r + 1}.
  const std::vector<float> table = {0, 1, 10, 11, 20, 21};
  const int ids[] = {2, 0, 2};
  std::vector<float> out(4 * 2, -1.0f);
  phonon::embed_tokens(table.data(), 3, 2, ids, 3, out.data(), 4);
  // Each position gets its own token's row, in order, and the padding is zero.
  if (out != std::vector<float>{20, 21, 0, 1, 20, 21, 0, 0}) return 1;
  auto rejects = [&](const int* bad, size_t count, size_t rows) {
    try {
      phonon::embed_tokens(table.data(), 3, 2, bad, count, out.data(), rows);
      return false;
    } catch (const std::exception&) {
      return true;
    }
  };
  const int outside[] = {3};
  const int negative[] = {-1};
  if (!rejects(outside, 1, 4) || !rejects(negative, 1, 4) || !rejects(ids, 3, 2)) return 2;
  std::cout << "text embedding checks passed\n";
}
