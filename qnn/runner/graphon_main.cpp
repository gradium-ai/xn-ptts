// graphon: speech to text with a Graphon bundle's graphs.
//
//   graphon --bundle DIR [--soc-model SM...] [--backend htp|cpu] [--lib-dir DIR] [--words] FILE.wav|-
//
// Audio is mono at the model's rate (24 kHz): a 16-bit WAV file, or with `-` raw 16-bit
// little-endian samples on standard input, transcribed as they arrive.
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>

#include "graphon_engine.hpp"

namespace {

// The data of a mono 16-bit PCM WAV file, left for the caller to read from `f`.
uint32_t open_wav(std::ifstream& f, const std::string& path, int sample_rate) {
  f.open(path, std::ios::binary);
  char id[4], form[4];
  uint32_t size = 0;
  auto chunk = [&] { return bool(f.read(id, 4).read(reinterpret_cast<char*>(&size), 4)); };
  if (!chunk() || std::memcmp(id, "RIFF", 4) || !f.read(form, 4) || std::memcmp(form, "WAVE", 4))
    throw std::runtime_error(path + " is not a WAV file");
  bool format = false;
  while (chunk()) {
    if (!std::memcmp(id, "data", 4) && format) return size;
    uint32_t skip = size + size % 2;
    if (!std::memcmp(id, "fmt ", 4) && size >= 16) {
      struct { uint16_t format, channels; uint32_t rate, bytes; uint16_t align, bits; } fmt;
      f.read(reinterpret_cast<char*>(&fmt), sizeof(fmt));
      if (fmt.format != 1 || fmt.bits != 16 || fmt.channels != 1 || fmt.rate != uint32_t(sample_rate))
        throw std::runtime_error(path + " must be mono 16-bit PCM at " + std::to_string(sample_rate) + " Hz");
      format = true;
      skip -= sizeof(fmt);
    }
    f.seekg(skip, std::ios::cur);
  }
  throw std::runtime_error(path + " has no audio");
}

int usage() {
  std::cerr << "usage: graphon --bundle DIR [--soc-model SM...] [--backend htp|cpu] [--lib-dir DIR] [--words]\n"
               "               FILE.wav | -\n";
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  graphon::EngineOptions opt;
  std::string input;
  bool words = false;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    std::string* value = a == "--bundle"      ? &opt.bundle_dir
                         : a == "--soc-model" ? &opt.soc_model
                         : a == "--backend"   ? &opt.backend
                         : a == "--lib-dir"   ? &opt.lib_dir
                                              : nullptr;
    if (value && i + 1 < argc) *value = argv[++i];
    else if (a == "--words") words = true;
    else if (input.empty() && (a == "-" || a[0] != '-')) input = a;
    else return usage();
  }
  if (opt.bundle_dir.empty() || input.empty()) return usage();

  try {
    std::ifstream mf(opt.bundle_dir + "/metadata.json");
    if (!mf) throw std::runtime_error("no metadata.json in " + opt.bundle_dir);
    const nlohmann::json metadata = nlohmann::json::parse(mf);
    graphon::Graphon model(opt.bundle_dir, metadata, graphon::make_engine(opt, metadata));

    std::ifstream wav;
    uint32_t left = UINT32_MAX;
    if (input != "-") left = open_wav(wav, input, model.sample_rate());
    bool first = true;
    auto print = [&](const graphon::Word& w) {
      if (words) std::printf("%.2f\t%.2f\t%s\n", w.start_s, w.stop_s, w.text.c_str());
      else std::printf("%s%s", first ? "" : " ", w.text.c_str());
      first = false;
      std::fflush(stdout);
    };
    const auto start = std::chrono::steady_clock::now();
    // 80 ms at a time, as a live stream comes.
    std::vector<int16_t> samples(size_t(model.sample_rate()) * 2 / 25 + 1);
    std::vector<float> pcm(samples.size());
    size_t total = 0;
    while (left > 1) {
      const size_t want = std::min<size_t>(samples.size(), left / 2);
      size_t n;
      if (input == "-") {
        n = std::fread(samples.data(), 2, want, stdin);
      } else {
        wav.read(reinterpret_cast<char*>(samples.data()), std::streamsize(want * 2));
        n = size_t(wav.gcount()) / 2;
        left -= uint32_t(n * 2);
      }
      if (n == 0) break;
      for (size_t i = 0; i < n; i++) pcm[i] = float(samples[i]) / 32768.f;
      model.push(pcm.data(), n, print);
      total += n;
    }
    model.finish(print);
    if (!words) std::printf("\n");
    const double seconds = double(total) / model.sample_rate();
    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::fprintf(stderr, "%.2f s of audio in %.2f s\n", seconds, took);
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
