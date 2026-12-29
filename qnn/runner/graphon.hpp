// Graphon on QNN: the streaming loop around a bundle's encoder and trunk graphs, which
// qnn/graphon/export.py writes. No QNN here: the graphs run behind `Engine`.
#pragma once

#include <nlohmann/json.hpp>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "f16.hpp"

namespace graphon {

using phonon::f16;

// Runs the bundle's graphs on buffers it owns.
class Engine {
 public:
  using Shape = std::vector<uint32_t>;
  virtual ~Engine() = default;
  // The buffer of a graph's input or output, zeroed, at the same address for good. Throws when
  // the compiled graph has no such tensor or another shape.
  virtual f16* tensor(const std::string& graph, const std::string& name, const Shape& shape) = 0;
  virtual void run(const std::string& graph) = 0;
};

// The host's side of a graph's attention: rope and the mask for the positions of the next call,
// and its cache, a ring where position p lives in slot p % context.
class Ring {
 public:
  Ring(Engine& engine, const nlohmann::json& metadata, const std::string& graph);
  void prepare();  // before the graph runs: cos, sin and mask
  void advance();  // after: its new keys and values into the cache
  void reset();

 private:
  size_t rows_, context_, steps_, head_dim_;  // rows: 2 * layers * heads
  float max_period_;
  int64_t pos_ = 0;
  f16 *kv_, *kv_new_, *cos_, *sin_, *mask_;
};

struct Word {
  std::string text;
  double start_s = 0, stop_s = 0;  // in the caller's audio
};

// One stream at a time over a bundle: push audio as it arrives, then finish.
class Graphon {
 public:
  using OnWord = std::function<void(const Word&)>;

  // `engine` holds the graphs of the bundle at `bundle_dir`, whose metadata.json is `metadata`.
  Graphon(const std::string& bundle_dir, const nlohmann::json& metadata, std::unique_ptr<Engine> engine);

  int sample_rate() const { return sample_rate_; }

  // Drops the current stream, also after an error, and gets ready for a new one.
  void start();
  // Mono samples at sample_rate(), any number of them.
  void push(const float* pcm, size_t n, const OnWord& on_word);
  // Brings out the last words, on silence, and gets ready for a new stream.
  void finish(const OnWord& on_word);

 private:
  void feed(const float* pcm, size_t n, const OnWord& on_word);
  uint32_t step();  // runs pcm_, returns the step's token
  void read(uint32_t token, const OnWord& on_word);
  void close_word(const OnWord& on_word);
  double seconds(int64_t step) const;
  std::string decode(const std::vector<uint32_t>& tokens) const;

  std::unique_ptr<Engine> engine_;
  Ring encoder_, trunk_;
  int sample_rate_;
  size_t frame_, delay_, flush_, card_, dim_, latent_dim_;
  uint32_t padding_, end_of_padding_;
  std::vector<f16> text_embedding_;               // [card + 1, dim]
  std::vector<std::pair<bool, std::string>> pieces_;  // whether it is a byte, and the text
  struct State {
    f16 *in, *out;
    size_t count;
  };
  std::vector<State> convs_;
  f16 *pcm_, *latent_out_, *latent_in_, *emb_, *logits_;

  // The stream. Its first steps are silence, as graphon::transcriber's sessions start.
  std::vector<float> pending_;
  uint32_t token_ = 0;
  int64_t steps_ = 0, samples_ = 0;  // steps run, and the caller's samples so far
  bool open_ = false;                // a word is being written, from marker_
  int64_t marker_ = 0;
  std::vector<uint32_t> word_;
};

}  // namespace graphon
