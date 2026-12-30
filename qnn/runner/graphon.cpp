#include "graphon.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace graphon {
namespace {

// `SessionOptions::initial_silence_steps`.
constexpr int64_t kInitialSilence = 2;
// What the mask adds to a score to drop it: far below any score, and within fp16.
constexpr float kDrop = -1e4f;

Engine::Shape shape(const nlohmann::json& metadata, const std::string& graph, const char* kind,
                    const std::string& name) {
  return metadata.at("graphs").at(graph).at(kind).at(name).get<Engine::Shape>();
}

size_t count(const Engine::Shape& shape) {
  size_t n = 1;
  for (uint32_t d : shape) n *= d;
  return n;
}

f16* buffer(Engine& engine, const nlohmann::json& metadata, const std::string& graph, const char* kind,
          const std::string& name) {
  return engine.tensor(graph, name, shape(metadata, graph, kind, name));
}

}  // namespace

Ring::Ring(Engine& engine, const nlohmann::json& metadata, const std::string& graph)
    : max_period_(metadata.at("max_period").at(graph).get<float>()) {
  const auto cache = shape(metadata, graph, "inputs", "kv"), added = shape(metadata, graph, "outputs", "kv_new");
  rows_ = size_t(cache.at(0)) * cache.at(1);
  context_ = cache.at(2);
  head_dim_ = cache.at(3);
  steps_ = added.at(2);
  kv_ = buffer(engine, metadata, graph, "inputs", "kv");
  cos_ = buffer(engine, metadata, graph, "inputs", "cos");
  sin_ = buffer(engine, metadata, graph, "inputs", "sin");
  mask_ = buffer(engine, metadata, graph, "inputs", "mask");
  kv_new_ = buffer(engine, metadata, graph, "outputs", "kv_new");
}

void Ring::reset() {
  pos_ = 0;
  // The mask is added to the scores, so it would not hide a NaN that bad audio left here.
  std::memset(kv_, 0, rows_ * context_ * head_dim_ * sizeof(f16));
}

void Ring::prepare() {
  const size_t half = head_dim_ / 2;
  const int64_t context = int64_t(context_);
  for (size_t i = 0; i < steps_; i++) {
    const int64_t query = pos_ + int64_t(i);
    // `attention::rope_tables`, in f32 as there.
    for (size_t j = 0; j < half; j++) {
      const float freq = 1.f / std::pow(max_period_, float(j) / float(half));
      const float angle = float(query) * freq;
      cos_[i * half + j] = f16(std::cos(angle));
      sin_[i * half + j] = f16(std::sin(angle));
    }
    // A query sees its own position and the context - 1 before it. The cache's slots come
    // first, then this call's positions.
    f16* row = mask_ + i * (context_ + steps_);
    for (int64_t slot = 0; slot < context; slot++) {
      // The last position before pos_ in this slot; negative while the slot is empty.
      const int64_t p = pos_ - 1 - ((pos_ - 1 - slot) % context + context) % context;
      row[slot] = f16(p >= 0 && p > query - context ? 0.f : kDrop);
    }
    for (int64_t j = 0; j < int64_t(steps_); j++)
      row[context + j] = f16(j <= int64_t(i) && pos_ + j > query - context ? 0.f : kDrop);
  }
}

void Ring::advance() {
  for (size_t i = 0; i < steps_; i++, pos_++) {
    const size_t slot = size_t(pos_) % context_;
    for (size_t r = 0; r < rows_; r++)
      std::memcpy(kv_ + (r * context_ + slot) * head_dim_, kv_new_ + (r * steps_ + i) * head_dim_,
                  head_dim_ * sizeof(f16));
  }
}

Graphon::Graphon(const std::string& dir, const nlohmann::json& m, std::unique_ptr<Engine> engine)
    : engine_(std::move(engine)), encoder_(*engine_, m, "encoder"), trunk_(*engine_, m, "trunk") {
  if (m.at("model_type") != "graphon") throw std::runtime_error(dir + " is not a Graphon bundle");
  sample_rate_ = m.at("sample_rate");
  frame_ = m.at("frame_samples");
  delay_ = m.at("delay_steps");
  flush_ = m.at("flush_steps");
  card_ = m.at("text").at("card");
  padding_ = m.at("text").at("padding_id");
  end_of_padding_ = m.at("text").at("end_of_padding_id");

  pcm_ = buffer(*engine_, m, "encoder", "inputs", "pcm");
  latent_out_ = buffer(*engine_, m, "encoder", "outputs", "latent");
  latent_in_ = buffer(*engine_, m, "trunk", "inputs", "latent");
  emb_ = buffer(*engine_, m, "trunk", "inputs", "emb");
  logits_ = buffer(*engine_, m, "trunk", "outputs", "logits");
  latent_dim_ = count(shape(m, "trunk", "inputs", "latent"));
  dim_ = count(shape(m, "trunk", "inputs", "emb"));
  if (count(shape(m, "encoder", "inputs", "pcm")) != frame_ || count(shape(m, "trunk", "outputs", "logits")) != card_ ||
      count(shape(m, "encoder", "outputs", "latent")) != latent_dim_)
    throw std::runtime_error("metadata.json: the graphs' shapes do not match the model's");
  for (const auto& [name, dims] : m.at("graphs").at("encoder").at("inputs").items())
    if (name.rfind("conv", 0) == 0)
      convs_.push_back({buffer(*engine_, m, "encoder", "inputs", name),
                        buffer(*engine_, m, "encoder", "outputs", name + "_new"), count(dims.get<Engine::Shape>())});

  const std::string table = dir + "/" + m.at("text_embedding").at("file").get<std::string>();
  text_embedding_.resize((card_ + 1) * dim_);
  std::ifstream f(table, std::ios::binary | std::ios::ate);
  const std::streamsize bytes = std::streamsize(text_embedding_.size() * sizeof(f16));
  if (!f || f.tellg() != bytes) throw std::runtime_error(table + " is missing or not the size metadata.json gives");
  f.seekg(0).read(reinterpret_cast<char*>(text_embedding_.data()), bytes);
  if (!f) throw std::runtime_error("cannot read " + table);

  // `graphon::tokenizer::Pieces`.
  const std::string tokenizer = dir + "/" + m.at("tokenizer").get<std::string>();
  std::ifstream t(tokenizer);
  if (!t) throw std::runtime_error("cannot open " + tokenizer);
  const nlohmann::json vocabulary = nlohmann::json::parse(t);
  for (const auto& p : vocabulary.at("pieces")) {
    const std::string kind = p.at("kind");
    std::string text = p.at("piece");
    const bool byte = kind == "byte";
    if (byte) {
      if (text.size() != 6 || text.rfind("<0x", 0) != 0) throw std::runtime_error("malformed byte piece " + text);
      text = std::string(1, char(std::stoi(text.substr(3, 2), nullptr, 16)));
    } else if (kind != "normal" && kind != "user_defined") {
      text.clear();
    }
    pieces_.push_back({byte, text});
  }
  start();
}

void Graphon::start() {
  encoder_.reset();
  trunk_.reset();
  for (const auto& s : convs_) std::memset(s.in, 0, s.count * sizeof(f16));
  pending_.clear();
  token_ = uint32_t(card_);  // the initial token
  steps_ = samples_ = 0;
  open_ = false;
  word_.clear();
}

void Graphon::push(const float* pcm, size_t n, const OnWord& on_word) {
  if (steps_ == 0 && pending_.empty()) {
    const std::vector<float> silence(size_t(kInitialSilence) * frame_);
    feed(silence.data(), silence.size(), on_word);
  }
  samples_ += int64_t(n);
  feed(pcm, n, on_word);
}

void Graphon::finish(const OnWord& on_word) {
  push(nullptr, 0, on_word);  // the opening silence, for a stream without audio
  const std::vector<float> silence((frame_ - pending_.size()) % frame_ + flush_ * frame_);
  feed(silence.data(), silence.size(), on_word);
  close_word(on_word);
  start();
}

void Graphon::feed(const float* pcm, size_t n, const OnWord& on_word) {
  while (n > 0) {
    const size_t take = std::min(n, frame_ - pending_.size());
    pending_.insert(pending_.end(), pcm, pcm + take);
    pcm += take;
    n -= take;
    if (pending_.size() < frame_) return;
    phonon::f32_to_f16(pending_.data(), pcm_, frame_);
    pending_.clear();
    read(step(), on_word);
  }
}

uint32_t Graphon::step() {
  encoder_.prepare();
  engine_->run("encoder");
  encoder_.advance();
  for (const auto& s : convs_) std::memcpy(s.in, s.out, s.count * sizeof(f16));

  std::memcpy(latent_in_, latent_out_, latent_dim_ * sizeof(f16));
  std::memcpy(emb_, text_embedding_.data() + size_t(token_) * dim_, dim_ * sizeof(f16));
  trunk_.prepare();
  engine_->run("trunk");
  trunk_.advance();
  // The first of equal logits, as `decoder::argmax`; one that is not a number would hide there.
  size_t best = 0;
  for (size_t i = 0; i < card_; i++) {
    if (!std::isfinite(float(logits_[i]))) throw std::runtime_error("the trunk's logits are not finite");
    if (logits_[i] > logits_[best]) best = i;
  }
  token_ = uint32_t(best);
  return token_;
}

// `graphon::words::Words`: a marker opens a word, padding or the next marker closes it.
void Graphon::read(uint32_t token, const OnWord& on_word) {
  if (token == padding_ || token == end_of_padding_) close_word(on_word);
  if (token != padding_) {
    if (!open_) marker_ = steps_;
    open_ = true;
    if (token != end_of_padding_) word_.push_back(token);
  }
  steps_++;
}

void Graphon::close_word(const OnWord& on_word) {
  const std::string text = decode(word_);
  if (open_ && !text.empty()) {
    const double start = seconds(marker_);
    on_word({text, start, std::max(start, seconds(steps_))});
  }
  open_ = false;
  word_.clear();
}

// Where the audio of step `step`'s text starts, in the caller's audio.
double Graphon::seconds(int64_t step) const {
  const int64_t sample = (std::max<int64_t>(step - int64_t(delay_), 0) - kInitialSilence) * int64_t(frame_);
  return double(std::clamp<int64_t>(sample, 0, samples_)) / sample_rate_;
}

std::string Graphon::decode(const std::vector<uint32_t>& tokens) const {
  std::string out;
  for (uint32_t t : tokens) {
    const auto& [byte, piece] = pieces_.at(t);
    if (byte) {
      out += piece;
      continue;
    }
    // U+2581 stands for a space.
    for (size_t i = 0; i < piece.size();) {
      const bool space = piece.compare(i, 3, "\xE2\x96\x81") == 0;
      out += space ? ' ' : piece[i];
      i += space ? 3 : 1;
    }
  }
  const size_t first = out.find_first_not_of(" \t\r\n"), last = out.find_last_not_of(" \t\r\n");
  return first == std::string::npos ? "" : out.substr(first, last - first + 1);
}

}  // namespace graphon
