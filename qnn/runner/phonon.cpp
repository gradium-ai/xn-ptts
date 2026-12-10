#include "phonon.hpp"
#include "bundle.hpp"
#include "fade.hpp"
#include "text_embedding.hpp"

#include <chrono>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <map>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace phonon {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

template <typename T>
std::vector<T> read_raw(const std::string& path, size_t expected_count) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  size_t bytes = f.tellg();
  if (bytes != expected_count * sizeof(T))
    throw std::runtime_error(path + ": " + std::to_string(bytes) + " bytes, expected " +
                             std::to_string(expected_count * sizeof(T)));
  std::vector<T> v(expected_count);
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), bytes);
  return v;
}

std::string lib(const Options& o, const std::string& name) {
  return o.lib_dir.empty() ? name : o.lib_dir + "/" + name;
}

// One of QNN's runtime libraries: libQnnHtp.so for "QnnHtp", or QnnHtp.dll on Windows.
std::string qnn_lib(const Options& o, const std::string& name) {
#ifdef _WIN32
  return lib(o, name + ".dll");
#else
  return lib(o, "lib" + name + ".so");
#endif
}

}  // namespace

Phonon::Phonon(const Options& o) : rng_(o.seed) {
  if (o.lang.empty()) throw std::runtime_error("set an explicit normalization language (or none)");
  const std::string dir = o.bundle_dir + "/";
  std::ifstream mf(dir + "metadata.json");
  if (!mf) throw std::runtime_error("no metadata.json in " + o.bundle_dir);
  nlohmann::json meta = nlohmann::json::parse(mf);

  const auto& gen = meta.at("generation");
  sample_rate_ = gen.at("sample_rate");
  frame_rate_ = gen.at("frame_rate");
  cache_slots_ = gen.at("cache_slots");
  prefill_tokens_ = gen.at("prefill_tokens");
  max_tokens_ = gen.at("max_tokens_per_chunk");
  float temperature = o.temperature >= 0 ? o.temperature : float(gen.at("temperature"));
  noise_std_ = std::sqrt(temperature);
  eos_threshold_ = gen.at("eos_threshold");
  min_frames_before_eos_ = gen.at("min_frames_before_eos");
  const auto& layout = gen.at("layout");
  layers2_ = 2 * int(layout.at("layers"));
  heads_ = layout.at("heads");
  head_dim_ = layout.at("head_dim");

  const auto& bos = gen.at("bos");
  size_t bos_count = 1;
  for (int d : bos.at("shape")) bos_count *= d;
  bos_ = read_raw<f16>(dir + std::string(bos.at("file")), bos_count);

  // The text table prefill's input is looked up in. Bundles exported before it was added take
  // token ids in prefill instead, and have none.
  if (gen.contains("text_embedding")) {
    const auto& table = gen.at("text_embedding");
    const auto& shape = table.at("shape");
    if (shape.size() != 2 || table.value("dtype", "float16") != "float16")
      throw std::runtime_error("text_embedding must be float16 [vocab, dim]");
    text_vocab_ = shape[0];
    text_dim_ = shape[1];
    text_embedding_ = read_raw<f16>(dir + std::string(table.at("file")), text_vocab_ * text_dim_);
  }

  for (const auto& v : meta.at("voices")) {
    Voice voice;
    voice.name = v.at("name");
    voice.length = v.at("length");
    voice.kv = read_raw<f16>(dir + std::string(v.at("file")), size_t(layers2_) * heads_ * voice.length * head_dim_);
    voices_.push_back(std::move(voice));
  }

  const auto& text = meta.at("text");
  std::string library = o.text_library;
  if (library.empty()) {
    // The standalone CLI can load the text frontend from its supplied bundle.
#if defined(__ANDROID__)
    const char* platform = "android-arm64";
    const char* fallback = "libptts_text.so";
#elif defined(_WIN32)
    const char* platform = "windows-arm64";
    const char* fallback = "ptts_text.dll";
#else
    const char* platform = "linux-arm64";
    const char* fallback = "libptts_text.so";
#endif
    const auto& entry = text.contains("library") ? text.at("library") : nlohmann::json(fallback);
    std::string name = entry.is_object() ? std::string(entry.at(platform)) : std::string(entry);
    std::ifstream in_bundle(dir + name);
    library = in_bundle ? dir + name : lib(o, name);
  }
  text_ = std::make_unique<PttsText>(library, dir + std::string(text.at("tokenizer")), o.lang);

  const auto& rt = meta.at("runtime");
  std::vector<std::pair<std::string, std::string>> files;
  std::string backend_lib;
  if (o.backend == "htp") {
    backend_lib = "QnnHtp";
    files.push_back({"", dir + std::string(select_context_binary(rt.at("context_binaries"), o.soc_model))});
  } else if (o.backend == "cpu" || o.backend == "gpu") {
    backend_lib = o.backend == "cpu" ? "QnnCpu" : "QnnGpu";
    for (const auto& [graph, file] : rt.at("dlcs").items()) files.push_back({graph, dir + std::string(file)});
  } else {
    throw std::runtime_error("unknown backend " + o.backend + " (htp, cpu or gpu)");
  }
  model_ = std::make_unique<QnnModel>(qnn_lib(o, backend_lib), qnn_lib(o, "QnnSystem"), files);
  alloc_buffers();
  pcm_.resize(buf_.audio_count);

  // Pre-load the default voice into the freshly zeroed KV cache so the first
  // utterance skips copying it during TTFA.
  if (!voices_.empty()) {
    const Voice* def = &voices_.front();
    for (const auto& v : voices_)
      if (v.name == "default") { def = &v; break; }
    prepare_voice_kv(*def);
  }
}

void Phonon::alloc_buffers() {
  const Graph& prefill = model_->graph("prefill");
  const Graph& step = model_->graph("step");
  bool takes_emb = false;
  for (const auto& t : prefill.inputs) takes_emb |= t.name == "emb";
  if (takes_emb) {
    const TensorInfo& emb = prefill.input("emb");
    if (text_embedding_.empty())
      throw std::runtime_error("prefill takes embeddings, but the bundle has no text_embedding");
    if (emb.count != size_t(prefill_tokens_) * text_dim_)
      throw std::runtime_error("text_embedding does not match prefill's emb input");
  }

  std::vector<const TensorInfo*> reqs;
  auto add = [&](const TensorInfo& t) -> size_t {
    reqs.push_back(&t);
    return reqs.size() - 1;
  };
  const size_t i_kv = add(prefill.input("kv_cache"));  // step's kv_cache has the same shape
  buf_.kv_count = prefill.input("kv_cache").count;
  const size_t i_text = takes_emb ? add(prefill.input("emb")) : add(prefill.input("tokens"));
  const size_t i_pos = add(prefill.input("pos"));
  const size_t i_frame = add(step.input("frame"));
  const size_t i_prefill_kv = add(prefill.output("output_0"));
  // Step's outputs, in order: audio, EOS logit, next emb, new keys/values, latent, Mimi states.
  const size_t i_emb0 = add(step.input("emb"));
  const size_t i_emb1 = add(step.output("output_2"));
  buf_.emb_count = step.input("emb").count;
  const size_t i_noise = add(step.input("noise"));
  buf_.noise_count = step.input("noise").count;
  const size_t i_audio = add(step.output("output_0"));
  buf_.audio_count = step.output("output_0").count;
  const size_t i_eos = add(step.output("output_1"));
  const size_t i_step_kv = add(step.output("output_3"));
  const size_t i_latent = add(step.output("output_4"));
  std::vector<std::pair<size_t, size_t>> i_states;
  for (int k = 0;; k++) {
    std::string name = "mimi_states_" + std::to_string(k);
    bool found = false;
    for (const auto& t : step.inputs) found |= t.name == name;
    if (!found) break;
    size_t s0 = add(step.input(name));
    size_t s1 = add(step.output("output_" + std::to_string(5 + k)));
    i_states.push_back({s0, s1});
    buf_.state_counts.push_back(step.input(name).count);
  }

  std::vector<void*> ptrs = model_->alloc_batch(reqs);
  auto as_f16 = [&](size_t idx) { return static_cast<f16*>(ptrs[idx]); };
  auto as_i32 = [&](size_t idx) { return static_cast<int32_t*>(ptrs[idx]); };

  buf_.kv = as_f16(i_kv);
  if (takes_emb) buf_.text_emb = as_f16(i_text);
  else buf_.tokens = as_i32(i_text);
  buf_.pos = as_i32(i_pos);
  buf_.frame = as_i32(i_frame);
  buf_.prefill_kv = as_f16(i_prefill_kv);
  buf_.emb[0] = as_f16(i_emb0);
  buf_.emb[1] = as_f16(i_emb1);
  buf_.noise = as_f16(i_noise);
  buf_.audio = as_f16(i_audio);
  buf_.eos = as_f16(i_eos);
  buf_.step_kv = as_f16(i_step_kv);
  buf_.latent = as_f16(i_latent);
  for (auto [s0, s1] : i_states) {
    buf_.states[0].push_back(as_f16(s0));
    buf_.states[1].push_back(as_f16(s1));
  }
  if (bos_.size() != buf_.emb_count) throw std::runtime_error("bos.bin does not match step's emb input");

  // Pre-bind QNN tensor arrays once for prefill and both ping-pong step configurations.
  if (buf_.text_emb) {
    prefill_call_ = model_->prepare(prefill, {{"emb", buf_.text_emb}, {"kv_cache", buf_.kv}, {"pos", buf_.pos}},
                                    {{"output_0", buf_.prefill_kv}});
  } else {
    prefill_call_ = model_->prepare(prefill, {{"tokens", buf_.tokens}, {"kv_cache", buf_.kv}, {"pos", buf_.pos}},
                                    {{"output_0", buf_.prefill_kv}});
  }
  for (int cur = 0; cur < 2; cur++) {
    std::map<std::string, const void*> in = {{"emb", buf_.emb[cur]}, {"noise", buf_.noise}, {"kv_cache", buf_.kv},
                                             {"pos", buf_.pos},       {"frame", buf_.frame}};
    std::map<std::string, void*> outs = {{"output_0", buf_.audio},       {"output_1", buf_.eos},
                                         {"output_2", buf_.emb[1 - cur]}, {"output_3", buf_.step_kv},
                                         {"output_4", buf_.latent}};
    for (size_t k = 0; k < buf_.states[0].size(); k++) {
      in["mimi_states_" + std::to_string(k)] = buf_.states[cur][k];
      outs["output_" + std::to_string(5 + k)] = buf_.states[1 - cur][k];
    }
    step_call_[cur] = model_->prepare(step, in, outs);
  }
  kv_voice_ = nullptr;
  kv_dirty_end_ = 0;
  states0_dirty_ = false;
}

void Phonon::prepare_voice_kv(const Voice& voice) {
  const size_t row = size_t(head_dim_);
  const size_t plane = size_t(cache_slots_) * row;  // one (layer, k/v, head)
  const int planes = layers2_ * heads_;
  f16* kv = buf_.kv;
  if (kv_voice_ != &voice) {
    kv_voice_ = nullptr;
    const size_t copy_bytes = size_t(voice.length) * row * sizeof(f16);
    const int zero_end = kv_dirty_end_;
    kv_dirty_end_ = std::max(kv_dirty_end_, voice.length);
    if (zero_end > voice.length) {
      const size_t zero_bytes = size_t(zero_end - voice.length) * row * sizeof(f16);
      for (int lh = 0; lh < planes; lh++) {
        f16* dst = &kv[lh * plane];
        std::memcpy(dst, &voice.kv[size_t(lh) * voice.length * row], copy_bytes);
        std::memset(dst + size_t(voice.length) * row, 0, zero_bytes);
      }
    } else {
      for (int lh = 0; lh < planes; lh++)
        std::memcpy(&kv[lh * plane], &voice.kv[size_t(lh) * voice.length * row], copy_bytes);
    }
    kv_voice_ = &voice;
  } else if (kv_dirty_end_ > voice.length) {
    const size_t zero_bytes = size_t(kv_dirty_end_ - voice.length) * row * sizeof(f16);
    const size_t offset = size_t(voice.length) * row;
    for (int lh = 0; lh < planes; lh++)
      std::memset(&kv[lh * plane + offset], 0, zero_bytes);
  }
  kv_dirty_end_ = voice.length;
}

std::vector<std::string> Phonon::voices() const {
  std::vector<std::string> names;
  for (const auto& v : voices_) names.push_back(v.name);
  return names;
}

std::string Phonon::default_voice() const {
  for (const auto& v : voices_)
    if (v.name == "default") return v.name;
  if (voices_.empty()) throw std::runtime_error("the bundle has no voices");
  return voices_.front().name;
}

std::vector<float> Phonon::synthesize(const std::string& text, const std::string& voice_name,
                                         const std::function<bool(const float*, size_t)>& on_audio,
                                         Stats* stats_out, const std::function<bool()>& should_stop, bool collect_audio) {
  const Voice* voice = nullptr;
  for (const auto& v : voices_)
    if (v.name == voice_name) voice = &v;
  if (!voice) throw std::runtime_error("no voice " + voice_name);

  Stats stats;
  std::vector<float> out;
  auto t0 = Clock::now();
  model_->set_performance_mode(true);
  struct ResetPerformance {
    QnnModel* model;
    ~ResetPerformance() { model->set_performance_mode(false); }
  } reset{model_.get()};

  auto chunks = text_->split(text, max_tokens_, frame_rate_);
  if (collect_audio && !chunks.empty()) {
    size_t est_frames = 0;
    for (const auto& c : chunks) est_frames += size_t(std::max(c.frame_budget, 0));
    out.reserve(est_frames * buf_.audio_count);
  }
  for (const auto& chunk : chunks) {
    if (should_stop && should_stop()) { stats.cancelled = true; break; }
    generate_chunk(chunk, *voice, on_audio, out, stats, t0, should_stop, collect_audio);
    stats.chunks++;
    if (stats.cancelled) break;
  }
  stats.total_ms = ms_since(t0);
  if (model_->profiling()) {
    for (const auto& [graph, t] : model_->timing()) {
      if (graph == "prefill") stats.prefill_calls = t.calls, stats.prefill_npu_ms = t.npu_us / 1000;
      if (graph == "step") stats.step_calls = t.calls, stats.step_npu_ms = t.npu_us / 1000;
    }
  }
  if (stats_out) *stats_out = stats;
  return out;
}

void Phonon::generate_chunk(const Chunk& chunk, const Voice& voice,
                               const std::function<bool(const float*, size_t)>& on_audio, std::vector<float>& out,
                               Stats& stats, Clock::time_point start, const std::function<bool()>& should_stop,
                               bool collect_audio) {
  const std::vector<int>& ids = chunk.ids;
  const int n = ids.size();
  if (n == 0) return;
  // prefill runs in pieces of prefill_tokens_, each needing that many free slots.
  const int pieces = (n + prefill_tokens_ - 1) / prefill_tokens_;
  if (voice.length + (pieces - 1) * prefill_tokens_ + prefill_tokens_ > cache_slots_)
    throw std::runtime_error("text chunk too long for the cache (" + std::to_string(n) + " tokens)");
  const int frames_after_eos = chunk.frames_after_eos;
  const int max_frames = std::min(chunk.frame_budget, cache_slots_ - voice.length - n);

  // The cache starts as the voice prompt, in slots 0..length-1. Each chunk starts
  // from the voice again, as ptts does.
  const size_t row = size_t(head_dim_);
  const size_t plane = size_t(cache_slots_) * row;  // one (layer, k/v, head)
  const int planes = layers2_ * heads_;
  f16* kv = buf_.kv;
  prepare_voice_kv(voice);
  int pos = voice.length;
  struct TrackDirty {
    int* dirty_end;
    int* pos;
    ~TrackDirty() { *dirty_end = std::max(*dirty_end, *pos); }
  } track_dirty{&kv_dirty_end_, &pos};

  // Writes a [2L, H, s, D] block's first `count` positions into the cache at `at`.
  auto write_kv = [&](const f16* block, int s, int count, int at) {
    const size_t copy_bytes = size_t(count) * row * sizeof(f16);
    const size_t src_stride = size_t(s) * row;
    f16* dst = &kv[size_t(at) * row];
    const f16* src = block;
    for (int lh = 0; lh < planes; lh++) {
      std::memcpy(dst, src, copy_bytes);
      dst += plane;
      src += src_stride;
    }
  };

  {
    auto t = Clock::now();
    for (int first = 0; first < n; first += prefill_tokens_) {
      if (should_stop && should_stop()) { stats.cancelled = true; return; }
      const int count = std::min(prefill_tokens_, n - first);
      *buf_.pos = pos;
      if (buf_.text_emb) {
        embed_tokens(text_embedding_.data(), text_vocab_, text_dim_, ids.data() + first, count, buf_.text_emb,
                     prefill_tokens_);
      } else {
        std::memset(buf_.tokens + count, 0, size_t(prefill_tokens_ - count) * sizeof(int32_t));
        std::memcpy(buf_.tokens, ids.data() + first, size_t(count) * sizeof(int32_t));
      }
      model_->execute(prefill_call_);
      write_kv(buf_.prefill_kv, prefill_tokens_, count, pos);
      pos += count;
    }
    stats.prefill_ms += ms_since(t);
  }

  // Step reads emb and the Mimi states from set `cur` and writes the next ones
  // into the other set; the two swap after every frame.
  int cur = 0;
  std::memcpy(buf_.emb[0], bos_.data(), buf_.emb_count * sizeof(f16));
  if (states0_dirty_) {
    for (size_t k = 0; k < buf_.states[0].size(); k++)
      std::memset(buf_.states[0][k], 0, buf_.state_counts[k] * sizeof(f16));
    states0_dirty_ = false;
  }
  std::normal_distribution<float> normal(0.0f, noise_std_);

  int eos_frame = -1;
  const size_t fade_len = fade_in_len(sample_rate_);
  const size_t audio_count = buf_.audio_count;
  size_t delivered = 0;  // samples of this chunk so far, for the fade-in
  for (int frame = 0; frame < max_frames; frame++) {
    if (should_stop && should_stop()) { stats.cancelled = true; return; }
    auto t = Clock::now();
    for (size_t k = 0; k < buf_.noise_count; k++) buf_.noise[k] = f16(normal(rng_));
    *buf_.pos = pos;
    *buf_.frame = frame;
    if (cur == 1) states0_dirty_ = true;
    model_->execute(step_call_[cur]);
    stats.step_ms += ms_since(t);
    write_kv(buf_.step_kv, 1, 1, pos);
    pos++;
    cur = 1 - cur;

    if (eos_frame < 0 && frame >= min_frames_before_eos_ && float(*buf_.eos) > eos_threshold_) eos_frame = frame;
    if (eos_frame >= 0 && frame >= eos_frame + frames_after_eos) break;

    float* dst_pcm = nullptr;
    if (collect_audio && !on_audio) {
      const size_t old_size = out.size();
      out.resize(old_size + audio_count);
      dst_pcm = out.data() + old_size;
    } else {
      dst_pcm = pcm_.data();
    }
    f16_to_f32(buf_.audio, dst_pcm, audio_count);
    fade_in(dst_pcm, audio_count, delivered, fade_len);
    delivered += audio_count;
    if (collect_audio && on_audio) out.insert(out.end(), dst_pcm, dst_pcm + audio_count);
    stats.samples += audio_count;
    stats.frames++;
    if (stats.first_audio_ms < 0) stats.first_audio_ms = ms_since(start);
    if (on_audio && !on_audio(dst_pcm, audio_count)) { stats.cancelled = true; return; }
  }
}

}  // namespace phonon
