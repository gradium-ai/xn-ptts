#include "graphon_engine.hpp"
#include "jni_util.hpp"
#include <fstream>
#include <memory>
#include <vector>

using namespace jni_util;

namespace {
graphon::Graphon &model(jlong handle) {
  if (!handle)
    throw std::runtime_error("Graphon is closed");
  return *reinterpret_cast<graphon::Graphon *>(handle);
}
jobjectArray java_words(JNIEnv *env, const std::vector<graphon::Word> &words) {
  auto cls = env->FindClass("ai/gradium/graphon/Graphon$Word");
  if (!cls)
    return nullptr;
  auto ctor = env->GetMethodID(cls, "<init>", "(Ljava/lang/String;DD)V");
  auto out = ctor ? env->NewObjectArray(words.size(), cls, nullptr) : nullptr;
  for (size_t i = 0; out && i < words.size(); ++i) {
    auto text = java_string(env, words[i].text);
    auto word = text ? env->NewObject(cls, ctor, text, words[i].start_s,
                                      words[i].stop_s)
                     : nullptr;
    if (!word)
      return nullptr;
    env->SetObjectArrayElement(out, i, word);
    env->DeleteLocalRef(word);
    env->DeleteLocalRef(text);
  }
  env->DeleteLocalRef(cls);
  return out;
}
} // namespace

extern "C" JNIEXPORT jlong JNICALL Java_ai_gradium_graphon_QnnNative_create(
    JNIEnv *env, jobject, jstring bundle, jstring soc, jstring libraries) {
  try {
    graphon::EngineOptions options;
    options.bundle_dir = utf8(env, bundle);
    options.soc_model = utf8(env, soc);
    options.lib_dir = utf8(env, libraries);
    std::ifstream file(options.bundle_dir + "/metadata.json");
    if (!file)
      throw std::runtime_error("no metadata.json in " + options.bundle_dir);
    const auto metadata = nlohmann::json::parse(file);
    const auto loading = use_libraries(options.lib_dir);
    return reinterpret_cast<jlong>(
        new graphon::Graphon(options.bundle_dir, metadata,
                             graphon::make_engine(options, metadata)));
  } catch (const std::exception &e) {
    error(env, e);
    return 0;
  }
}
extern "C" JNIEXPORT jint JNICALL Java_ai_gradium_graphon_QnnNative_sampleRate(
    JNIEnv *env, jobject, jlong handle) {
  try {
    return model(handle).sample_rate();
  } catch (const std::exception &e) {
    error(env, e);
    return 0;
  }
}
extern "C" JNIEXPORT void JNICALL Java_ai_gradium_graphon_QnnNative_start(
    JNIEnv *env, jobject, jlong handle) {
  try {
    model(handle).start();
  } catch (const std::exception &e) {
    error(env, e);
  }
}
extern "C" JNIEXPORT jobjectArray JNICALL
Java_ai_gradium_graphon_QnnNative_push(JNIEnv *env, jobject, jlong handle,
                                       jfloatArray samples) {
  try {
    std::vector<float> pcm(env->GetArrayLength(samples));
    if (!pcm.empty()) {
      env->GetFloatArrayRegion(samples, 0, pcm.size(), pcm.data());
      if (env->ExceptionCheck())
        return nullptr;
    }
    std::vector<graphon::Word> words;
    model(handle).push(pcm.data(), pcm.size(),
                       [&](const graphon::Word &w) { words.push_back(w); });
    return java_words(env, words);
  } catch (const std::exception &e) {
    error(env, e);
    return nullptr;
  }
}
extern "C" JNIEXPORT jobjectArray JNICALL
Java_ai_gradium_graphon_QnnNative_finish(JNIEnv *env, jobject, jlong handle) {
  try {
    std::vector<graphon::Word> words;
    model(handle).finish(
        [&](const graphon::Word &w) { words.push_back(w); });
    return java_words(env, words);
  } catch (const std::exception &e) {
    error(env, e);
    return nullptr;
  }
}
extern "C" JNIEXPORT void JNICALL Java_ai_gradium_graphon_QnnNative_close(
    JNIEnv *env, jobject, jlong handle) {
  try {
    delete &model(handle);
  } catch (const std::exception &e) {
    error(env, e);
  }
}
