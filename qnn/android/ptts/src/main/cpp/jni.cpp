#include "jni_util.hpp"
#include "phonon.hpp"
#include <atomic>
#include <memory>
#include <stdexcept>
#include <string>

using namespace jni_util;

namespace {
struct Session {
  std::unique_ptr<phonon::Phonon> model;
  std::atomic<bool> stopped{false};
};
Session &session(jlong handle) {
  if (!handle)
    throw std::runtime_error("PhononTTS is closed");
  return *reinterpret_cast<Session *>(handle);
}
} // namespace

extern "C" JNIEXPORT jlong JNICALL Java_ai_gradium_phonon_QnnNative_create(
    JNIEnv *env, jobject, jstring bundle, jstring lang, jstring soc,
    jstring libraries) {
  try {
    phonon::Options options;
    options.bundle_dir = utf8(env, bundle);
    options.lang = utf8(env, lang);
    options.soc_model = utf8(env, soc);
    options.lib_dir = utf8(env, libraries);
    options.text_library = options.lib_dir + "/libptts_text.so";
    const auto loading = use_libraries(options.lib_dir);
    auto state = std::make_unique<Session>();
    state->model = std::make_unique<phonon::Phonon>(options);
    return reinterpret_cast<jlong>(state.release());
  } catch (const std::exception &e) {
    error(env, e);
    return 0;
  }
}
extern "C" JNIEXPORT jint JNICALL Java_ai_gradium_phonon_QnnNative_sampleRate(
    JNIEnv *env, jobject, jlong handle) {
  try {
    return session(handle).model->sample_rate();
  } catch (const std::exception &e) {
    error(env, e);
    return 0;
  }
}
extern "C" JNIEXPORT jobjectArray JNICALL
Java_ai_gradium_phonon_QnnNative_voices(JNIEnv *env, jobject, jlong handle) {
  try {
    auto names = session(handle).model->voices();
    auto cls = env->FindClass("java/lang/String");
    auto out = env->NewObjectArray(names.size(), cls, nullptr);
    env->DeleteLocalRef(cls);
    if (!out)
      throw std::bad_alloc();
    for (size_t i = 0; i < names.size(); ++i) {
      auto name = java_string(env, names[i]);
      env->SetObjectArrayElement(out, i, name);
      env->DeleteLocalRef(name);
      if (env->ExceptionCheck())
        return nullptr;
    }
    return out;
  } catch (const std::exception &e) {
    error(env, e);
    return nullptr;
  }
}
extern "C" JNIEXPORT void JNICALL
Java_ai_gradium_phonon_QnnNative_resetStop(JNIEnv *env, jobject, jlong handle) {
  try {
    session(handle).stopped.store(false);
  } catch (const std::exception &e) {
    error(env, e);
  }
}
extern "C" JNIEXPORT void JNICALL
Java_ai_gradium_phonon_QnnNative_stop(JNIEnv *env, jobject, jlong handle) {
  try {
    session(handle).stopped.store(true);
  } catch (const std::exception &e) {
    error(env, e);
  }
}
extern "C" JNIEXPORT jobject JNICALL Java_ai_gradium_phonon_QnnNative_speak(
    JNIEnv *env, jobject, jlong handle, jstring text, jstring voice,
    jobject callback) {
  try {
    auto &state = session(handle);
    auto prompt = utf8(env, text);
    auto selected = voice ? utf8(env, voice) : state.model->default_voice();
    auto cls = env->GetObjectClass(callback);
    auto on_audio = env->GetMethodID(cls, "onAudio", "([F)Z");
    env->DeleteLocalRef(cls);
    if (!on_audio)
      return nullptr;
    phonon::Stats stats;
    state.model->synthesize(
        prompt, selected,
        [&](const float *pcm, size_t count) {
          if (state.stopped.load())
            return false;
          auto array = env->NewFloatArray(count);
          if (!array)
            return false;
          env->SetFloatArrayRegion(array, 0, count, pcm);
          bool keep = false;
          if (!env->ExceptionCheck())
            keep = env->CallBooleanMethod(callback, on_audio, array);
          env->DeleteLocalRef(array);
          return keep && !env->ExceptionCheck();
        },
        &stats, [&] { return state.stopped.load(); }, false);
    if (env->ExceptionCheck())
      return nullptr;
    auto result_class = env->FindClass("ai/gradium/phonon/PhononTTS$Result");
    auto ctor = env->GetMethodID(result_class, "<init>", "(IJDDZ)V");
    auto result =
        env->NewObject(result_class, ctor, stats.frames,
                       static_cast<jlong>(stats.samples), stats.first_audio_ms,
                       stats.total_ms, static_cast<jboolean>(stats.cancelled));
    env->DeleteLocalRef(result_class);
    return result;
  } catch (const std::exception &e) {
    error(env, e);
    return nullptr;
  }
}
extern "C" JNIEXPORT void JNICALL
Java_ai_gradium_phonon_QnnNative_close(JNIEnv *env, jobject, jlong handle) {
  try {
    delete &session(handle);
  } catch (const std::exception &e) {
    error(env, e);
  }
}
