// What the JNI layers of the Phonon and Graphon libraries share.
#pragma once

#include <cstdlib>
#include <jni.h>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>

namespace jni_util {
inline void error(JNIEnv *env, const std::exception &e) {
  if (!env->ExceptionCheck()) {
    auto cls = env->FindClass("java/lang/IllegalStateException");
    env->ThrowNew(cls, e.what());
    env->DeleteLocalRef(cls);
  }
}
// JNI's modified UTF-8 would change supplementary characters before
// tokenization.
inline std::string utf8(JNIEnv *env, jstring value) {
  if (!value)
    throw std::runtime_error("null string");
  auto cls = env->FindClass("java/lang/String");
  auto method = env->GetMethodID(cls, "getBytes", "(Ljava/lang/String;)[B");
  auto charset = env->NewStringUTF("UTF-8");
  auto bytes =
      static_cast<jbyteArray>(env->CallObjectMethod(value, method, charset));
  env->DeleteLocalRef(charset);
  env->DeleteLocalRef(cls);
  if (!bytes || env->ExceptionCheck())
    throw std::runtime_error("cannot encode string");
  std::string out(env->GetArrayLength(bytes), '\0');
  env->GetByteArrayRegion(bytes, 0, out.size(),
                          reinterpret_cast<jbyte *>(out.data()));
  env->DeleteLocalRef(bytes);
  if (env->ExceptionCheck())
    throw std::runtime_error("cannot read string");
  if (out.find('\0') != std::string::npos)
    throw std::runtime_error("strings cannot contain NUL");
  return out;
}
inline jstring java_string(JNIEnv *env, const std::string &text) {
  auto cls = env->FindClass("java/lang/String");
  auto ctor = env->GetMethodID(cls, "<init>", "([BLjava/lang/String;)V");
  auto bytes = env->NewByteArray(text.size());
  if (!bytes)
    throw std::bad_alloc();
  env->SetByteArrayRegion(bytes, 0, text.size(),
                          reinterpret_cast<const jbyte *>(text.data()));
  auto charset = env->NewStringUTF("UTF-8");
  auto out = static_cast<jstring>(env->NewObject(cls, ctor, bytes, charset));
  env->DeleteLocalRef(charset);
  env->DeleteLocalRef(bytes);
  env->DeleteLocalRef(cls);
  return out;
}
// The extracted APK libraries contain the matching DSP skels too. Configure
// before QNN loads, and hold the lock until the model has loaded.
[[nodiscard]] inline std::unique_lock<std::mutex>
use_libraries(const std::string &lib_dir) {
  static std::mutex init;
  std::unique_lock<std::mutex> lock(init);
  const char *existing = std::getenv("ADSP_LIBRARY_PATH");
  std::string dsp = existing ? existing : "";
  if (dsp.empty())
    dsp = "/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp";
  const std::string prefix = lib_dir + ";";
  if (dsp != lib_dir && dsp.rfind(prefix, 0) != 0)
    dsp = prefix + dsp;
  if (setenv("ADSP_LIBRARY_PATH", dsp.c_str(), 1) != 0)
    throw std::runtime_error("cannot set ADSP_LIBRARY_PATH");
  return lock;
}
} // namespace jni_util
