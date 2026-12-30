cmake_minimum_required(VERSION 3.16)
project(phonon_bundle_tests CXX)

include(../cmake/Json.cmake)
enable_testing()
add_executable(qnn_bundle_test bundle.cpp)
target_compile_features(qnn_bundle_test PRIVATE cxx_std_17)
target_include_directories(qnn_bundle_test PRIVATE ..)
target_link_libraries(qnn_bundle_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME qnn_bundle COMMAND qnn_bundle_test)

add_executable(qnn_fade_test fade.cpp)
target_compile_features(qnn_fade_test PRIVATE cxx_std_17)
target_include_directories(qnn_fade_test PRIVATE ..)
add_test(NAME qnn_fade COMMAND qnn_fade_test)

add_executable(qnn_text_embedding_test text_embedding.cpp)
target_compile_features(qnn_text_embedding_test PRIVATE cxx_std_17)
target_include_directories(qnn_text_embedding_test PRIVATE ..)
add_test(NAME qnn_text_embedding COMMAND qnn_text_embedding_test)

add_executable(qnn_f16_test f16.cpp)
target_compile_features(qnn_f16_test PRIVATE cxx_std_17)
target_include_directories(qnn_f16_test PRIVATE ..)
add_test(NAME qnn_f16 COMMAND qnn_f16_test)

# The graphon command on ONNX Runtime, which qnn/graphon/test_export.py compares with the graphon
# crate's. Needs an ONNX Runtime release: -DONNXRUNTIME_ROOT=<its folder>.
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime release folder")
if(ONNXRUNTIME_ROOT)
  add_executable(graphon_onnx ../graphon_main.cpp ../graphon.cpp graphon_onnx.cpp)
  target_compile_features(graphon_onnx PRIVATE cxx_std_17)
  target_include_directories(graphon_onnx PRIVATE .. ${ONNXRUNTIME_ROOT}/include)
  target_link_libraries(graphon_onnx PRIVATE nlohmann_json::nlohmann_json ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so)
  set_target_properties(graphon_onnx PROPERTIES BUILD_RPATH ${ONNXRUNTIME_ROOT}/lib)

  # The Android library's JNI layer on the same engine, for its unit tests on this machine's JVM.
  find_package(JNI)
  if(JNI_FOUND)
    set(ANDROID_DIR ../../android)
    add_library(graphon_jni SHARED ${ANDROID_DIR}/graphon/src/main/cpp/jni.cpp ../graphon.cpp graphon_onnx.cpp)
    target_compile_features(graphon_jni PRIVATE cxx_std_17)
    target_include_directories(graphon_jni PRIVATE .. ${ANDROID_DIR}/ptts/src/main/cpp ${ONNXRUNTIME_ROOT}/include
                               ${JNI_INCLUDE_DIRS})
    target_link_libraries(graphon_jni PRIVATE nlohmann_json::nlohmann_json ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so)
    set_target_properties(graphon_jni PROPERTIES OUTPUT_NAME graphon_qnn BUILD_RPATH ${ONNXRUNTIME_ROOT}/lib)
  endif()
endif()
