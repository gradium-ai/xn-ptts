// What the `graphon` command runs a bundle's graphs with: QNN (graphon_qnn.cpp), or in the
// tests ONNX Runtime (tests/graphon_onnx.cpp).
#pragma once

#include "graphon.hpp"

namespace graphon {

struct EngineOptions {
  std::string bundle_dir;
  std::string backend = "htp";  // htp (context binary on the NPU) or cpu (fp32 DLCs)
  std::string lib_dir;          // where libQnn*.so live; empty: the loader's search path
  std::string soc_model;        // htp: matched against the bundle's soc_models
};

std::unique_ptr<Engine> make_engine(const EngineOptions& options, const nlohmann::json& metadata);

}  // namespace graphon
