// Build-time adapter for the QAIRT context binary generator. No code from
// this library runs on the board. The original HTP backend compiles the graph.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>

#include "QnnInterface.h"
#include "QnnOpDef.h"

namespace {
QNN_INTERFACE_VER_TYPE htp;
thread_local Qnn_GraphHandle_t step = nullptr;

// Keep only the preceding feature-map transpose. Copy its input metadata
// because the DLC composer owns the pointers passed to graphAddNode.
struct Producer {
  Qnn_GraphHandle_t graph = nullptr;
  uint32_t input = 0, output = 0;
  std::string name;
  std::array<uint32_t, 3> shape{};
};
thread_local Producer previous;

Qnn_ErrorHandle_t create(Qnn_ContextHandle_t context, const char* name,
                         const QnnGraph_Config_t** configs, Qnn_GraphHandle_t* graph) {
  auto status = htp.graphCreate(context, name, configs, graph);
  previous.graph = nullptr;
  step = status == QNN_SUCCESS && name && !std::strcmp(name, "step") ? *graph : nullptr;
  return status;
}

bool feature(const Qnn_Tensor_t& t) {
  if (t.version != QNN_TENSOR_VERSION_2) return false;
  const auto& v = t.v2;
  return v.type == QNN_TENSOR_TYPE_NATIVE && v.dataType == QNN_DATATYPE_FLOAT_32 &&
         v.dataFormat == QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER && !v.isDynamicDimensions &&
         v.rank == 3 && v.dimensions[0] == 1 && v.name;
}

bool elu(const Qnn_OpConfigV1_t& op) {
  if (std::strcmp(op.typeName, QNN_OP_ELEMENT_WISE_NEURON)) return false;
  for (unsigned i = 0; i < op.numOfParams; ++i) {
    const auto& p = op.params[i];
    if (p.paramType == QNN_PARAMTYPE_SCALAR && !std::strcmp(p.name, "operation"))
      return p.scalarParam.dataType == QNN_DATATYPE_UINT_32 &&
             p.scalarParam.uint32Value == QNN_OP_ELEMENT_WISE_NEURON_OPERATION_ELU;
  }
  return false;
}

constexpr uint32_t perm[] = {0, 2, 1};

bool swaps_channels(const Qnn_OpConfigV1_t& op) {
  if (std::strcmp(op.typeName, QNN_OP_TRANSPOSE) || op.numOfParams != 1) return false;
  const auto& p = op.params[0];
  if (p.paramType != QNN_PARAMTYPE_TENSOR || std::strcmp(p.name, "perm") ||
      p.tensorParam.version != QNN_TENSOR_VERSION_2) return false;
  const auto& t = p.tensorParam.v2;
  return t.type == QNN_TENSOR_TYPE_STATIC && t.dataType == QNN_DATATYPE_UINT_32 &&
         t.memType == QNN_TENSORMEMTYPE_RAW && t.clientBuf.dataSize == sizeof(perm) &&
         t.clientBuf.data && std::memcmp(t.clientBuf.data, perm, sizeof(perm)) == 0;
}

// ELU acts on individual values, so it commutes with the permutation.
// Preserve the original ELU parameters and output tensor. Leave the old
// transpose for other consumers. HTP can remove it if it becomes unused.
Qnn_ErrorHandle_t move_elu(Qnn_GraphHandle_t graph, Qnn_OpConfig_t config) {
  auto& op = config.v1;
  auto input = op.inputTensors[0];
  input.v2.id = previous.input;
  input.v2.name = previous.name.c_str();
  input.v2.dimensions = previous.shape.data();
  const std::string name(op.name);
  const auto intermediate = name + "_nhwc";
  auto result = input;
  result.v2.id = 0;
  result.v2.name = intermediate.c_str();
  auto status = htp.tensorCreateGraphTensor(graph, &result);
  if (status != QNN_SUCCESS) return status;
  auto* output = op.outputTensors;
  op.inputTensors = &input;
  op.outputTensors = &result;
  status = htp.graphAddNode(graph, config);
  if (status != QNN_SUCCESS) return status;

  auto transpose = name + "_perm";
  uint32_t size = 3;
  uint32_t axes[3];
  std::copy_n(perm, 3, axes);
  Qnn_Param_t p = QNN_PARAM_INIT;
  p.name = "perm";
  p.paramType = QNN_PARAMTYPE_TENSOR;
  p.tensorParam = QNN_TENSOR_INIT;
  p.tensorParam.version = QNN_TENSOR_VERSION_1;
  auto& t = p.tensorParam.v1;
  t.name = transpose.c_str();
  t.type = QNN_TENSOR_TYPE_STATIC;
  t.dataType = QNN_DATATYPE_UINT_32;
  t.rank = 1;
  t.dimensions = &size;
  t.memType = QNN_TENSORMEMTYPE_RAW;
  t.clientBuf = {axes, sizeof(axes)};
  status = htp.tensorCreateGraphTensor(graph, &p.tensorParam);
  if (status != QNN_SUCCESS) return status;
  op.name = transpose.c_str();
  op.typeName = QNN_OP_TRANSPOSE;
  op.params = &p;
  op.numOfParams = 1;
  op.inputTensors = &result;
  op.outputTensors = output;
  std::fprintf(stderr, "Channel-last ELU %s\n", name.c_str());
  return htp.graphAddNode(graph, config);
}

Qnn_ErrorHandle_t add(Qnn_GraphHandle_t graph, Qnn_OpConfig_t config) {
  const bool adjacent = previous.graph == graph;
  previous.graph = nullptr;
  if (graph == step && config.version == QNN_OPCONFIG_VERSION_1) {
    const auto& op = config.v1;
    if (op.numOfInputs == 1 && op.numOfOutputs == 1 && !std::strcmp(op.packageName, "qti.aisw") &&
        feature(op.inputTensors[0]) && feature(op.outputTensors[0])) {
      const auto& x = op.inputTensors[0].v2;
      if (adjacent && x.id == previous.output && elu(op)) return move_elu(graph, config);
      if (swaps_channels(op)) {
        previous.graph = graph;
        previous.input = x.id;
        previous.output = op.outputTensors[0].v2.id;
        previous.name = x.name;
        std::copy_n(x.dimensions, 3, previous.shape.begin());
      }
    }
  }
  return htp.graphAddNode(graph, config);
}
}  // namespace

extern "C" Qnn_ErrorHandle_t QnnInterface_getProviders(const QnnInterface_t*** list, uint32_t* n) {
  static auto lib = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
  if (!lib) return QNN_COMMON_ERROR_NOT_SUPPORTED;
  auto get = reinterpret_cast<decltype(&QnnInterface_getProviders)>(dlsym(lib, "QnnInterface_getProviders"));
  if (!get) return QNN_COMMON_ERROR_NOT_SUPPORTED;
  const QnnInterface_t** providers = nullptr;
  auto status = get(&providers, n);
  if (status != QNN_SUCCESS) return status;
  if (*n != 1 || providers[0]->apiVersion.coreApiVersion.major != QNN_API_VERSION_MAJOR ||
      providers[0]->apiVersion.coreApiVersion.minor < QNN_API_VERSION_MINOR)
    return QNN_COMMON_ERROR_NOT_SUPPORTED;
  static QnnInterface_t provider = *providers[0];
  htp = providers[0]->QNN_INTERFACE_VER_NAME;
  provider.QNN_INTERFACE_VER_NAME.graphCreate = create;
  provider.QNN_INTERFACE_VER_NAME.graphAddNode = add;
  static const QnnInterface_t* result[] = {&provider};
  *list = result;
  return QNN_SUCCESS;
}
