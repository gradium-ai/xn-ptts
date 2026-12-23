// Exercise the composition adapter with a recording backend, without a DSP.
#include <cassert>
#include "elu.cpp"

int main() {
  int token;
  auto graph = reinterpret_cast<Qnn_GraphHandle_t>(&token);
  step = graph;
  htp.tensorCreateGraphTensor = [](Qnn_GraphHandle_t, Qnn_Tensor_t* t) -> Qnn_ErrorHandle_t {
    if (t->version == QNN_TENSOR_VERSION_2) t->v2.id = 4;
    return QNN_SUCCESS;
  };
  static int calls = 0;
  htp.graphAddNode = [](Qnn_GraphHandle_t, Qnn_OpConfig_t config) -> Qnn_ErrorHandle_t {
    auto& op = config.v1;
    auto& x = op.inputTensors[0].v2;
    auto& y = op.outputTensors[0].v2;
    ++calls;
    if (calls == 2) {
      assert(elu(op) && x.id == 1 && y.id == 4);
      assert(x.dimensions[2] == 64 && y.dimensions[2] == 64);
    } else if (calls == 3) {
      assert(!std::strcmp(op.typeName, QNN_OP_TRANSPOSE) && x.id == 4 && y.id == 3);
      assert(!std::memcmp(op.params[0].tensorParam.v1.clientBuf.data, perm, sizeof(perm)));
    } else if (calls > 3 && elu(op)) {
      assert(x.id == 2 && y.id == 3);
    }
    return QNN_SUCCESS;
  };
  uint32_t cl[] = {1, 12, 64}, cf[] = {1, 64, 12}, axes[] = {0, 2, 1};
  Qnn_Tensor_t x = QNN_TENSOR_INIT;
  x.version = QNN_TENSOR_VERSION_2;
  x.v2 = QNN_TENSOR_V2_INIT;
  x.v2.id = 1;
  x.v2.name = "x";
  x.v2.type = QNN_TENSOR_TYPE_NATIVE;
  x.v2.dataType = QNN_DATATYPE_FLOAT_32;
  x.v2.rank = 3;
  x.v2.dimensions = cl;
  auto y = x;
  y.v2.id = 2;
  y.v2.dimensions = cf;
  auto z = y;
  z.v2.id = 3;
  Qnn_Param_t p = QNN_PARAM_INIT;
  p.paramType = QNN_PARAMTYPE_TENSOR;
  p.name = "perm";
  p.tensorParam = x;
  p.tensorParam.v2.type = QNN_TENSOR_TYPE_STATIC;
  p.tensorParam.v2.dataType = QNN_DATATYPE_UINT_32;
  p.tensorParam.v2.memType = QNN_TENSORMEMTYPE_RAW;
  p.tensorParam.v2.clientBuf = {axes, sizeof(axes)};
  Qnn_OpConfig_t tr = QNN_OPCONFIG_INIT;
  tr.v1 = {"transpose", "qti.aisw", QNN_OP_TRANSPOSE, 1, &p, 1, &x, 1, &y};
  Qnn_Param_t a = QNN_PARAM_INIT;
  a.name = "operation";
  a.paramType = QNN_PARAMTYPE_SCALAR;
  a.scalarParam.dataType = QNN_DATATYPE_UINT_32;
  a.scalarParam.uint32Value = QNN_OP_ELEMENT_WISE_NEURON_OPERATION_ELU;
  auto act = tr;
  act.v1 = {"activation", "qti.aisw", QNN_OP_ELEMENT_WISE_NEURON, 1, &a, 1, &y, 1, &z};
  auto compose = [&] {
    assert(add(graph, tr) == QNN_SUCCESS);
    assert(add(graph, act) == QNN_SUCCESS);
  };
  compose();
  assert(calls == 3);
  axes[1] = 1;
  axes[2] = 2;
  compose();
  std::swap(axes[1], axes[2]);
  step = nullptr;
  compose();
  assert(calls == 7);
}
