#include <map>
#include <optional>
#include <stdexcept>

#include "bundle.hpp"
#include "graphon_engine.hpp"
#include "qnn_model.hpp"

namespace graphon {
namespace {

using phonon::QnnModel;

class QnnEngine : public Engine {
 public:
  QnnEngine(const std::string& backend_lib, const std::string& system_lib,
            const std::vector<std::pair<std::string, std::string>>& files)
      : model_(backend_lib, system_lib, files) {
    model_.set_performance_mode(true);
  }

  f16* tensor(const std::string& graph, const std::string& name, const Shape& shape) override {
    const phonon::Graph& g = model_.graph(graph);
    bool output = false;
    for (const auto& t : g.outputs) output |= t.name == name;
    const phonon::TensorInfo& info = output ? g.output(name) : g.input(name);
    const Qnn_DataType_t type = info.tensor.v1.dataType;
    if (info.dims != shape || (type != QNN_DATATYPE_FLOAT_16 && type != QNN_DATATYPE_FLOAT_32))
      throw std::runtime_error("the compiled " + graph + " graph's " + name + " is not what metadata.json describes");
    auto [it, added] = calls_[graph].buffers.try_emplace(name, nullptr);
    if (added) it->second = static_cast<f16*>(model_.alloc(info));
    return it->second;
  }

  void run(const std::string& graph) override {
    Call& call = calls_.at(graph);
    if (!call.prepared) {
      std::map<std::string, const void*> inputs;
      std::map<std::string, void*> outputs;
      const phonon::Graph& g = model_.graph(graph);
      for (const auto& t : g.inputs) inputs[t.name] = call.buffers.at(t.name);
      for (const auto& t : g.outputs) outputs[t.name] = call.buffers.at(t.name);
      call.prepared = model_.prepare(g, inputs, outputs);
    }
    model_.execute(*call.prepared);
  }

 private:
  struct Call {
    std::map<std::string, f16*> buffers;
    std::optional<QnnModel::PreparedCall> prepared;
  };
  QnnModel model_;
  std::map<std::string, Call> calls_;
};

}  // namespace

std::unique_ptr<Engine> make_engine(const EngineOptions& o, const nlohmann::json& metadata) {
  const std::string dir = o.bundle_dir + "/";
  std::vector<std::pair<std::string, std::string>> files;
  if (o.backend == "htp") {
    const auto& binaries = metadata.at("runtime").at("context_binaries");
    files.push_back({"", dir + phonon::select_context_binary(binaries, o.soc_model)});
  } else if (o.backend == "cpu") {
    for (const char* graph : {"encoder", "trunk"}) files.push_back({graph, dir + "cpu/" + graph + ".dlc"});
  } else {
    throw std::runtime_error("unknown backend " + o.backend);
  }
  auto lib = [&](const std::string& name) {
#ifdef _WIN32
    const std::string file = name + ".dll";
#else
    const std::string file = "lib" + name + ".so";
#endif
    return o.lib_dir.empty() ? file : o.lib_dir + "/" + file;
  };
  return std::make_unique<QnnEngine>(lib(o.backend == "htp" ? "QnnHtp" : "QnnCpu"), lib("QnnSystem"), files);
}

}  // namespace graphon
