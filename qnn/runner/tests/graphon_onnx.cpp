// The `graphon` command's graphs on ONNX Runtime, straight from export.py's ONNX files: the same
// streaming loop and fp16 buffers as on QNN, on a machine without it.
#include <onnxruntime_cxx_api.h>

#include <map>

#include "../graphon_engine.hpp"

namespace graphon {
namespace {

class OnnxEngine : public Engine {
 public:
  explicit OnnxEngine(const std::string& dir) {
    for (const char* name : {"encoder", "trunk"})
      graphs_[name].session = Ort::Session(env_, (dir + "/" + name + ".onnx").c_str(), Ort::SessionOptions());
  }

  f16* tensor(const std::string& graph, const std::string& name, const Shape& shape) override {
    size_t count = 1;
    for (uint32_t d : shape) count *= d;
    Tensor& t = graphs_.at(graph).tensors[name];
    t.host.resize(count);
    t.shape.assign(shape.begin(), shape.end());
    return t.host.data();
  }

  void run(const std::string& graph) override {
    Graph& g = graphs_.at(graph);
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<const char*> in, out;
    std::vector<Ort::Value> values;
    std::vector<Tensor*> results;
    const auto inputs = g.session.GetInputNames(), outputs = g.session.GetOutputNames();
    for (const auto& name : inputs) {
      Tensor& t = g.tensors.at(name);
      t.values.resize(t.host.size());
      phonon::f16_to_f32(t.host.data(), t.values.data(), t.host.size());
      in.push_back(name.c_str());
      values.push_back(Ort::Value::CreateTensor<float>(memory, t.values.data(), t.values.size(), t.shape.data(),
                                                       t.shape.size()));
    }
    for (const auto& name : outputs) {
      out.push_back(name.c_str());
      results.push_back(&g.tensors.at(name));
    }
    const auto run = g.session.Run(Ort::RunOptions(), in.data(), values.data(), in.size(), out.data(), out.size());
    for (size_t i = 0; i < run.size(); i++) {
      if (run[i].GetTensorTypeAndShapeInfo().GetShape() != results[i]->shape)
        throw std::runtime_error(graph + "'s " + outputs[i] + " is not the shape metadata.json gives");
      phonon::f32_to_f16(run[i].GetTensorData<float>(), results[i]->host.data(), results[i]->host.size());
    }
  }

 private:
  struct Tensor {
    std::vector<f16> host;
    std::vector<float> values;
    std::vector<int64_t> shape;
  };
  struct Graph {
    Ort::Session session{nullptr};
    std::map<std::string, Tensor> tensors;
  };
  Ort::Env env_;
  std::map<std::string, Graph> graphs_;
};

}  // namespace

std::unique_ptr<Engine> make_engine(const EngineOptions& options, const nlohmann::json&) {
  return std::make_unique<OnnxEngine>(options.bundle_dir);
}

}  // namespace graphon
