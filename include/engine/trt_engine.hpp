#pragma once
#include "engine/trt_logger.hpp"
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <memory>
#include <string>
#include <vector>

namespace edge_ai::engine {

struct EngineBuildConfig {
  std::string onnx_path;
  std::string engine_output_path;
  bool enable_fp16{true};
  bool enable_int8{false};
  size_t workspace_size_bytes{1ULL << 30}; // 1gb

  std::string input_tensor_name{"images"};
  int min_batch{1}, opt_batch{4}, max_batch{16};
  int input_channels{3}, input_height{640}, input_width{640};
};

struct TensorInfo {
  std::string name;
  bool is_input;
  nvinfer1::DataType dtype;
  nvinfer1::Dims dims;
  size_t volume;
  size_t size_bytes;
};

class TensorRTEngine {
public:
  explicit TensorRTEngine(nvinfer1::ILogger::Severity min_log_severity =
                              nvinfer1::ILogger::Severity::kINFO);
  ~TensorRTEngine();

  TensorRTEngine(const TensorRTEngine &) = delete;
  TensorRTEngine &operator=(const TensorRTEngine &) = delete;

#if NV_TENSORRT_MAJOR < 11
  bool build_engine_from_onnx(const EngineBuildConfig &config,
                              nvinfer1::IInt8Calibrator *calibrator = nullptr);
#else
  bool build_engine_from_onnx(const EngineBuildConfig &config);
#endif
  bool load_engine(const std::string &engine_path);

  bool set_input_dimensions(const std::string &tensor_name,
                            const nvinfer1::Dims &dims);
  bool set_tensor_address(const std::string &tensor_name, void *device_ptr);
  bool enqueue_async(cudaStream_t stream);

  [[nodiscard]] const std::vector<TensorInfo> &get_tensors() const {
    return tensors_;
  }
  [[nodiscard]] const TensorInfo *
  get_tensor_info(const std::string &name) const;

private:
  void inspect_tensors();

  TrtLogger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_{nullptr};
  std::unique_ptr<nvinfer1::ICudaEngine> engine_{nullptr};
  std::unique_ptr<nvinfer1::IExecutionContext> context_{nullptr};
  std::vector<TensorInfo> tensors_;
};
} // namespace edge_ai::engine