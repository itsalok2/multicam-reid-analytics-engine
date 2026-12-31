#include "engine/trt_engine.hpp"
#include "NvInfer.h"
#include "NvInferRuntime.h"
#include "NvInferRuntimeBase.h"
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <ios>
#include <iostream>
#include <memory>
#include <string>

namespace edge_ai::engine {

static size_t get_element_size(nvinfer1::DataType dtype) {
  switch (dtype) {
  case nvinfer1::DataType::kFLOAT:
    return 4;
  case nvinfer1::DataType::kHALF:
    return 2;
  case nvinfer1::DataType::kINT8:
    return 1;
  case nvinfer1::DataType::kINT32:
    return 4;
  case nvinfer1::DataType::kBOOL:
    return 1;
  default:
    return 4;
  }
}

static size_t calculate_volume(const nvinfer1::Dims &dims) {
  size_t vol = 1;
  for (int i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] > 0)
      vol *= dims.d[i];
  }
  return vol;
}

#if NV_TENSORRT_MAJOR < 11

static bool is_floating_tensor(const nvinfer1::ITensor* t) {
  if (!t) return false;
  auto dt = t->getType();
  return dt == nvinfer1::DataType::kFLOAT || dt == nvinfer1::DataType::kHALF;
}

static bool is_surgery_post_layer(const std::string& name) {
  static const char* const kPrefixes[] = {
    "yolo_output_transpose",
        "slice_boxes_node",
        "slice_scores_node",
        "split_cxcywh",
        "mul_half_",
        "sub_x1",
        "sub_y1",
        "add_x2",
        "add_y2",
        "concat_x1y1x2y2"
  };
  for (const char* prefix : kPrefixes) {
    if (name.find(prefix) != std::string::npos) return true;
  }
  return false;
}

static void apply_int8_mixed_precesion(nvinfer1::INetworkDefinition& network,
                                       nvinfer1::IBuilderConfig& builder_config) {
    // Prefer (not Obey) so INT32/shape/constant utility layers never abort the build
    builder_config.setFlag(nvinfer1::BuilderFlag::kPREFER_PRECISION_CONSTRAINTS);

    // Override the broken 0.4500 gray-bar calibration cap on the model input
    if (network.getNbInputs() > 0 && is_floating_tensor(network.getInput(0))) {
      network.getInput(0) -> setDynamicRange(0.0f, 1.0f);
    }
  
    int fp32_pinned = 0;
    int int8_eligible = 0;

    for (int32_t i = 0; i < network.getNbLayers(); ++i) {
      nvinfer1::ILayer* layer = network.getLayer(i);
      const auto type = layer->getType();

      // Skip non-compute / integer / plugin layers
      if (type == nvinfer1::LayerType::kCONSTANT||
          type == nvinfer1::LayerType::kSHAPE ||
          type == nvinfer1::LayerType::kFILL ||
          type == nvinfer1::LayerType::kCAST ||
          type == nvinfer1::LayerType::kASSERTION ||
          type == nvinfer1::LayerType::kPLUGIN_V2 ||
          type == nvinfer1::LayerType::kPLUGIN_V3) {
          continue;
    }

    // Only constrain layers that produce at least one floating-point tensor
    bool has_float_out = false;
    for(int32_t j = 0; j < layer->getNbOutputs(); ++j) {
      if (is_floating_tensor((layer->getOutput(j)))) {
        has_float_out = true;
        break;
      }
    }
    if (!has_float_out) continue;

    const std::string name = layer->getName() ? layer->getName() : "";
    //                       <-- condition ->   <-- if true -->   <-if false->
    bool pin_fp32 = (name.find("/model.0/") != std::string::npos) ||
                    (name.find("/model.1/") != std::string::npos) ||
                    (name.find("/model.2/") != std::string::npos) ||
                    (name.find("/model.22/") != std::string::npos) ||
                    is_surgery_post_layer(name);

    // Only force output type on FP32 decode/surgery nodes.
    // Forcing setOutputType(kHALF) on fused Conv+SiLU makes TRT 10
    // reject FP16 tactics and silently fall back to INT8.
    if (pin_fp32) {
      layer->setPrecision(nvinfer1::DataType::kFLOAT);
      for (int32_t j = 0; j < layer->getNbOutputs(); ++j) {
        if (is_floating_tensor(layer->getOutput(j))) {
          layer->setOutputType(j, nvinfer1::DataType::kFLOAT);
        }
      }
      ++fp32_pinned;
    } else {
      ++int8_eligible;
    }
  }

  std::cout << "[*] Mixed-Precision INT8 constraints applied:\n"
              << "    FP32 pinned (head decode + NMS) : " << fp32_pinned << " layers\n"
              << "    INT8 eligible (backbone + neck) : " << int8_eligible << " layers\n";
  }
#endif

TensorRTEngine::TensorRTEngine(nvinfer1::ILogger::Severity min_log_severity)
    : logger_(min_log_severity) {}

TensorRTEngine::~TensorRTEngine() = default;

// Note: If your ONNX model was already trained with quantization baked
// in—called "\n"
//              QAT—TensorRT doesn't need sample images to measure anything, so
//              calibrator isn't needed.
#if NV_TENSORRT_MAJOR < 11
bool TensorRTEngine::build_engine_from_onnx(
    const EngineBuildConfig &config, nvinfer1::IInt8Calibrator *calibrator) {
#else
bool TensorRTEngine::build_engine_from_onnx(const EngineBuildConfig &config) {
#endif
  auto builder = std::unique_ptr<nvinfer1::IBuilder>(
      nvinfer1::createInferBuilder(logger_));

#if NV_TENSORRT_MAJOR < 11
  const auto network_flags =
      1U << static_cast<uint32_t>(
          nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
#else
  const uint32_t network_flags = 0U; // TRT 11+ is always explicit-batch & strongly typed
#endif
  auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(
      builder->createNetworkV2(network_flags));
  auto parser = std::unique_ptr<nvonnxparser::IParser>(
      nvonnxparser::createParser(*network, logger_));

  if (!parser->parseFromFile(
          config.onnx_path.c_str(),
          static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
    for (int i = 0; i < parser->getNbErrors(); ++i)
      std::cerr << "parser error:" << parser->getError(i)->desc() << "\n";
    return false;
  }

  auto builder_config =
      std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
  builder_config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE,
                                     config.workspace_size_bytes);

#if NV_TENSORRT_MAJOR < 11
  if (config.enable_fp16 && builder->platformHasFastFp16())
    builder_config->setFlag(nvinfer1::BuilderFlag::kFP16);
  if (config.enable_int8 && builder->platformHasFastInt8()) {
    builder_config->setFlag(nvinfer1::BuilderFlag::kINT8);
    if (calibrator) builder_config->setInt8Calibrator(calibrator);
    apply_int8_mixed_precesion(*network, *builder_config);
  }
#else
  if (config.enable_int8) {
    std::cout << "[*] TensorRT 11+ uses strongly-typed ONNX (Q/DQ nodes) "
                 "instead of legacy INT8 calibrator.\n";
  }
#endif

  // min_d (kMIN): The smallest input shape you'll ever send (e.g., [1, 3, 640,
  // 640] = 1 image at a time). opt_d (kOPT): The most common shape you'll run
  // (e.g., [1, 3, 640, 640]). TensorRT benchmarks and picks its fastest CUDA
  // kernels specifically for this size. max_d (kMAX): The largest input shape
  // you'll ever send (e.g., [4, 3, 640, 640] = 4 images at once). TensorRT uses
  // this to allocate enough GPU memory.


  // Persistent Timing Cache: first run creates it, later rebuilds finish in ~20-30s
  const std::string timing_cache_path = "artifacts/trt_timing.cache";
  std::vector<char> timing_cache_data;
  {
    std::ifstream tc_in(timing_cache_path, std::ios::binary | std::ios::ate);
    if (tc_in.is_open()) {
      const auto sz = static_cast<size_t>(tc_in.tellg());
      if (sz > 0) {
        tc_in.seekg(0, std::ios::beg);
        timing_cache_data.resize(sz);
        tc_in.read(timing_cache_data.data(), static_cast<std::streamsize>(sz));
        std::cout << "[*] Loaded TensorRT timing cache (" << sz << " bytes)\n";
      }
    }
  }
  std::unique_ptr<nvinfer1::ITimingCache> timing_cache(
    builder_config->createTimingCache(
      timing_cache_data.empty() ? nullptr : timing_cache_data.data(),
    timing_cache_data.size()
    )
  );
  if (timing_cache) {
    builder_config->setTimingCache(*timing_cache, /*ignoreMismatch=*/false);
  }

  auto profile = builder->createOptimizationProfile();
  nvinfer1::Dims min_d{4,
                       {config.min_batch, config.input_channels,
                        config.input_height, config.input_width}};
  nvinfer1::Dims opt_d{4,
                       {config.opt_batch, config.input_channels,
                        config.input_height, config.input_width}};
  nvinfer1::Dims max_d{4,
                       {config.max_batch, config.input_channels,
                        config.input_height, config.input_width}};

  profile->setDimensions(config.input_tensor_name.c_str(),
                         nvinfer1::OptProfileSelector::kMIN, min_d);
  profile->setDimensions(config.input_tensor_name.c_str(),
                         nvinfer1::OptProfileSelector::kOPT, opt_d);
  profile->setDimensions(config.input_tensor_name.c_str(),
                         nvinfer1::OptProfileSelector::kMAX, max_d);
  builder_config->addOptimizationProfile(profile);

  std::unique_ptr<nvinfer1::IHostMemory> plan(
      builder->buildSerializedNetwork(*network, *builder_config));
  if (!plan)
    return false;

  // save updated timing cache for fast future rebuilds
  if(timing_cache) {
    std::unique_ptr<nvinfer1::IHostMemory> serialized_tc(timing_cache->serialize());
    if (serialized_tc) {
      std::ofstream tc_out(timing_cache_path, std::ios::binary);
      tc_out.write(reinterpret_cast<const char*>(serialized_tc->data()),
                   static_cast<std::streamsize>(serialized_tc->size()));
      std::cout << "[*] Saved TensorRT timing cache (" << serialized_tc->size() << " bytes)\n";
    }
  }
  std::ofstream out(config.engine_output_path, std::ios::binary);
  out.write(reinterpret_cast<const char *>(plan->data()), plan->size());
  return true;
}

bool TensorRTEngine::load_engine(const std::string &engine_path) {
  std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
  if (!file.is_open())
    return false;
  size_t size = file.tellg();
  file.seekg(0, std::ios::beg);
  std::vector<char> data(size);
  file.read(data.data(), size);

  runtime_.reset(nvinfer1::createInferRuntime(logger_));
  engine_.reset(runtime_->deserializeCudaEngine(data.data(), size));
  context_.reset(engine_->createExecutionContext());
  if (!runtime_ || !engine_ || !context_)
    return false;

  inspect_tensors();
  return true;
}

void TensorRTEngine::inspect_tensors() {
  tensors_.clear();

  for (int i = 0; i < engine_->getNbIOTensors(); i++) {
    const char *name = engine_->getIOTensorName(i);
    TensorInfo info;
    info.name = name;
    info.is_input =
        (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT);
    info.dtype = engine_->getTensorDataType(name);
    info.dims = engine_->getTensorShape(name);
    info.volume = calculate_volume(info.dims);
    info.size_bytes = info.volume * get_element_size(info.dtype);
    tensors_.push_back(info);
  }
}

const TensorInfo *
TensorRTEngine::get_tensor_info(const std::string &name) const {
  for (const auto &t : tensors_)
    if (t.name == name)
      return &t;
  return nullptr;
}

bool TensorRTEngine::set_input_dimensions(const std::string &name,
                                          const nvinfer1::Dims &dims) {
  return context_ && context_->setInputShape(name.c_str(), dims);
}

bool TensorRTEngine::set_tensor_address(const std::string &name,
                                        void *device_ptr) {
  return context_ && context_->setTensorAddress(name.c_str(), device_ptr);
}

bool TensorRTEngine::enqueue_async(cudaStream_t stream) {
  return context_ && context_->enqueueV3(stream);
}

} // namespace edge_ai::engine