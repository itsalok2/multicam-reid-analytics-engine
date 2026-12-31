/*
INT8 shrinks weights/activations from 32-bit float to 8-bit integers.
To preserve accuracy, TensorRT runs real representative frames through the
network and uses KL-divergence (IInt8EntropyCalibrator2) to pick per-layer
clipping scales, caching the result to disk so calibration only runs once.
*/

#pragma  once 

#include "common/error_handling.hpp"
#include "memory/device_buffer.hpp"
#include "preprocess/cuda_preprocess.cuh"
#include <exception>
#include <NvInfer.h>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace edge_ai::engine {

#if NV_TENSORRT_MAJOR < 11

template <typename BaseCalibrator>
class Int8Calibrator : public BaseCalibrator {
public:
    Int8Calibrator(int batch_size, int width, int height, int channels,
                            const std::vector<std::string> &image_paths,
                            const std::string &cache_file_path, bool read_cache = true):
        batch_size_(batch_size), width_(width), height_(height),channels_(channels), image_paths_(image_paths),
        cache_file_path_(cache_file_path), read_cache_(read_cache), current_batch_index_(0) {

    single_image_volume_ = static_cast<size_t>(channels) * height * width;
    batch_volume_ = static_cast<size_t>(batch_size) * single_image_volume_;
    batch_bytes_ = batch_volume_ * sizeof(float);

    CUDA_CHECK(cudaMalloc(&device_input_buffer_, batch_bytes_));
    }

    ~Int8Calibrator() override {
        if (device_input_buffer_) {
            cudaFree(device_input_buffer_);
            device_input_buffer_ = nullptr;
        }
    }

    // Non-copyable & non-movable: owns a raw cudaMalloc pointer
    Int8Calibrator(const Int8Calibrator &) = delete;
    Int8Calibrator &operator=(const Int8Calibrator &) = delete;
    Int8Calibrator(Int8Calibrator &&) = delete;
    Int8Calibrator &operator=(Int8Calibrator &&) = delete;

    int getBatchSize() const noexcept override {return batch_size_;}

    bool getBatch(void *bindings[], const char *names[], int nbBindings) noexcept override {
        (void)names;
        (void)nbBindings;

        if (!bindings || nbBindings < 1) { 
                std::cerr << "[Calib!] Invalid bindings array (nbBindings=" << nbBindings << ")\n";
                return false; 
            } 
            /* why above line: 
            bindings == nullptr: 
            There is no array at all. Writing bindings[0] crashes the program with a segmentation fault.
            nbBindings < 1 (for example, 0): 
            The array exists, but has zero slots. Writing bindings[0] overwrites unrelated memory right past the end of the array.

            Notice why try { ... } catch (...) won't save you here: C++ exceptions do not catch null-pointer crashes or 
            out-of-bounds writes. Those are OS-level memory errors that kill the process immediately.
            */

        if(current_batch_index_ + batch_size_ > static_cast<int>(image_paths_.size())) {
            return false;  // Calibration dataset exhausted
        }

        try {
            float *dst_base = static_cast<float *>(device_input_buffer_);

            for (int b = 0; b < batch_size_; ++b) {
                const std::string &path = image_paths_[current_batch_index_ + b];
                std::ifstream in(path, std::ios::binary);
                if (!in.is_open()) {
                    std::cerr << "[Calib!] Cannot open calibration file: " << path << "\n";
                    return false;
                }

                // Read 8-byte header: [int32_t width][int32_t height]
                int32_t img_w = 0, img_h = 0;
                in.read(reinterpret_cast<char *>(&img_w), sizeof(int32_t));
                in.read(reinterpret_cast<char *>(&img_h), sizeof(int32_t));
                if (!in || img_w <= 0 || img_h <= 0) {
                    std::cerr << "[Calib!] Corrupt header in: " << path << "\n";
                    return false;
                }

                const size_t raw_bytes = static_cast<size_t>(img_w) * static_cast<size_t>(img_h) * 3;
                raw_host_buffer_.resize(raw_bytes);
                in.read(reinterpret_cast<char *>(raw_host_buffer_.data()),static_cast<std::streamsize>(raw_bytes));
                if (!in) {
                    std::cerr << "[Calib!] Truncated pixel payload in: " << path << "\n";
                    return false;
                }

                // Upload raw BGR to GPU and run the EXACT same fused CUDA kernel as runtime
                d_raw_buffer_.resize(raw_bytes);
                if (cudaMemcpy(d_raw_buffer_.get(), raw_host_buffer_.data(), raw_bytes,cudaMemcpyHostToDevice) != cudaSuccess) {
                    return false;
                }

                preprocess::AffineMatrix mat;
                mat.compute_letterbox(img_w, img_h, width_, height_);
                preprocess::NormParams norm;

                preprocess::launch_fused_preprocess_kernel(
                    d_raw_buffer_.get(), img_w, img_h, 
                    dst_base + static_cast<size_t>(b) * single_image_volume_,
                    width_, height_, mat, norm, nullptr);
                
                // Better inside the loop, immediately after launch_fused_preprocess_kernel(...):
                const cudaError_t launch_err = cudaGetLastError();
                if(launch_err != cudaSuccess) {
                    std::cerr << "[Calib!] Kernel launch failed for " << path
                              << ": " << cudaGetErrorString(launch_err) << "\n";
                    return false;
                }
            }
            // After the loop finishes, wait for the GPU and always read/clear the error slot:
            const cudaError_t sync_err = cudaDeviceSynchronize();
            const cudaError_t last_err = cudaGetLastError();  // Always executes; never short-circuited
            if (sync_err != cudaSuccess || last_err != cudaSuccess) {
                const cudaError_t err = (sync_err != cudaSuccess) ? sync_err : last_err;
                std::cerr << "[Calib!] CUDA failure: " << cudaGetErrorString(err) << "\n";
                return false;
            }

            
            /*why the bellow line(125) is a trap: 

            In C++, the logical OR operator (A || B) follows short-circuit evaluation: 
            if A is already true, C++ never executes B because true || anything is guaranteed to be true.
            
            If cudaDeviceSynchronize() succeeds (false): 
                C++ moves on to the right side and calls cudaGetLastError(). 
                A launch error (like bad block dimensions) gets caught and cleared.
            If cudaDeviceSynchronize() fails (true): 
                C++ immediately jumps to return false; and skips cudaGetLastError() completely. 
                Any unconsumed error sitting in the thread's last-error slot stays stuck there until a later, 
                completely unrelated CUDA call runs and surfaces it—making debugging misleading.*/

//          if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {return false;}

            bindings[0] = device_input_buffer_;
            current_batch_index_ += batch_size_;

            if(current_batch_index_ % 25 == 0 ||
                current_batch_index_ >= static_cast<int>(image_paths_.size())) {
                    std::cout << "[Calib] Processed " << current_batch_index_ << " / "
                              << image_paths_.size() << " real frames\n";
                }
            return true;
        } catch (const std::exception &e) {
            std::cerr << "[Calib!] Exception in getBatch: " << e.what() << "\n";
            return false;
        } catch (...){
            return false;
        }
        

    }

    const void *readCalibrationCache(size_t &length) noexcept override {
        calibration_cache_.clear();
        length = 0;

        if (!read_cache_) {
            std::cout << "[Calib] Cache reading disabled -> running fresh calibration on "
                      << image_paths_.size() << " images...\n";
            return nullptr;
        }

        try {
            std::ifstream input(cache_file_path_, std::ios::binary | std::ios::ate);
            if (input.is_open()) {
                const std::streampos end_pos = input.tellg();
                if (end_pos > 0) {
                    const auto size = static_cast<size_t>(end_pos);
                    input.seekg(0, std::ios::beg);
                    calibration_cache_.resize(size);
                    input.read(calibration_cache_.data(),
                               static_cast<std::streamsize>(size));
                    if (input) {
                        length = calibration_cache_.size();
                        std::cout << "[Calib] Loaded existing calibration cache: "
                                  << cache_file_path_ << " (" << length << " bytes)\n";
                        return calibration_cache_.data();
                    }
                    calibration_cache_.clear();
                    std::cerr << "[Calib!] Failed to read full calibration cache: "
                              << cache_file_path_ << "\n";
                }
            }
        } catch (...) {
            calibration_cache_.clear();
        }
        std::cout << "[Calib] No valid cache found -> running fresh calibration on "
                  << image_paths_.size() << " images...\n";
        return nullptr;
    }

    void writeCalibrationCache(const void *ptr, size_t length) noexcept override {
        if (!ptr || length == 0) {
            std::cerr << "[Calib!] Skipping empty calibration cache write: "
                      << cache_file_path_ << "\n";
            return;
        }
        try {
            std::ofstream output(cache_file_path_, std::ios::binary);
            if (output.is_open()) {
                output.write(reinterpret_cast<const char *>(ptr),
                             static_cast<std::streamsize>(length));
                output.flush();
                if (output) {
                    std::cout << "[Calib] Saved calibration cache to: " << cache_file_path_
                              << " (" << length << " bytes)\n";
                } else {
                    std::cerr << "[Calib!] Failed to write calibration cache: "
                              << cache_file_path_ << "\n";
                }
            } else {
                std::cerr << "[Calib!] Cannot open calibration cache for writing: "
                          << cache_file_path_ << "\n";
            }
        } catch (...) {
            std::cerr << "[Calib!] Exception while writing calibration cache: "
                      << cache_file_path_ << "\n";
        }
    }

private:
    int batch_size_, width_, height_, channels_;
    size_t single_image_volume_, batch_volume_, batch_bytes_;
    std::vector<std::string> image_paths_;
    std::string cache_file_path_;
    bool read_cache_;
    int current_batch_index_;

    void *device_input_buffer_{nullptr};
    std::vector<uint8_t> raw_host_buffer_;
    memory::DeviceBuffer<uint8_t> d_raw_buffer_;
    std::vector<char> calibration_cache_;
};

using Int8EntropyCalibrator2 = Int8Calibrator<nvinfer1::IInt8EntropyCalibrator2>;
using Int8MinMaxCalibrator = Int8Calibrator<nvinfer1::IInt8MinMaxCalibrator>;
#endif // NV_TENSORRT_MAJOR < 11

} // namespace edge_ai::engine