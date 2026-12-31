/*
Step 1: GPU Device Memory & The RAII DeviceBuffer<T>
Target File to Create: 1_learning/include/memory/device_buffer.hpp
Topic: Host Memory (RAM) vs. Device Memory (VRAM) + RAII Memory Safety.
1. The Core Concept: "Host" vs. "Device"
Host = CPU & System RAM: Standard memory where your C++ program runs.
Device = GPU & VRAM: Dedicated high-bandwidth memory (e.g., 6 GB GDDR6) soldered
on your graphics card.

CAUTION

The Golden Rule for Beginners:
A pointer returned by cudaMalloc points to VRAM on the GPU.
The CPU CANNOT read or write to it directly. If your CPU code executes *gpu_ptr
= 5;, your program crashes instantly with a Segmentation Fault because that
memory address only exists inside the GPU's memory controller.

2. Why We Need RAII (Resource Acquisition Is Initialization)

In raw C, you allocate and free manually:

cpp
float* d_ptr;
cudaMalloc(&d_ptr, 1000 * sizeof(float));
// ... if an error or early return happens here, cudaFree is skipped -> GPU
MEMORY LEAK! cudaFree(d_ptr);

In modern C++ RAII:

Constructor: Allocates GPU memory when the object is created.
Destructor: Automatically calls cudaFree when the object leaves its { } scope.
Zero memory leaks! Delete Copy Constructor: Prevents two objects from pointing
to the same VRAM and crashing from a "double-free". Move Constructor: Allows
transferring ownership safely.

3. Key Variables in the Class
T* data_: The raw GPU device pointer returned by cudaMalloc.
size_t count_: Number of elements (e.g., 1920×1080×31920×1080×3 floats).
size_t capacity_bytes_: Total allocated size in bytes (count x sizeof(T)).

*/

#pragma once

#include "../common/error_handling.hpp"
#include <cstddef>        // for size_t
#include <cuda_runtime.h> // for cudaMalloc, cudaFree, cudaMemcpy
#include <utility>

namespace edge_ai::memory {
/**
 * @brief RAII wrapper managing GPU Device Memory (VRAM).
 */
template <typename T> class DeviceBuffer {
public:
  explicit DeviceBuffer(size_t count = 0)
      : data_(nullptr), count_(count), capacity_bytes_(count * sizeof(T)) {
    if (count_ > 0) {
      CUDA_CHECK(
          cudaMalloc(reinterpret_cast<void **>(&data_), capacity_bytes_));
    }
  }

  ~DeviceBuffer() { reset(); }

  // disable copy semantics to prevent double-free crashes
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;

  // move constructor: transfers ownership of gpu pointer
  DeviceBuffer(DeviceBuffer &&other) noexcept
      : data_(other.data_), count_(other.count_),
        capacity_bytes_(other.capacity_bytes_) {
    other.data_ = nullptr;
    other.count_ = 0;
    other.capacity_bytes_ = 0;
  }

  // move assignment operator
  DeviceBuffer &operator=(DeviceBuffer &&other) noexcept {
    if (this != &other) {
      reset();
      data_ = other.data_;
      count_ = other.count_;
      capacity_bytes_ = other.capacity_bytes_;
      other.data_ = nullptr;
      other.count_ = 0;
      other.capacity_bytes_ = 0;
    }
    return *this;
  }

  void resize(size_t new_count) {
    if (new_count*sizeof(T) > capacity_bytes_) {
      reset();
      count_ = new_count;
      capacity_bytes_ = count_ * sizeof(T);
      CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&data_),capacity_bytes_));
    } else {
      count_ = new_count;
    }
  }

  void reset() noexcept {
    if (data_) {
      cudaFree(data_);
      data_ = nullptr;
    }
    count_ = 0;
    capacity_bytes_ = 0;
  }

  [[nodiscard]] T* get() const noexcept {return data_;}
  [[nodiscard]] size_t size() const noexcept { return count_; }
  [[nodiscard]] size_t size_bytes() const noexcept { return count_ * sizeof(T); }


private:
  T* data_{nullptr};
  size_t count_{0};
  size_t capacity_bytes_{0};

};

} // namespace edge_ai::memory
