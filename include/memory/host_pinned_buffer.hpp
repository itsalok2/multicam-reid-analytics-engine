#pragma once

#include "../common/error_handling.hpp"
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>

namespace edge_ai::memory {

/**
 * @brief RAII wrapper for Pinned (Page-Locked) Host Memory allocated via
 * cudaMallocHost.
 */

template <typename T> class HostPinnedBuffer {
public:
  explicit HostPinnedBuffer(size_t count = 0)
      : data_(nullptr), count_(count), capacity_bytes_(count * sizeof(T)) {
    if (count_ > 0) {
      CUDA_CHECK(
          cudaMallocHost(reinterpret_cast<void **>(&data_), capacity_bytes_));
    }
  }
  ~HostPinnedBuffer() { reset(); }

  HostPinnedBuffer(const HostPinnedBuffer &) = delete;
  HostPinnedBuffer &operator=(const HostPinnedBuffer &) = delete;

  // move constructor
  HostPinnedBuffer(HostPinnedBuffer &&other) noexcept
      : data_(other.data_), count_(other.count_),
        capacity_bytes_(other.capacity_bytes_) {
    other.data_ = nullptr;
    other.count_ = 0;
    other.capacity_bytes_ = 0;
  }
  // move assignment
  HostPinnedBuffer &operator=(HostPinnedBuffer &&other) noexcept {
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
    if (new_count * sizeof(T) > capacity_bytes_) {
      reset();
      count_ = new_count;
      capacity_bytes_ = count_ * sizeof(T);
      CUDA_CHECK(
          cudaMallocHost(reinterpret_cast<void **>(&data_), capacity_bytes_));
    } else {
      count_ = new_count;
    }
  }

  void reset() noexcept {
    if (data_) {
      cudaFreeHost(data_);
      data_ = nullptr;
    }
    count_ = 0;
    capacity_bytes_ = 0;
  }

  [[nodiscard]] T *get() const noexcept { return data_; }
  [[nodiscard]] size_t size() const noexcept { return count_; }
  [[nodiscard]] size_t size_bytes() const noexcept {
    return count_ * sizeof(T);
  }

  // CPU can read/write pinned RAM directly like a normal array
  T &operator[](size_t idx) { return data_[idx]; }
  const T &operator[](size_t idx) const { return data_[idx]; }

private:
  T *data_;
  size_t count_;
  size_t capacity_bytes_;
};

} // namespace edge_ai::memory