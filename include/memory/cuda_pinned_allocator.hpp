#pragma once

#include <cstddef>
#include <cuda_runtime.h>
#include <driver_types.h>
#include <limits>
#include <new>
#include <utility>

namespace edge_ai::memory {

/**
 * @brief STL-compatible allocator that allocates page-locked (pinned) host
 * memory.
 */
template <typename T> 
class CudaPinnedAllocator {

public:
  using value_type = T;
  using pointer = T *;
  using const_pointer = const T *;
  using reference = T &;
  using const_reference = const T &;
  using size_type = std::size_t;
  using difference_type = std::ptrdiff_t;

  template <typename U> struct rebind {
    using other = CudaPinnedAllocator<U>;
  };

  CudaPinnedAllocator() noexcept = default;
  ~CudaPinnedAllocator() noexcept = default;

  template <typename U>
  CudaPinnedAllocator(const CudaPinnedAllocator<U> &) noexcept {}

  [[nodiscard]] pointer allocate(size_type n) {
    if (n == 0)
      return nullptr;
    if (n > std::numeric_limits<size_type>::max() / sizeof(T)) {
      throw std::bad_array_new_length();
    }

    void *ptr = nullptr;
    cudaError_t status = cudaMallocHost(&ptr, n * sizeof(T));
    if (status != cudaSuccess) {
      throw std::bad_alloc();
    }
    return static_cast<pointer>(ptr);
  }

  void deallocate(pointer p, size_type) noexcept {
    if (p) {
      cudaFreeHost(p);
    }
  }

  template <typename U, typename... Args>
  void construct(U *p, Args &&...args) {
    ::new (static_cast<void *>(p)) U(std::forward<Args>(args)...);
  }

  template <typename U> void destroy(U *p) noexcept { p->~U(); }
};

template <typename T, typename U>
bool operator==(const CudaPinnedAllocator<T>&, const CudaPinnedAllocator<U>&)
noexcept {
    return true;
}

template <typename T, typename U>
bool operator!=(const CudaPinnedAllocator<T>&, const CudaPinnedAllocator<U>&)
noexcept {
    return false;
}

} // namespace edge_ai::memory