#pragma once 

#include "../common/error_handling.hpp"
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <driver_types.h>

namespace edge_ai::memory {

template <typename T> 
class UnifiedZeroCopyBuffer {
public:
    explicit UnifiedZeroCopyBuffer(size_t count = 0)
        : host_ptr_(nullptr), dev_ptr_(nullptr), count_(count) {
            if (count > 0) {
                unsigned int flags = cudaHostAllocMapped | cudaHostAllocPortable;
                CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&host_ptr_), count * sizeof(T),flags));
                CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dev_ptr_),host_ptr_,0));

            }
        }

    ~UnifiedZeroCopyBuffer(){
        if (host_ptr_) {
            cudaFreeHost(host_ptr_);
            host_ptr_ = nullptr;
            dev_ptr_ = nullptr;
        }
    }

    UnifiedZeroCopyBuffer(const UnifiedZeroCopyBuffer&) = delete;
    UnifiedZeroCopyBuffer& operator = (const UnifiedZeroCopyBuffer&) = delete;

    UnifiedZeroCopyBuffer(UnifiedZeroCopyBuffer&& other) noexcept
        : host_ptr_(other.host_ptr_), dev_ptr_(other.dev_ptr_), count_(other.count_) {
            other.host_ptr_ = nullptr;
            other.dev_ptr_ = nullptr;
            other.count_ = 0;
        }
    
    [[nodiscard]] T* host_ptr() const noexcept {return host_ptr_;}
    [[nodiscard]] T* device_ptr() const noexcept {return dev_ptr_;}
    [[nodiscard]] size_t size() const noexcept {return count_;}
    [[nodiscard]] size_t size_bytes() const noexcept {return count_ * sizeof(T);}

private:
    T* host_ptr_{nullptr};
    T* dev_ptr_{nullptr};
    size_t count_{0};
    };
}
