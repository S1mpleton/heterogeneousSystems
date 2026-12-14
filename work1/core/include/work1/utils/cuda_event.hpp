#pragma once

#include <cuda_runtime.h>
#include "cuda_check.hpp"

namespace hsys::work1::core::utils {

class CudaEvent {
 public:
  CudaEvent() { cuda_check(cudaEventCreate(&event_)); }
  ~CudaEvent() { if (event_) cudaEventDestroy(event_); }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
  cudaEvent_t get() const noexcept { return event_; }
 private:
  cudaEvent_t event_{};
};

}  // namespace hsys::work1::core::utils
