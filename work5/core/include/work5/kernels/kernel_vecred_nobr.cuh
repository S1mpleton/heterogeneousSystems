#pragma once

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <work1/entities/kinds.hpp>
#include <work1/entities/vector_view.cuh>

namespace hsys::work5::core::kernels {

using work1::core::AtomK;
using work1::core::VectorView;

constexpr unsigned int nobr_block_size = 256;

template <AtomK AtomT>
__global__ void kernel_vecred_nobr(VectorView<AtomT> input, AtomT* result) {
  __shared__ AtomT sdata[nobr_block_size];

  const unsigned int tid = threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;

  AtomT thread_sum = AtomT{0};
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < input.size();
       i += stride) {
    thread_sum += input[i];
  }

  sdata[tid] = thread_sum;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }

  if (tid == 0) {
    atomicAdd(result, sdata[0]);
  }
}

}  // namespace hsys::work5::core::kernels
