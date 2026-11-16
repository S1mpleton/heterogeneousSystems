#pragma once

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <work1/entities/kinds.hpp>
#include <work1/entities/vector_view.cuh>

namespace hsys::work5::core::kernels {

using work1::core::AtomK;
using work1::core::VectorView;

constexpr unsigned int br_block_size = 256;
constexpr unsigned int warp_size = 32;
constexpr unsigned int max_warps_per_block = 32;  // Up to 1024 threads per block

template <AtomK AtomT>
__device__ inline AtomT warp_reduce_sum(AtomT val) {
  constexpr unsigned int mask = 0xffffffff;
  for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(mask, val, offset);
  }
  return val;
}

template <AtomK AtomT>
__global__ void kernel_vecred_br(VectorView<AtomT> input, AtomT* result) {
  __shared__ AtomT warp_sums[max_warps_per_block];

  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid % warp_size;
  const unsigned int warp_id = tid / warp_size;
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;

  AtomT thread_sum = AtomT{0};
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < input.size();
       i += stride) {
    thread_sum += input[i];
  }

  // 1. Warp-level reduction via register shuffle (__shfl_down_sync)
  const AtomT warp_sum = warp_reduce_sum(thread_sum);

  // 2. Thread 0 of each warp stores partial warp sum in Shared Memory
  if (lane == 0) {
    warp_sums[warp_id] = warp_sum;
  }
  __syncthreads();

  // 3. First warp (warp 0) reads partial sums and performs final block reduction
  if (warp_id == 0) {
    const unsigned int num_warps = blockDim.x / warp_size;
    AtomT block_sum = (lane < num_warps) ? warp_sums[lane] : AtomT{0};
    block_sum = warp_reduce_sum(block_sum);

    if (lane == 0) {
      atomicAdd(result, block_sum);
    }
  }
}

}  // namespace hsys::work5::core::kernels
