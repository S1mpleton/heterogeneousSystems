#pragma once

#include <cstddef>
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>

#include <work1/entities/data.hpp>
#include <work1/entities/kinds.hpp>
#include <work1/entities/vector.hpp>
#include <work1/entities/vector_view.cuh>
#include <work1/utils/cuda_check.hpp>

#include "../kernels/kernel_vecred_br.cuh"
#include "../kernels/kernel_vecred_nobr.cuh"

namespace hsys::work5::core {

using work1::core::AtomK;
using work1::core::Data;
using work1::core::Vector;
using work1::core::VectorView;

enum class Strategy { NoBroadcast, Broadcast };

inline unsigned int calculate_reduction_grid_size(std::size_t n, unsigned int block_size = 256) {
  if (n == 0) return 1;
  const std::size_t needed = (n + block_size - 1) / block_size;
  return static_cast<unsigned int>(std::min<std::size_t>(needed, 1024));
}

template <AtomK AtomT>
void launch_vector_reduce_nobr(VectorView<AtomT> view, AtomT* d_result, cudaStream_t stream = nullptr) {
  if (view.size() == 0) return;

  constexpr unsigned int block_size = kernels::nobr_block_size;
  const unsigned int grid_size = calculate_reduction_grid_size(view.size(), block_size);

  kernels::kernel_vecred_nobr<<<grid_size, block_size, 0, stream>>>(view, d_result);
  work1::core::utils::cuda_check(cudaGetLastError());
}

template <AtomK AtomT>
void launch_vector_reduce_br(VectorView<AtomT> view, AtomT* d_result, cudaStream_t stream = nullptr) {
  if (view.size() == 0) return;

  constexpr unsigned int block_size = kernels::br_block_size;
  const unsigned int grid_size = calculate_reduction_grid_size(view.size(), block_size);

  kernels::kernel_vecred_br<<<grid_size, block_size, 0, stream>>>(view, d_result);
  work1::core::utils::cuda_check(cudaGetLastError());
}

template <AtomK AtomT>
AtomT vector_reduce_nobr(const Vector<AtomT>& vec) {
  if (vec.size() == 0) {
    return AtomT{0};
  }

  Data<AtomT> d_result(1);
  work1::core::utils::cuda_check(cudaMemset(d_result.data(), 0, sizeof(AtomT)));

  launch_vector_reduce_nobr(vec.view(), d_result.data());
  work1::core::utils::cuda_check(cudaDeviceSynchronize());

  AtomT host_result = AtomT{0};
  d_result.copy_to_host(&host_result);
  return host_result;
}

template <AtomK AtomT>
AtomT vector_reduce_br(const Vector<AtomT>& vec) {
  if (vec.size() == 0) {
    return AtomT{0};
  }

  Data<AtomT> d_result(1);
  work1::core::utils::cuda_check(cudaMemset(d_result.data(), 0, sizeof(AtomT)));

  launch_vector_reduce_br(vec.view(), d_result.data());
  work1::core::utils::cuda_check(cudaDeviceSynchronize());

  AtomT host_result = AtomT{0};
  d_result.copy_to_host(&host_result);
  return host_result;
}

template <AtomK AtomT>
AtomT vector_reduce(const Vector<AtomT>& vec, Strategy strategy = Strategy::Broadcast) {
  if (strategy == Strategy::NoBroadcast) {
    return vector_reduce_nobr(vec);
  }
  return vector_reduce_br(vec);
}

}  // namespace hsys::work5::core
