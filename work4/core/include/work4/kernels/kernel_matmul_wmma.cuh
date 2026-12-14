#pragma once

#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <mma.h>

#include <work1/entities/kinds.hpp>
#include <work2/entities/matrix_view.cuh>

namespace hsys::work4::core::kernels {

using namespace nvcuda;

constexpr int wmma_m = 16;
constexpr int wmma_n = 16;
constexpr int wmma_k = 16;
constexpr int wmma_warps_per_block = 4;

template <work1::core::AtomK AtomT>
__global__ void kernel_matmul_wmma(work2::core::MatrixView<AtomT> lhs,
    work2::core::MatrixView<AtomT> rhs,
    work2::core::MatrixView<AtomT> result) {
  const std::size_t warp_x
      = (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) / warpSize;
  const std::size_t warp_y
      = (static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y);

  const std::size_t i = warp_y * wmma_m;
  const std::size_t j = warp_x * wmma_n;

  if (i >= result.nrows() || j >= result.ncols()) {
    return;
  }

  wmma::fragment<wmma::matrix_a, wmma_m, wmma_n, wmma_k, half, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, wmma_m, wmma_n, wmma_k, half, wmma::row_major> b_frag;
  wmma::fragment<wmma::accumulator, wmma_m, wmma_n, wmma_k, float> c_frag;

  wmma::fill_fragment(c_frag, 0.0f);

  const std::size_t k_len = lhs.ncols();

  for (std::size_t v = 0; v < k_len; v += wmma_k) {
    wmma::load_matrix_sync(a_frag, &lhs(i, v), lhs.ncols());
    wmma::load_matrix_sync(b_frag, &rhs(v, j), rhs.ncols());
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
  }

  // One aligned FP32 tile per warp; round to FP16 only once at the end.
  __shared__ __align__(32) float tiles[wmma_warps_per_block][wmma_m * wmma_n];
  float* tile = tiles[threadIdx.y];
  wmma::store_matrix_sync(tile, c_frag, wmma_n, wmma::mem_row_major);
  __syncwarp();
  for (unsigned int p = threadIdx.x; p < wmma_m * wmma_n; p += warpSize) {
    result(i + p / wmma_n, j + p % wmma_n) = __float2half_rn(tile[p]);
  }
}

}  // namespace hsys::work4::core::kernels
