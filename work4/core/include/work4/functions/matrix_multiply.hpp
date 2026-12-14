#pragma once

#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <type_traits>

#include <work1/entities/kinds.hpp>
#include <work1/utils/cuda_check.hpp>
#include <work2/entities/matrix.hpp>
#include <work3/functions/matrix_multiply.hpp>

#include "../kernels/kernel_matmul_wmma.cuh"

namespace hsys::work4::core {

using work2::core::Matrix;

enum class Strategy { Naive, SharedMemory, Wmma };

template <work1::core::AtomK AtomT>
void matrix_multiply_wmma(
    const Matrix<AtomT>& lhs, const Matrix<AtomT>& rhs, Matrix<AtomT>& result,
    bool synchronize = true) {
  static_assert(std::is_same_v<AtomT, half>, "WMMA kernel requires half precision");

  if (lhs.ncols() != rhs.nrows()) {
    throw std::invalid_argument(
        "Matrix dimensions incompatible: lhs.ncols() must be equal to rhs.nrows()");
  }

  if (result.nrows() != lhs.nrows() || result.ncols() != rhs.ncols()) {
    throw std::invalid_argument(
        "Result matrix dimensions mismatch: result must be of size lhs.nrows() x "
        "rhs.ncols()");
  }

  if (lhs.nrows() == 0 || rhs.ncols() == 0) {
    return;
  }

  // Direct WMMA loads require complete, aligned tiles.
  if (lhs.nrows() % kernels::wmma_m != 0 ||
      lhs.ncols() % kernels::wmma_k != 0 ||
      rhs.ncols() % kernels::wmma_n != 0) {
    throw std::invalid_argument("WMMA matrix dimensions must be multiples of 16");
  }

  constexpr unsigned int warp_count_y = kernels::wmma_warps_per_block;
  const dim3 block_size(32, warp_count_y);

  const dim3 grid_size(
      static_cast<unsigned int>((result.ncols() + kernels::wmma_n - 1) / kernels::wmma_n),
      static_cast<unsigned int>((result.nrows() + (kernels::wmma_m * warp_count_y) - 1)
                                / (kernels::wmma_m * warp_count_y)));

  kernels::kernel_matmul_wmma<<<grid_size, block_size>>>(
      lhs.view(), rhs.view(), result.view());

  work1::core::utils::cuda_check(cudaGetLastError());
  if (synchronize) {
    work1::core::utils::cuda_check(cudaDeviceSynchronize());
  }
}

template <work1::core::AtomK AtomT>
void matrix_multiply(const Matrix<AtomT>& lhs,
    const Matrix<AtomT>& rhs,
    Matrix<AtomT>& result,
    Strategy strategy = Strategy::Wmma,
    bool synchronize = true) {
  if (strategy == Strategy::Naive) {
    work3::core::matrix_multiply(lhs, rhs, result, work3::core::Strategy::Naive, synchronize);
  } else if (strategy == Strategy::SharedMemory) {
    work3::core::matrix_multiply(lhs, rhs, result, work3::core::Strategy::SharedMemory, synchronize);
  } else {
    if constexpr (std::is_same_v<AtomT, half>) {
      matrix_multiply_wmma(lhs, rhs, result, synchronize);
    } else {
      throw std::invalid_argument("WMMA strategy is only supported for half precision");
    }
  }
}

template <work1::core::AtomK AtomT>
Matrix<AtomT> operator*(const Matrix<AtomT>& lhs, const Matrix<AtomT>& rhs) {
  Matrix<AtomT> result(lhs.nrows(), rhs.ncols());
  matrix_multiply(lhs, rhs, result, Strategy::Wmma);
  return result;
}

}  // namespace hsys::work4::core
