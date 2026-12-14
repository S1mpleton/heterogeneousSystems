#include <benchmark/benchmark.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include <work1/utils/cuda_check.hpp>
#include <work1/utils/cuda_event.hpp>
#include <work2/entities/matrix.hpp>
#include <work4/functions/matrix_multiply.hpp>

using hsys::work1::core::utils::cuda_check;
using hsys::work1::core::utils::CudaEvent;
using hsys::work2::core::Matrix;
using hsys::work4::core::matrix_multiply;
using hsys::work4::core::Strategy;

template <Strategy S>
static void BM_CudaMatrixMul(benchmark::State& state) {
  const std::size_t n = static_cast<std::size_t>(state.range(0));

  std::vector<half> host_a(n * n, __float2half(1.0f));
  std::vector<half> host_b(n * n, __float2half(2.0f));

  Matrix<half> a(n, n, host_a);
  Matrix<half> b(n, n, host_b);
  Matrix<half> c(n, n);

  CudaEvent start;
  CudaEvent stop;

  // Warm up outside the measured loop.
  matrix_multiply(a, b, c, S);

  for (auto _ : state) {
    cuda_check(cudaEventRecord(start.get()));

    matrix_multiply(a, b, c, S, false);

    cuda_check(cudaEventRecord(stop.get()));
    cuda_check(cudaEventSynchronize(stop.get()));

    float elapsed_ms = 0.0f;
    cuda_check(cudaEventElapsedTime(&elapsed_ms, start.get(), stop.get()));

    state.SetIterationTime(static_cast<double>(elapsed_ms) / 1000.0);
  }

  // 2 * N^3 FLOPs for NxN matrix multiplication
  state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) * 2
                          * static_cast<int64_t>(n) * static_cast<int64_t>(n)
                          * static_cast<int64_t>(n));
}

static void BM_CudaMatrixMulNaive(benchmark::State& state) {
  BM_CudaMatrixMul<Strategy::Naive>(state);
}

static void BM_CudaMatrixMulShmem(benchmark::State& state) {
  BM_CudaMatrixMul<Strategy::SharedMemory>(state);
}

static void BM_CudaMatrixMulWmma(benchmark::State& state) {
  BM_CudaMatrixMul<Strategy::Wmma>(state);
}

BENCHMARK(BM_CudaMatrixMulNaive)
    ->RangeMultiplier(2)
    ->Range(16, 1024)
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_CudaMatrixMulShmem)
    ->RangeMultiplier(2)
    ->Range(16, 1024)
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_CudaMatrixMulWmma)
    ->RangeMultiplier(2)
    ->Range(16, 1024)
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);
