#include <benchmark/benchmark.h>
#include <cuda_runtime.h>
#include <work1/entities/data.hpp>
#include <work1/entities/vector.hpp>
#include <work1/utils/cuda_check.hpp>
#include <work5/functions/vector_reduce.hpp>

#include <vector>

namespace hsys::work5::benchmarks {

using work1::core::Data;
using work1::core::Vector;
using work5::core::launch_vector_reduce_br;
using work5::core::launch_vector_reduce_nobr;

static void BM_CudaVectorRedNobr(benchmark::State& state) {
  const std::size_t n = static_cast<std::size_t>(state.range(0));

  std::vector<float> host_data(n, 1.0f);
  Vector<float> vec(host_data);
  Data<float> d_result(1);

  cudaEvent_t start{};
  cudaEvent_t stop{};
  work1::core::utils::cuda_check(cudaEventCreate(&start));
  work1::core::utils::cuda_check(cudaEventCreate(&stop));

  for (auto _ : state) {
    work1::core::utils::cuda_check(cudaMemset(d_result.data(), 0, sizeof(float)));

    work1::core::utils::cuda_check(cudaEventRecord(start));
    launch_vector_reduce_nobr(vec.view(), d_result.data());
    work1::core::utils::cuda_check(cudaEventRecord(stop));
    work1::core::utils::cuda_check(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    work1::core::utils::cuda_check(cudaEventElapsedTime(&elapsed_ms, start, stop));
    state.SetIterationTime(static_cast<double>(elapsed_ms) / 1000.0);
  }

  work1::core::utils::cuda_check(cudaEventDestroy(start));
  work1::core::utils::cuda_check(cudaEventDestroy(stop));

  state.SetItemsProcessed(
      static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(n));
}

static void BM_CudaVectorRedBr(benchmark::State& state) {
  const std::size_t n = static_cast<std::size_t>(state.range(0));

  std::vector<float> host_data(n, 1.0f);
  Vector<float> vec(host_data);
  Data<float> d_result(1);

  cudaEvent_t start{};
  cudaEvent_t stop{};
  work1::core::utils::cuda_check(cudaEventCreate(&start));
  work1::core::utils::cuda_check(cudaEventCreate(&stop));

  for (auto _ : state) {
    work1::core::utils::cuda_check(cudaMemset(d_result.data(), 0, sizeof(float)));

    work1::core::utils::cuda_check(cudaEventRecord(start));
    launch_vector_reduce_br(vec.view(), d_result.data());
    work1::core::utils::cuda_check(cudaEventRecord(stop));
    work1::core::utils::cuda_check(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    work1::core::utils::cuda_check(cudaEventElapsedTime(&elapsed_ms, start, stop));
    state.SetIterationTime(static_cast<double>(elapsed_ms) / 1000.0);
  }

  work1::core::utils::cuda_check(cudaEventDestroy(start));
  work1::core::utils::cuda_check(cudaEventDestroy(stop));

  state.SetItemsProcessed(
      static_cast<int64_t>(state.iterations()) * static_cast<int64_t>(n));
}

BENCHMARK(BM_CudaVectorRedNobr)
    ->RangeMultiplier(8)
    ->Range(8, 1 << 27)
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_CudaVectorRedBr)
    ->RangeMultiplier(8)
    ->Range(8, 1 << 27)
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);

}  // namespace hsys::work5::benchmarks
