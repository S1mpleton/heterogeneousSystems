add_executable(hsys_benchmarks_work5
  src/vector_reduce_benchmark.cu
)

set_target_properties(hsys_benchmarks_work5 PROPERTIES OUTPUT_NAME "hsys_benchmarks")

target_link_libraries(hsys_benchmarks_work5 PRIVATE hsys_work5_core benchmark::benchmark_main Eigen3::Eigen)

cuda_setup_targets(
  TARGETS hsys_benchmarks_work5
  CUDA_MIN_ARCH 75
  FEATURES cxx_std_20
)
