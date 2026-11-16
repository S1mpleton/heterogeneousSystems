add_executable(hsys_tests_work5
  src/vector_reduce_test.cu
)

set_target_properties(hsys_tests_work5 PROPERTIES OUTPUT_NAME "hsys_tests")

target_link_libraries(hsys_tests_work5 PRIVATE hsys_work5_core GTest::gtest_main)

cuda_setup_targets(
  TARGETS hsys_tests_work5
  CUDA_MIN_ARCH 75
  FEATURES cxx_std_20
)

gtest_discover_tests(hsys_tests_work5)
