cmake_minimum_required(VERSION 3.28)
project(hsys LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Eigen is used as a CPU reference, not inside CUDA kernels.
add_compile_definitions(EIGEN_NO_CUDA)

enable_testing()

include(cmake/deps/deps_ops.cmake)
include(cmake/deps/eigen.cmake)
include(cmake/deps/gtest.cmake)
include(cmake/deps/gbench.cmake)
include(cmake/utils/cuda_setup_targets.cmake)

add_subdirectory(work1)
add_subdirectory(work2)
add_subdirectory(work3)
add_subdirectory(work4)
add_subdirectory(work5)
