#include <Eigen/Dense>
#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <random>
#include <tuple>
#include <vector>

#include <work2/entities/matrix.hpp>
#include <work4/functions/matrix_multiply.hpp>

namespace hsys::work4::tests {

using work2::core::Matrix;
using work4::core::operator*;

class MatrixMultiplyParamTest
    : public ::testing::TestWithParam<std::tuple<std::size_t, std::size_t, std::size_t>> {
};

TEST_P(MatrixMultiplyParamTest, MatchesEigenHalf) {
  const auto [m, n, k] = GetParam();

  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<half> a_host(m * k);
  for (auto& val : a_host) {
    val = __float2half(dist(gen));
  }

  std::vector<half> b_host(k * n);
  for (auto& val : b_host) {
    val = __float2half(dist(gen));
  }

  Matrix<half> a_gpu(m, k, a_host);
  Matrix<half> b_gpu(k, n, b_host);

  Matrix<half> c_gpu = a_gpu * b_gpu;
  std::vector<half> c_host = c_gpu.to_host();

  using RowMatrixHalf
      = Eigen::Matrix<Eigen::half, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using RowMatrixXf
      = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

  Eigen::Map<const RowMatrixHalf> a_eigen(
      reinterpret_cast<const Eigen::half*>(a_host.data()),
      static_cast<Eigen::Index>(m),
      static_cast<Eigen::Index>(k));
  Eigen::Map<const RowMatrixHalf> b_eigen(
      reinterpret_cast<const Eigen::half*>(b_host.data()),
      static_cast<Eigen::Index>(k),
      static_cast<Eigen::Index>(n));

  RowMatrixXf c_eigen_float = a_eigen.cast<float>() * b_eigen.cast<float>();

  Eigen::Map<const RowMatrixHalf> c_gpu_map(
      reinterpret_cast<const Eigen::half*>(c_host.data()),
      static_cast<Eigen::Index>(m),
      static_cast<Eigen::Index>(n));
  RowMatrixXf c_gpu_float = c_gpu_map.cast<float>();

  EXPECT_TRUE(c_gpu_float.isApprox(c_eigen_float, 1e-2f))
      << "Mismatch for matrix sizes: m=" << m << ", n=" << n << ", k=" << k;
}

TEST(MatrixMultiplyExceptionTest, IncompatibleDimensionsThrows) {
  Matrix<half> a(16, 32);
  Matrix<half> b(64, 16);

  EXPECT_THROW({ [[maybe_unused]] auto c = a * b; }, std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(SweepDimensions,
    MatrixMultiplyParamTest,
    ::testing::Combine(::testing::Values(16, 32, 64, 128, 256, 512),
        ::testing::Values(16, 32, 64, 128, 256, 512),
        ::testing::Values(16, 32, 64, 128, 256, 512)));

}  // namespace hsys::work4::tests
