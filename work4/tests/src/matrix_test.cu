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

  // CUDA half and Eigen::half are different C++ types.
  RowMatrixHalf a_eigen(m, k), b_eigen(k, n);
  for (std::size_t p = 0; p < a_host.size(); ++p)
    a_eigen.data()[p] = Eigen::half(__half2float(a_host[p]));
  for (std::size_t p = 0; p < b_host.size(); ++p)
    b_eigen.data()[p] = Eigen::half(__half2float(b_host[p]));

  // Compare random inputs against the same FP32 accumulation policy.
  RowMatrixXf c_eigen_float = a_eigen.cast<float>() * b_eigen.cast<float>();
  RowMatrixXf c_gpu_float(m, n);
  for (std::size_t p = 0; p < c_host.size(); ++p)
    c_gpu_float.data()[p] = __half2float(c_host[p]);

  EXPECT_TRUE(c_gpu_float.isApprox(c_eigen_float, 1e-2f))
      << "Mismatch for matrix sizes: m=" << m << ", n=" << n << ", k=" << k;
}

TEST(MatrixMultiplyExceptionTest, IncompatibleDimensionsThrows) {
  Matrix<half> a(16, 32);
  Matrix<half> b(64, 16);

  EXPECT_THROW({ [[maybe_unused]] auto c = a * b; }, std::invalid_argument);
}

// Binary fractions permit a direct Eigen::half product and an absolute
// error check without differences due to intermediate FP16 rounding.
TEST_P(MatrixMultiplyParamTest, MatchesEigenHalfAbsolute) {
  const auto [m, n, k] = GetParam();
  std::mt19937 gen(43);
  std::uniform_int_distribution<int> dist(-2, 2);
  std::vector<half> a_host(m * k), b_host(k * n);
  using RowMatrixHalf = Eigen::Matrix<Eigen::half, Eigen::Dynamic,
                                      Eigen::Dynamic, Eigen::RowMajor>;
  using RowMatrixXf = Eigen::Matrix<float, Eigen::Dynamic,
                                    Eigen::Dynamic, Eigen::RowMajor>;
  RowMatrixHalf ea(m, k), eb(k, n);
  for (std::size_t p = 0; p < a_host.size(); ++p) {
    const float value = dist(gen) / 8.0f;
    a_host[p] = __float2half(value);
    ea.data()[p] = Eigen::half(value);
  }
  for (std::size_t p = 0; p < b_host.size(); ++p) {
    const float value = dist(gen) / 8.0f;
    b_host[p] = __float2half(value);
    eb.data()[p] = Eigen::half(value);
  }
  Matrix<half> a(m, k, a_host), b(k, n, b_host);
  const auto actual = (a * b).to_host();
  const RowMatrixHalf expected_half = ea * eb;
  const RowMatrixXf expected = expected_half.cast<float>();
  RowMatrixXf got(m, n);
  for (std::size_t p = 0; p < actual.size(); ++p) {
    got.data()[p] = __half2float(actual[p]);
  }
  EXPECT_TRUE(got.isApprox(expected, 1e-2f));
  EXPECT_LE((got - expected).cwiseAbs().maxCoeff(), 1e-2f);
}

TEST(MatrixMultiplyExceptionTest, RejectsPartialWmmaTiles) {
  Matrix<half> a(17, 16), b(16, 16);
  EXPECT_THROW({ [[maybe_unused]] auto c = a * b; }, std::invalid_argument);
  Matrix<half> d(16, 17), e(17, 16);
  EXPECT_THROW({ [[maybe_unused]] auto c = d * e; }, std::invalid_argument);
  Matrix<half> f(16, 16), g(16, 17);
  EXPECT_THROW({ [[maybe_unused]] auto c = f * g; }, std::invalid_argument);
}

TEST(MatrixMultiplyExceptionTest, ZeroInnerDimension) {
  Matrix<half> a(16, 0), b(0, 16);
  const auto actual = (a * b).to_host();
  ASSERT_EQ(actual.size(), 256u);
  for (const auto& value : actual) EXPECT_EQ(__half2float(value), 0.0f);
}

INSTANTIATE_TEST_SUITE_P(SweepDimensions,
    MatrixMultiplyParamTest,
    ::testing::Combine(::testing::Values(16, 32, 64, 128, 256, 512),
        ::testing::Values(16, 32, 64, 128, 256, 512),
        ::testing::Values(16, 32, 64, 128, 256, 512)));

}  // namespace hsys::work4::tests
