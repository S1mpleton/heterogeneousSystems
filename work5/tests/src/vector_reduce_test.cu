#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <random>
#include <vector>

#include <work1/entities/vector.hpp>
#include <work5/functions/vector_reduce.hpp>

namespace hsys::work5::tests {

using work1::core::Vector;
using work5::core::vector_reduce_br;
using work5::core::vector_reduce_nobr;

class VectorReduceParamTest : public ::testing::TestWithParam<std::size_t> {};

TEST_P(VectorReduceParamTest, MatchesEigenNobr) {
  const std::size_t n = GetParam();

  std::mt19937 gen(42 + static_cast<unsigned int>(n));
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> host_data(n);
  for (auto& val : host_data) {
    val = dist(gen);
  }

  Vector<float> gpu_vec(host_data);
  const float gpu_result = vector_reduce_nobr(gpu_vec);

  Eigen::Map<const Eigen::VectorXf> eigen_vec(host_data.data(), static_cast<Eigen::Index>(n));
  const float eigen_result = eigen_vec.sum();

  EXPECT_NEAR(gpu_result, eigen_result, 1e-4f)
      << "Mismatch for Nobr reduction with vector size " << n;
}

TEST_P(VectorReduceParamTest, MatchesEigenBr) {
  const std::size_t n = GetParam();

  std::mt19937 gen(1337 + static_cast<unsigned int>(n));
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> host_data(n);
  for (auto& val : host_data) {
    val = dist(gen);
  }

  Vector<float> gpu_vec(host_data);
  const float gpu_result = vector_reduce_br(gpu_vec);

  Eigen::Map<const Eigen::VectorXf> eigen_vec(host_data.data(), static_cast<Eigen::Index>(n));
  const float eigen_result = eigen_vec.sum();

  EXPECT_NEAR(gpu_result, eigen_result, 1e-4f)
      << "Mismatch for Br reduction with vector size " << n;
}

TEST(VectorReduceTest, EmptyVectorReturnsZero) {
  Vector<float> empty_vec(0);
  EXPECT_EQ(vector_reduce_nobr(empty_vec), 0.0f);
  EXPECT_EQ(vector_reduce_br(empty_vec), 0.0f);
}

INSTANTIATE_TEST_SUITE_P(RequiredSizes,
    VectorReduceParamTest,
    ::testing::Values(1, 2, 3, 127, 129, 512, 541, 1037));

}  // namespace hsys::work5::tests
