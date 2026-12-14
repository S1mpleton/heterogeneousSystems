#pragma once

#include <cstddef>
#include <cuda_runtime.h>
#include "../utils/cuda_check.hpp"
#include "kinds.hpp"

namespace hsys::work1::core {

template <AtomK AtomT>
struct Data {
  struct hsys_data_feature {};

 private:
  std::size_t size_;
  AtomT* data_;

 public:
  using atom_t = AtomT;

  explicit Data(std::size_t size = 1)
      : size_(size)
      , data_(nullptr) {
    if (size_) {
      utils::cuda_check(cudaMalloc(&data_, byte_size()));
    }
  }

  Data(const Data& other)
      : size_(other.size_)
      , data_(nullptr) {
    if (size_) {
      utils::cuda_check(cudaMalloc(&data_, byte_size()));
      try {
        utils::cuda_check(
            cudaMemcpy(data_, other.data_, byte_size(), cudaMemcpyDeviceToDevice));
      } catch (...) {
        cudaFree(data_);
        throw;
      }
    }
  }

  Data(Data&& other) noexcept
      : size_(other.size_)
      , data_(other.data_) {
    other.size_ = 0;
    other.data_ = nullptr;
  }

  Data& operator=(const Data& other) {
    if (this == &other) {
      return *this;
    }

    if (size_ != other.size_) {
      Data copy(other);
      *this = static_cast<Data&&>(copy);
      return *this;
    }

    if (data_) {
      utils::cuda_check(
          cudaMemcpy(data_, other.data_, byte_size(), cudaMemcpyDeviceToDevice));
    }

    return *this;
  }

  Data& operator=(Data&& other) noexcept {
    if (this == &other) {
      return *this;
    }

    if (data_) {
      cudaFree(data_);
    }

    size_ = other.size_;
    data_ = other.data_;

    other.size_ = 0;
    other.data_ = nullptr;

    return *this;
  }

  [[nodiscard]] std::size_t size() const {
    return size_;
  }

  [[nodiscard]] std::size_t byte_size() const {
    return sizeof(AtomT) * size_;
  }

  [[nodiscard]] AtomT* data() {
    return data_;
  }

  [[nodiscard]] const AtomT* data() const {
    return data_;
  }

  void copy_to_host(AtomT* host_ptr) const {
    if (size_ == 0) {
      return;
    }
    utils::cuda_check(cudaMemcpy(host_ptr, data_, byte_size(), cudaMemcpyDeviceToHost));
  }

  void copy_from_host(const AtomT* host_ptr) {
    if (size_ == 0) {
      return;
    }
    utils::cuda_check(cudaMemcpy(data_, host_ptr, byte_size(), cudaMemcpyHostToDevice));
  }

  ~Data() {
    if (data_) {
      cudaFree(data_);
    }
  }
};

}  // namespace hsys::work1::core
