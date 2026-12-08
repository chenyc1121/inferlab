#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/dtype.h"
#include "core/status.h"

namespace infersys {

// Computes standard row-major (C-order) contiguous strides for a given shape.
// Example: shape {2, 3, 4} -> strides {12, 4, 1}; scalar {} -> {}.
std::vector<int64_t> compute_contiguous_strides(const std::vector<int64_t>& shape);

// Lightweight, zero-autograd Tensor view.
// Owns or shares underlying memory via std::shared_ptr<void>, enabling zero-copy
// view() and slice() operations without memory leaks across C++ and Python.
class Tensor {
 public:
  Tensor() = default;

  Tensor(std::shared_ptr<void> storage,
         size_t byte_offset,
         std::vector<int64_t> shape,
         std::vector<int64_t> strides,
         DType dtype,
         DeviceType device);

  Tensor(std::shared_ptr<void> storage,
         std::vector<int64_t> shape,
         DType dtype,
         DeviceType device);

  // Create a non-owning view over an externally managed memory region
  // (e.g., CudaArenaAllocator slab or mmap region). Caller guarantees lifetime.
  static Tensor from_raw_ptr(void* ptr,
                             std::vector<int64_t> shape,
                             DType dtype,
                             DeviceType device);

  // --- Basic metadata ---
  bool defined() const { return storage_ != nullptr || is_empty_shape(); }
  bool is_cuda() const { return device_ == DeviceType::CUDA; }
  bool is_cpu() const { return device_ == DeviceType::CPU; }
  DType dtype() const { return dtype_; }
  DeviceType device() const { return device_; }
  size_t byte_offset() const { return byte_offset_; }

  int64_t ndim() const { return static_cast<int64_t>(shape_.size()); }
  const std::vector<int64_t>& shape() const { return shape_; }
  const std::vector<int64_t>& strides() const { return strides_; }

  int64_t dim(int64_t axis) const {
    int64_t idx = axis < 0 ? axis + ndim() : axis;
    INFERSYS_CHECK(idx >= 0 && idx < ndim(),
                   "Dimension index " << axis << " out of range for ndim=" << ndim());
    return shape_[static_cast<size_t>(idx)];
  }

  void* data_ptr() const {
    if (!storage_) return nullptr;
    return static_cast<char*>(storage_.get()) + byte_offset_;
  }

  template <typename T>
  T* data_ptr() const {
    return static_cast<T*>(data_ptr());
  }

  // --- TODO(Lab0.1): Implement in csrc/core/tensor.cc ---

  // Total number of elements in the tensor (scalar {} has numel == 1).
  int64_t numel() const;

  // Total byte size = numel() * dtype_size(dtype_).
  size_t nbytes() const;

  // Returns true iff strides represent standard row-major contiguous layout.
  // Note: Dimensions of size 1 may have any stride without breaking contiguity;
  // empty tensors (numel == 0) and scalars (ndim == 0) are contiguous.
  bool is_contiguous() const;

  // Zero-copy reshape on a contiguous tensor. Supports at most one `-1` dim.
  // Throws std::runtime_error if non-contiguous or element count mismatches.
  Tensor view(const std::vector<int64_t>& new_shape) const;

  // Zero-copy slice along dimension 0: returns range [start, end).
  // Requires ndim() >= 1 and 0 <= start <= end <= shape_[0].
  Tensor slice(int64_t start, int64_t end) const;

  // --- Data transfer helpers (already implemented) ---
  void copy_from_host(const void* src, size_t bytes, cudaStream_t stream = nullptr);
  void copy_to_host(void* dst, size_t bytes, cudaStream_t stream = nullptr) const;
  void copy_from_device_ptr(const void* src, size_t bytes, cudaStream_t stream = nullptr);

  std::string debug_string() const;

 private:
  bool is_empty_shape() const {
    for (int64_t d : shape_) {
      if (d == 0) return true;
    }
    return false;
  }

  std::shared_ptr<void> storage_;
  size_t byte_offset_ = 0;
  std::vector<int64_t> shape_;
  std::vector<int64_t> strides_;
  DType dtype_ = DType::BF16;
  DeviceType device_ = DeviceType::CPU;
};

}  // namespace infersys
