#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#include "core/allocator.h"
#include "core/tensor.h"
#include "kernels/gemm.h"

namespace infersys {

enum class QuantType : uint8_t {
  NONE_BF16 = 0,
  W8A8_INT8 = 1,
};

// Polymorphic Linear operator interface: y[M, N] = Linear(x[M, K]).
// Allows Qwen3Model (Stage 1) and Qwen4TextModel (Stage 2) to run BF16 or W8A8
// without modifying model forward-pass logic.
class LinearOp {
 public:
  virtual ~LinearOp() = default;

  virtual QuantType quant_type() const = 0;
  virtual int64_t in_features() const = 0;
  virtual int64_t out_features() const = 0;
  virtual size_t weight_bytes() const = 0;

  // x: [M, in_features] (BF16, CUDA), out: [M, out_features] (BF16, CUDA).
  // `scratch` may be used via mark()/rewind() for temporary quantized buffers.
  virtual void forward(const Tensor& x,
                       Tensor& out,
                       CudaArenaAllocator& scratch,
                       cudaStream_t stream = nullptr) const = 0;
};

// Standard BF16 Linear layer backed by Lab 0's cublaslt_bf16_gemm (trans_b = true).
class BF16LinearOp : public LinearOp {
 public:
  BF16LinearOp(const CublasLtHandle* handle, Tensor weight_nk);

  QuantType quant_type() const override { return QuantType::NONE_BF16; }
  int64_t in_features() const override { return weight_.dim(1); }
  int64_t out_features() const override { return weight_.dim(0); }
  size_t weight_bytes() const override { return weight_.nbytes(); }
  const Tensor& weight() const { return weight_; }

  void forward(const Tensor& x,
               Tensor& out,
               CudaArenaAllocator& scratch,
               cudaStream_t stream = nullptr) const override;

 private:
  const CublasLtHandle* handle_ = nullptr;
  Tensor weight_;  // [out_features, in_features], BF16, row-major
};

}  // namespace infersys
