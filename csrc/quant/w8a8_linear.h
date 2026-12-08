#pragma once

#include "quant/linear_op.h"

namespace infersys {

// W8A8 Linear Operator for SM80 (NVIDIA A100) INT8 Tensor Cores (Lab 5):
//   - Weight : per-output-channel symmetric INT8 `qweight` [N, K] + FP32 `weight_scale` [N]
//   - Input  : BF16 `x` [M, K] -> dynamically quantized per-token to INT8 + FP32 `act_scale` [M]
//   - Compute: cublasLtMatmul (CUBLAS_COMPUTE_32I) -> INT32 accumulator [M, N]
//   - Output : fused dequantization back to BF16 `out` [M, N]
class W8A8LinearOp : public LinearOp {
 public:
  W8A8LinearOp(const CublasLtHandle* handle,
               Tensor qweight_nk,
               Tensor weight_scale_n);

  QuantType quant_type() const override { return QuantType::W8A8_INT8; }
  int64_t in_features() const override { return qweight_.dim(1); }
  int64_t out_features() const override { return qweight_.dim(0); }
  size_t weight_bytes() const override {
    return qweight_.nbytes() + weight_scale_.nbytes();
  }

  const Tensor& qweight() const { return qweight_; }
  const Tensor& weight_scale() const { return weight_scale_; }

  // --- TODO(Lab5.2): Implement in csrc/quant/w8a8_linear.cc ---
  void forward(const Tensor& x,
               Tensor& out,
               CudaArenaAllocator& scratch,
               cudaStream_t stream = nullptr) const override;

 private:
  const CublasLtHandle* handle_ = nullptr;
  Tensor qweight_;       // [N, K], INT8, CUDA
  Tensor weight_scale_;  // [N], FP32, CUDA
};

}  // namespace infersys
