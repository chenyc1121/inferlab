#pragma once

#include <cuda_runtime.h>

#include "core/tensor.h"
#include "kernels/gemm.h"

namespace infersys {

// --- TODO(Lab5.1): Implement in csrc/kernels/w8a8_kernels.cu ---
//
// Dynamic Per-Token Symmetric INT8 Activation Quantization:
//   For each token row `m` in `[0, M)`:
//     1. `absmax = max_{0 <= k < K} |float(x_bf16[m, k])|`
//     2. `scale  = fmaxf(absmax, 1e-8f) / 127.0f`
//     3. `act_scale_fp32[m] = scale`
//     4. `x_int8[m, k] = int8_t(clamp(nearbyintf(float(x_bf16[m, k]) / scale), -127.0f, 127.0f))`
//
//   x_bf16         : [M, K] (BF16, CUDA)
//   x_int8         : [M, K] (INT8, CUDA)
//   act_scale_fp32 : [M]    (FP32, CUDA)
void dynamic_per_token_quant_bf16_to_int8(const Tensor& x_bf16,
                                          Tensor& x_int8,
                                          Tensor& act_scale_fp32,
                                          cudaStream_t stream = nullptr);

// --- TODO(Lab5.2): Implement in csrc/kernels/w8a8_kernels.cu ---
//
// Native SM80 (NVIDIA A100) INT8 Tensor Core GEMM via cuBLASLt:
//   Computes Row-Major: C_int32[M, N] = A_int8[M, K] @ B_int8[N, K]^T
//
//   Hardware Alignment Note (Ampere IMMA):
//     In column-major: C^T[N, M] = (B^T)^T[N, K] @ A^T[K, M].
//     First operand B has op = CUBLAS_OP_T (layout [K, N], ld = K),
//     Second operand A has op = CUBLAS_OP_N (layout [K, M], ld = K).
//     This "TN" layout is the EXACT native hardware requirement of SM80 INT8 Tensor
//     Cores (`CUBLAS_COMPUTE_32I`, `CUDA_R_32I` alpha=1, beta=0, K % 16 == 0)!
void cublaslt_int8_gemm(const CublasLtHandle& handle,
                        const Tensor& a_int8_mk,
                        const Tensor& b_int8_nk,
                        Tensor& c_int32_mn,
                        cudaStream_t stream = nullptr);

// Fused Outer-Product Scale Dequantization Epilogue:
//   `out_bf16[m, n] = bf16(float(acc_int32[m, n]) * act_scale_fp32[m] * weight_scale_fp32[n])`
//
//   acc_int32         : [M, N] (INT32, CUDA)
//   act_scale_fp32    : [M]    (FP32, CUDA)
//   weight_scale_fp32 : [N]    (FP32, CUDA)
//   out_bf16          : [M, N] (BF16, CUDA)
void dequant_int32_to_bf16(const Tensor& acc_int32,
                           const Tensor& act_scale_fp32,
                           const Tensor& weight_scale_fp32,
                           Tensor& out_bf16,
                           cudaStream_t stream = nullptr);

}  // namespace infersys
