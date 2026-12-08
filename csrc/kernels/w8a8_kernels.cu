#include "kernels/w8a8_kernels.h"

#include <cublasLt.h>
#include <cuda_bf16.h>

#include "core/cuda_check.h"
#include "core/status.h"

namespace infersys {

// ============================================================================
// TODO(Lab5.1): Dynamic Per-Token INT8 Activation Quantization Kernel
// ============================================================================

void dynamic_per_token_quant_bf16_to_int8(const Tensor& x_bf16,
                                          Tensor& x_int8,
                                          Tensor& act_scale_fp32,
                                          cudaStream_t stream) {
  // Hints:
  //   - Validate shapes: x_bf16 [M, K] BF16, x_int8 [M, K] INT8, act_scale_fp32 [M] FP32.
  //   - Launch 1 thread block (e.g. 256 threads) per token row `m`:
  //       1. Block-reduce `local_max = fmaxf(local_max, fabsf(__bfloat162float(x[m, k])))`.
  //       2. Compute `scale = fmaxf(row_absmax, 1e-8f) / 127.0f`, thread 0 writes `act_scale_fp32[m]`.
  //       3. Compute `inv_scale = 1.0f / scale`, quantize each element with `rintf` / `nearbyintf`,
  //          clamp to `[-127.0f, 127.0f]`, cast to `int8_t`.
  (void)x_bf16;
  (void)x_int8;
  (void)act_scale_fp32;
  (void)stream;
  INFERSYS_TODO("Lab5.1", "Implement dynamic_per_token_quant_bf16_to_int8()");
}

// ============================================================================
// TODO(Lab5.2): SM80 cuBLASLt INT8 Tensor Core GEMM & Dequantization Epilogue
// ============================================================================

void cublaslt_int8_gemm(const CublasLtHandle& handle,
                        const Tensor& a_int8_mk,
                        const Tensor& b_int8_nk,
                        Tensor& c_int32_mn,
                        cudaStream_t stream) {
  // Hints:
  //   - Validate 2D contiguous CUDA tensors: A [M, K] INT8, B [N, K] INT8, C [M, N] INT32.
  //     Note: SM80 IMMA requires `K % 4 == 0` (and `K % 16 == 0` for peak Tensor Core); check `K % 4 == 0`.
  //   - `cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32I, CUDA_R_32I)`
  //   - `cublasOperation_t op_b = CUBLAS_OP_T, op_a = CUBLAS_OP_N;`
  //     Set `CUBLASLT_MATMUL_DESC_TRANSA = &op_b` and `CUBLASLT_MATMUL_DESC_TRANSB = &op_a`!
  //   - Matrix layouts:
  //       B_desc: `(CUDA_R_8I, rows=K, cols=N, ld=K)`
  //       A_desc: `(CUDA_R_8I, rows=K, cols=M, ld=K)`
  //       C_desc: `(CUDA_R_32I, rows=N, cols=M, ld=N)`
  //   - `int32_t alpha = 1, beta = 0;` -> query heuristic -> `cublasLtMatmul(...)`!
  (void)handle;
  (void)a_int8_mk;
  (void)b_int8_nk;
  (void)c_int32_mn;
  (void)stream;
  INFERSYS_TODO("Lab5.2", "Implement cublaslt_int8_gemm()");
}

void dequant_int32_to_bf16(const Tensor& acc_int32,
                           const Tensor& act_scale_fp32,
                           const Tensor& weight_scale_fp32,
                           Tensor& out_bf16,
                           cudaStream_t stream) {
  // Hint: 2D/1D grid over `[M, N]`:
  //   `float val = static_cast<float>(acc[m * N + n]) * act_scale[m] * weight_scale[n];`
  //   `out[m * N + n] = __float2bfloat16(val);`
  (void)acc_int32;
  (void)act_scale_fp32;
  (void)weight_scale_fp32;
  (void)out_bf16;
  (void)stream;
  INFERSYS_TODO("Lab5.2", "Implement dequant_int32_to_bf16()");
}

}  // namespace infersys
