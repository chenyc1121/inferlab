#include "kernels/elementwise.h"

#include <cuda_bf16.h>

#include "core/cuda_check.h"
#include "core/status.h"

namespace infersys {

// ============================================================================
// TODO(Lab1.1): Implement Qwen3 elementwise & normalization CUDA kernels
// ============================================================================

void embedding_lookup_bf16(const Tensor& token_ids,
                           const Tensor& weight,
                           Tensor& out,
                           cudaStream_t stream) {
  // Hints:
  //   - Validate token_ids is 1D INT32 CUDA, weight is 2D [vocab, hidden] BF16 CUDA,
  //     out is 2D [num_tokens, hidden] BF16 CUDA.
  //   - Launch 1 thread block per token (or 1D grid over num_tokens * hidden_size),
  //     check 0 <= tok < vocab_size on device (or assert), copy row `weight[tok]`.
  (void)token_ids;
  (void)weight;
  (void)out;
  (void)stream;
  INFERSYS_TODO("Lab1.1", "Implement embedding_lookup_bf16()");
}

void rmsnorm_bf16(const Tensor& x,
                  const Tensor& weight,
                  Tensor& out,
                  float eps,
                  cudaStream_t stream) {
  // Hints:
  //   - Validate x and out are 2D [num_rows, dim] BF16 CUDA, weight is 1D [dim] BF16 CUDA.
  //   - Launch 1 thread block (e.g. 256 threads) per row:
  //       1. Accumulate sum of squares in FP32: `sum_sq += val * val`.
  //       2. Block-reduce `sum_sq` across warps via __shfl_down_sync + small __shared__ array.
  //       3. Compute `inv_rms = rsqrtf(sum_sq / static_cast<float>(dim) + eps)`.
  //       4. Write `out[row, col] = __float2bfloat16(val * inv_rms * w_col)`.
  (void)x;
  (void)weight;
  (void)out;
  (void)eps;
  (void)stream;
  INFERSYS_TODO("Lab1.1", "Implement rmsnorm_bf16()");
}

void rope_inplace_bf16(Tensor& q,
                       Tensor& k,
                       const Tensor& positions,
                       float rope_theta,
                       cudaStream_t stream) {
  // Hints:
  //   - CRITICAL: Qwen3 (and HuggingFace Llama/Qwen) uses SPLIT-HALF rotation, NOT
  //     interleaved even/odd pairs! Pair index `i` with `i + head_dim / 2`.
  //   - Compute angle in FP32:
  //       float inv_freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
  //       float angle = static_cast<float>(positions[token_idx]) * inv_freq;
  //       float c = cosf(angle), s = sinf(angle);
  (void)q;
  (void)k;
  (void)positions;
  (void)rope_theta;
  (void)stream;
  INFERSYS_TODO("Lab1.1", "Implement rope_inplace_bf16()");
}

void swiglu_bf16(const Tensor& gate,
                 const Tensor& up,
                 Tensor& out,
                 cudaStream_t stream) {
  // Hint: Compute silu(g) = g / (1.0f + expf(-g)) in FP32, multiply by float(up), cast to BF16.
  (void)gate;
  (void)up;
  (void)out;
  (void)stream;
  INFERSYS_TODO("Lab1.1", "Implement swiglu_bf16()");
}

void residual_add_inplace_bf16(Tensor& x,
                               const Tensor& residual,
                               cudaStream_t stream) {
  // Hint: x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(residual[i])).
  (void)x;
  (void)residual;
  (void)stream;
  INFERSYS_TODO("Lab1.1", "Implement residual_add_inplace_bf16()");
}

}  // namespace infersys
