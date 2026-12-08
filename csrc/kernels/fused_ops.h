#pragma once

#include <cuda_runtime.h>

#include "core/tensor.h"

namespace infersys {

// --- TODO(Lab4.1): Implement in csrc/kernels/fused_ops.cu ---

// Single-pass Residual Add + RMSNorm fusion:
//   1. `residual[r, c] = residual[r, c] + hidden_states[r, c]`  (updated in-place!)
//   2. `norm_out[r, c] = RMSNorm(residual[r, :], weight, eps)`
//
// Cuts global memory round-trips and kernel launches across all 71 residual/norm
// boundaries in 36-layer Qwen3-8B by 50%!
void fused_add_rmsnorm_bf16(const Tensor& hidden_states,
                            Tensor& residual,
                            const Tensor& weight,
                            Tensor& norm_out,
                            float eps,
                            cudaStream_t stream = nullptr);

// 5-in-1 Fused Attention Pre-processing Kernel:
//   Combines:
//     (1) Per-head Q RMSNorm (`q_norm_weight`, optional via `use_qk_norm`)
//     (2) Per-head K RMSNorm (`k_norm_weight`, optional via `use_qk_norm`)
//     (3) Split-half RoPE on Q
//     (4) Split-half RoPE on K
//     (5) Scatter rotated K and V directly into `PagedKVPool` via `slot_mapping`
//         (skipping KV writes when `slot_mapping[t] < 0` for CUDA Graph safety!)
//
//   q             : [total_tokens, num_q_heads, head_dim] (BF16, CUDA)
//   k, v          : [total_tokens, num_kv_heads, head_dim] (BF16, CUDA)
//   q_norm_weight : [head_dim] (BF16, CUDA; ignored if !use_qk_norm)
//   k_norm_weight : [head_dim] (BF16, CUDA; ignored if !use_qk_norm)
//   positions     : [total_tokens] (INT32, CUDA)
//   slot_mapping  : [total_tokens] (INT32, CUDA)
//   q_out         : [total_tokens, num_q_heads, head_dim] (BF16, CUDA; may alias q)
//   k_pool, v_pool: [num_blocks, block_size, num_kv_heads, head_dim] (BF16, CUDA)
void fused_qknorm_rope_cache_bf16(const Tensor& q,
                                  const Tensor& k,
                                  const Tensor& v,
                                  const Tensor& q_norm_weight,
                                  const Tensor& k_norm_weight,
                                  const Tensor& positions,
                                  const Tensor& slot_mapping,
                                  Tensor& q_out,
                                  Tensor& k_pool,
                                  Tensor& v_pool,
                                  float eps,
                                  float rope_theta,
                                  bool use_qk_norm = true,
                                  cudaStream_t stream = nullptr);

}  // namespace infersys
