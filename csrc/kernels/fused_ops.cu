#include "kernels/fused_ops.h"

#include <cuda_bf16.h>

#include "core/cuda_check.h"
#include "core/status.h"

namespace infersys {

// ============================================================================
// TODO(Lab4.1): Implement Fused Add+RMSNorm & Fused QKNorm+RoPE+KVScatter
// ============================================================================

void fused_add_rmsnorm_bf16(const Tensor& hidden_states,
                            Tensor& residual,
                            const Tensor& weight,
                            Tensor& norm_out,
                            float eps,
                            cudaStream_t stream) {
  // Hints:
  //   - 1 thread block (e.g. 256 threads) per token row:
  //       1. Load `h = float(hidden_states[row, col])` and `r = float(residual[row, col])`.
  //       2. Compute `sum = __bfloat162float(__float2bfloat16(r + h))` (round to BF16 BEFORE
  //          accumulating `sum * sum` so numerical behavior matches separate residual_add + rmsnorm!),
  //          write `__float2bfloat16(r + h)` back to `residual[row, col]`.
  //       3. Block-reduce `sum_sq`, compute `inv_rms = rsqrtf(sum_sq / dim + eps)`,
  //          and write `norm_out[row, col] = __float2bfloat16(sum * inv_rms * float(weight[col]))`.
  (void)hidden_states;
  (void)residual;
  (void)weight;
  (void)norm_out;
  (void)eps;
  (void)stream;
  INFERSYS_TODO("Lab4.1", "Implement fused_add_rmsnorm_bf16()");
}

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
                                  bool use_qk_norm,
                                  cudaStream_t stream) {
  // Hints:
  //   - Grid: `total_tokens` blocks (or `(total_tokens, num_q_heads + num_kv_heads)` warps!).
  //   - With 1 warp (32 threads) per head (for `head_dim == 128`, each lane holds 2 split-half pairs
  //     `(i, i + head_dim/2)`!):
  //       1. Warp ids `0 .. num_q_heads - 1` process a Q head:
  //            - Optional warp-reduce sum_sq + multiply by `q_norm_weight`
  //            - Split-half RoPE with `pos = positions[token_idx]`
  //            - Write directly to `q_out[token_idx, q_head, :]`
  //       2. Warp ids `num_q_heads .. num_q_heads + num_kv_heads - 1` process a KV head:
  //            - Check `slot = slot_mapping[token_idx]`; if `slot < 0`, return early!
  //            - Optional warp-reduce sum_sq + multiply by `k_norm_weight` on K
  //            - Split-half RoPE on K
  //            - Scatter rotated K into `k_pool[slot, kv_head, :]` and V into `v_pool[slot, kv_head, :]`!
  (void)q;
  (void)k;
  (void)v;
  (void)q_norm_weight;
  (void)k_norm_weight;
  (void)positions;
  (void)slot_mapping;
  (void)q_out;
  (void)k_pool;
  (void)v_pool;
  (void)eps;
  (void)rope_theta;
  (void)use_qk_norm;
  (void)stream;
  INFERSYS_TODO("Lab4.1", "Implement fused_qknorm_rope_cache_bf16()");
}

}  // namespace infersys
