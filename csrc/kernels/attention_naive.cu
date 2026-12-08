#include "kernels/attention_naive.h"

#include <cuda_bf16.h>

#include "core/cuda_check.h"
#include "core/status.h"

namespace infersys {

NaiveKVCache NaiveKVCache::allocate(int64_t num_layers,
                                    int64_t max_seq_len,
                                    int64_t num_kv_heads,
                                    int64_t head_dim,
                                    CudaArenaAllocator& arena) {
  NaiveKVCache cache;
  cache.num_layers = num_layers;
  cache.max_seq_len = max_seq_len;
  cache.num_kv_heads = num_kv_heads;
  cache.head_dim = head_dim;
  cache.current_len = 0;
  cache.k_layers.reserve(static_cast<size_t>(num_layers));
  cache.v_layers.reserve(static_cast<size_t>(num_layers));
  for (int64_t l = 0; l < num_layers; ++l) {
    cache.k_layers.push_back(
        arena.allocate_tensor({max_seq_len, num_kv_heads, head_dim}, DType::BF16));
    cache.v_layers.push_back(
        arena.allocate_tensor({max_seq_len, num_kv_heads, head_dim}, DType::BF16));
  }
  return cache;
}

// ============================================================================
// TODO(Lab1.2): Implement contiguous KV append & Causal GQA Attention
// ============================================================================

void append_naive_kv_cache_bf16(const Tensor& k,
                                const Tensor& v,
                                Tensor& k_cache,
                                Tensor& v_cache,
                                int64_t start_pos,
                                cudaStream_t stream) {
  // Hints:
  //   - Validate start_pos >= 0 && start_pos + k.dim(0) <= k_cache.dim(0).
  //   - Because k_cache is contiguous [max_seq_len, num_kv_heads, head_dim],
  //     you can either launch a simple copy kernel or use Tensor::slice(start_pos, end_pos)
  //     + cudaMemcpyAsync(DeviceToDevice)!
  (void)k;
  (void)v;
  (void)k_cache;
  (void)v_cache;
  (void)start_pos;
  (void)stream;
  INFERSYS_TODO("Lab1.2", "Implement append_naive_kv_cache_bf16()");
}

void causal_gqa_attention_naive_bf16(const Tensor& q,
                                     const Tensor& k_cache,
                                     const Tensor& v_cache,
                                     Tensor& out,
                                     int64_t start_pos,
                                     cudaStream_t stream) {
  // Hints:
  //   - GQA head mapping: `int group_size = num_q_heads / num_kv_heads; int kv_head = q_head / group_size;`
  //   - Scale factor: `float scale = rsqrtf(static_cast<float>(head_dim));`
  //   - Query token `t` (0 <= t < num_tokens) has absolute sequence position `q_pos = start_pos + t`,
  //     so it attends causally to key indices `s` in `[0, q_pos]` (total `q_pos + 1` keys).
  //   - Use Online Softmax in FP32 so you never allocate an O(seq_len) temporary buffer:
  //       m = -INFINITY, l = 0.0f, acc[d] = 0.0f
  //       for s in 0..q_pos:
  //         score = dot(q[t, q_head], k_cache[s, kv_head]) * scale
  //         m_new = fmaxf(m, score)
  //         alpha = expf(m - m_new), beta = expf(score - m_new)
  //         l = l * alpha + beta
  //         acc[d] = acc[d] * alpha + beta * v_cache[s, kv_head, d]
  //         m = m_new
  //       out[t, q_head, d] = __float2bfloat16(acc[d] / l)
  (void)q;
  (void)k_cache;
  (void)v_cache;
  (void)out;
  (void)start_pos;
  (void)stream;
  INFERSYS_TODO("Lab1.2", "Implement causal_gqa_attention_naive_bf16()");
}

}  // namespace infersys
