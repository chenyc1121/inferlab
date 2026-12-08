#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "core/allocator.h"
#include "core/tensor.h"

namespace infersys {

// Pre-allocated contiguous KV Cache for a single sequence (Lab 1 baseline).
// Demonstrates why static [max_seq_len, num_kv_heads, head_dim] pre-allocation
// causes memory waste & fragmentation, motivating Lab 2's PagedKVPool.
struct NaiveKVCache {
  int64_t num_layers = 0;
  int64_t max_seq_len = 0;
  int64_t num_kv_heads = 0;
  int64_t head_dim = 0;
  int64_t current_len = 0;
  std::vector<Tensor> k_layers;  // each [max_seq_len, num_kv_heads, head_dim] BF16
  std::vector<Tensor> v_layers;  // each [max_seq_len, num_kv_heads, head_dim] BF16

  static NaiveKVCache allocate(int64_t num_layers,
                               int64_t max_seq_len,
                               int64_t num_kv_heads,
                               int64_t head_dim,
                               CudaArenaAllocator& arena);

  void reset() { current_len = 0; }
};

// --- TODO(Lab1.2): Implement in csrc/kernels/attention_naive.cu ---

// Copy `num_tokens` new K and V states into contiguous cache starting at `start_pos`:
//   k, v             : [num_tokens, num_kv_heads, head_dim] (BF16, CUDA)
//   k_cache, v_cache : [max_seq_len, num_kv_heads, head_dim] (BF16, CUDA)
void append_naive_kv_cache_bf16(const Tensor& k,
                                const Tensor& v,
                                Tensor& k_cache,
                                Tensor& v_cache,
                                int64_t start_pos,
                                cudaStream_t stream = nullptr);

// Single-sequence Causal Grouped-Query Attention (GQA) over contiguous KV cache:
//   q                : [num_tokens, num_q_heads, head_dim] (BF16, CUDA)
//   k_cache, v_cache : [max_seq_len, num_kv_heads, head_dim] (BF16, CUDA)
//   out              : [num_tokens, num_q_heads, head_dim] (BF16, CUDA)
//   start_pos        : position index of q[0]; query `t` attends to keys [0 .. start_pos + t].
void causal_gqa_attention_naive_bf16(const Tensor& q,
                                     const Tensor& k_cache,
                                     const Tensor& v_cache,
                                     Tensor& out,
                                     int64_t start_pos,
                                     cudaStream_t stream = nullptr);

}  // namespace infersys
