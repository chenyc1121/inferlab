#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "core/tensor.h"

namespace infersys {

// --- TODO(Lab2.3): Implement in csrc/kernels/paged_attention.cu ---

// Scatter new K and V tensors into physical PagedKVPool blocks:
//   k, v             : [total_tokens, num_kv_heads, head_dim] (BF16, CUDA)
//   k_pool, v_pool   : [num_blocks, block_size, num_kv_heads, head_dim] (BF16, CUDA)
//   slot_mapping     : [total_tokens] (INT32, CUDA) -> physical_block * block_size + offset
//   Note: Ignore tokens where `slot_mapping[t] < 0` (critical for Lab 4 CUDA Graph padding!).
void reshape_and_cache_kv_bf16(const Tensor& k,
                               const Tensor& v,
                               Tensor& k_pool,
                               Tensor& v_pool,
                               const Tensor& slot_mapping,
                               cudaStream_t stream = nullptr);

// Paged Decode GQA Attention (1 query token per sequence, Online Softmax):
//   q            : [num_seqs, num_q_heads, head_dim] (BF16, CUDA)
//   k_pool       : [num_blocks, block_size, num_kv_heads, head_dim] (BF16, CUDA)
//   v_pool       : [num_blocks, block_size, num_kv_heads, head_dim] (BF16, CUDA)
//   out          : [num_seqs, num_q_heads, head_dim] (BF16, CUDA)
//   block_tables : [num_seqs, max_blocks_per_seq] (INT32, CUDA)
//   seq_lens     : [num_seqs] (INT32, CUDA; note seq_lens[b] == 0 writes zeros for Graph padding!)
void paged_decode_attention_bf16(const Tensor& q,
                                 const Tensor& k_pool,
                                 const Tensor& v_pool,
                                 Tensor& out,
                                 const Tensor& block_tables,
                                 const Tensor& seq_lens,
                                 cudaStream_t stream = nullptr);

// Ragged Paged Prefill / Chunked-Prefill Causal GQA Attention:
//   Handles mixed batches where sequence `b` contributes `qlen = cu_seqlens_q[b+1] - cu_seqlens_q[b]`
//   query tokens ending at total context length `seq_lens[b]`.
//   Specifically, the `j`-th query token of sequence `b` (0 <= j < qlen) is at logical
//   position `(seq_lens[b] - qlen) + j` and attends causally to `[0 .. (seq_lens[b] - qlen) + j]`
//   via `block_tables[b]`.
//
//   q            : [total_tokens, num_q_heads, head_dim] (BF16, CUDA)
//   k_pool       : [num_blocks, block_size, num_kv_heads, head_dim] (BF16, CUDA)
//   v_pool       : [num_blocks, block_size, num_kv_heads, head_dim] (BF16, CUDA)
//   out          : [total_tokens, num_q_heads, head_dim] (BF16, CUDA)
//   cu_seqlens_q : [num_seqs + 1] (INT32, CUDA)
//   block_tables : [num_seqs, max_blocks_per_seq] (INT32, CUDA)
//   seq_lens     : [num_seqs] (INT32, CUDA)
void paged_prefill_attention_bf16(const Tensor& q,
                                  const Tensor& k_pool,
                                  const Tensor& v_pool,
                                  Tensor& out,
                                  const Tensor& cu_seqlens_q,
                                  const Tensor& block_tables,
                                  const Tensor& seq_lens,
                                  cudaStream_t stream = nullptr);

// Gather the last query token hidden state for each sequence in a ragged batch:
//   hidden       : [total_tokens, hidden_size] (BF16, CUDA)
//   cu_seqlens_q : [num_seqs + 1] (INT32, CUDA) -> gathers row `cu_seqlens_q[b + 1] - 1`
//   out          : [num_seqs, hidden_size] (BF16, CUDA)
void gather_last_tokens_bf16(const Tensor& hidden,
                             const Tensor& cu_seqlens_q,
                             Tensor& out,
                             cudaStream_t stream = nullptr);

}  // namespace infersys
