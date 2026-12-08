#include "kernels/paged_attention.h"

#include <cuda_bf16.h>

#include "core/cuda_check.h"
#include "core/status.h"

namespace infersys {

// ============================================================================
// TODO(Lab2.3): Implement Paged KV Scatter, Paged Decode & Ragged Prefill Kernels
// ============================================================================

void reshape_and_cache_kv_bf16(const Tensor& k,
                               const Tensor& v,
                               Tensor& k_pool,
                               Tensor& v_pool,
                               const Tensor& slot_mapping,
                               cudaStream_t stream) {
  // Hints:
  //   - `slot = slot_mapping[token_idx]`. If `slot < 0`, return immediately (dummy padding token!).
  //   - `block_id = slot / block_size`, `block_offset = slot % block_size`.
  //   - Destination index in `[num_blocks, block_size, num_kv_heads, head_dim]` is:
  //     `(((block_id * block_size + block_offset) * num_kv_heads + h) * head_dim + d)`
  //     which simplifies cleanly to `((slot * num_kv_heads + h) * head_dim + d)`!
  (void)k;
  (void)v;
  (void)k_pool;
  (void)v_pool;
  (void)slot_mapping;
  (void)stream;
  INFERSYS_TODO("Lab2.3", "Implement reshape_and_cache_kv_bf16()");
}

void paged_decode_attention_bf16(const Tensor& q,
                                 const Tensor& k_pool,
                                 const Tensor& v_pool,
                                 Tensor& out,
                                 const Tensor& block_tables,
                                 const Tensor& seq_lens,
                                 cudaStream_t stream) {
  // Hints:
  //   - Grid: `(num_q_heads, num_seqs)` — 1 thread block (or 1 warp of 32 threads) per `(q_head, seq_idx)`.
  //   - With 1 warp (32 threads) and `head_dim <= 256` (for Qwen3, `head_dim == 128`, so each lane owns 4 elements!):
  //       1. If `seq_lens[seq_idx] <= 0`, write 0 to `out[seq_idx, q_head, :]` and return.
  //       2. Load `q[seq_idx, q_head, lane + 32*i]` into registers.
  //       3. Loop `logical_pos` from `0` to `seq_len - 1`:
  //            `phys_block = block_tables[seq_idx * max_blocks_per_seq + logical_pos / block_size]`
  //            `offset     = logical_pos % block_size`
  //            Compute dot product `q . k` across the warp via `__shfl_xor_sync(0xffffffff, partial, mask)`,
  //            multiply by `rsqrtf(head_dim)`, and update Online Softmax `(m, l, acc[i])` in registers!
  //       4. Write `out[seq_idx, q_head, lane + 32*i] = __float2bfloat16(acc[i] / l)`.
  (void)q;
  (void)k_pool;
  (void)v_pool;
  (void)out;
  (void)block_tables;
  (void)seq_lens;
  (void)stream;
  INFERSYS_TODO("Lab2.3", "Implement paged_decode_attention_bf16()");
}

void paged_prefill_attention_bf16(const Tensor& q,
                                  const Tensor& k_pool,
                                  const Tensor& v_pool,
                                  Tensor& out,
                                  const Tensor& cu_seqlens_q,
                                  const Tensor& block_tables,
                                  const Tensor& seq_lens,
                                  cudaStream_t stream) {
  // Hints:
  //   - Grid over `(num_q_heads, total_tokens)` or loop per sequence `b` in `0 .. num_seqs - 1`:
  //       Find sequence `b` such that `cu_seqlens_q[b] <= token_idx < cu_seqlens_q[b + 1]`.
  //       `qlen = cu_seqlens_q[b + 1] - cu_seqlens_q[b]`
  //       `q_local = token_idx - cu_seqlens_q[b]`
  //       `max_key_pos = (seq_lens[b] - qlen) + q_local`
  //       Run the exact same warp-level Online Softmax over `logical_pos` in `[0, max_key_pos]`
  //       using `block_tables[b]`!
  (void)q;
  (void)k_pool;
  (void)v_pool;
  (void)out;
  (void)cu_seqlens_q;
  (void)block_tables;
  (void)seq_lens;
  (void)stream;
  INFERSYS_TODO("Lab2.3", "Implement paged_prefill_attention_bf16()");
}

void gather_last_tokens_bf16(const Tensor& hidden,
                             const Tensor& cu_seqlens_q,
                             Tensor& out,
                             cudaStream_t stream) {
  // Hint: For sequence `b` in `[0, num_seqs)`, copy row `src_row = cu_seqlens_q[b + 1] - 1`
  // from `hidden` into `out[b]`.
  (void)hidden;
  (void)cu_seqlens_q;
  (void)out;
  (void)stream;
  INFERSYS_TODO("Lab2.3", "Implement gather_last_tokens_bf16()");
}

}  // namespace infersys
