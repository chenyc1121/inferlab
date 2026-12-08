#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "core/tensor.h"

namespace infersys {

// --- Qwen4 Specific Norm & Partial-RoPE Kernels (TODO Lab6.2) ---

// Qwen4 `(1 + weight)` Grouped RMSNorm (`Qwen4MoeTextRMSNorm`):
//   Unlike Qwen3's `x_norm * weight`, Qwen4 zero-initializes norm weights and
//   computes `x_norm * (1.0f + weight)`! When `group_size > 0` (e.g. Hyper-Connections
//   where dim = 4 * 2048 = 8192 and group_size = 2048), RMS is computed independently
//   over each `group_size` slice!
//   x, out : [num_rows, dim] (BF16, CUDA)
//   weight : [dim]           (BF16, CUDA)
void qwen4_rmsnorm_plus1_bf16(const Tensor& x,
                              const Tensor& weight,
                              Tensor& out,
                              int64_t group_size,
                              float eps,
                              cudaStream_t stream = nullptr);

// Qwen4 Gated RMSNorm (`Qwen4MoeTextRMSNormGated` at Gated DeltaNet output):
//   `out = (weight * rmsnorm(x, eps)) * act(gate)`
//   Note: Uses `weight` directly (NOT `1 + weight`), and in Qwen4-35B-A3B
//   `output_gate_type == "sigmoid"` (`use_sigmoid = true`; false -> SiLU).
//   x, gate, out : [num_rows, head_v_dim] (BF16, CUDA)
//   weight       : [head_v_dim]           (BF16, CUDA)
void qwen4_rmsnorm_gated_bf16(const Tensor& x,
                              const Tensor& gate,
                              const Tensor& weight,
                              Tensor& out,
                              float eps,
                              bool use_sigmoid = true,
                              cudaStream_t stream = nullptr);

// Partial Split-Half RoPE (`partial_rotary_factor = 0.25`, e.g. first 64 of 256 dims!):
//   Applies split-half rotation ONLY to `[0 .. rotary_dim)` of each head while leaving
//   `[rotary_dim .. head_dim)` untouched!
//   x         : [num_tokens, num_heads, head_dim] (BF16, CUDA)
//   positions : [num_tokens]                      (INT32, CUDA)
void qwen4_partial_rope_inplace_bf16(Tensor& x,
                                     const Tensor& positions,
                                     int64_t rotary_dim,
                                     float rope_theta,
                                     cudaStream_t stream = nullptr);

// --- TODO(Lab6.2): Gated DeltaNet Causal Conv1d & Recurrent Delta Rule ---

// Depthwise Causal Conv1d + SiLU with persistent `[max_slots, conv_dim, kernel_size - 1]` state:
//   x_in       : [num_seqs, seq_len, conv_dim]         (BF16, CUDA)
//   conv_state : [max_slots, conv_dim, kernel_size - 1](BF16, CUDA; updated in-place!)
//   weight     : [conv_dim, kernel_size]               (BF16, CUDA)
//   slots      : [num_seqs]                            (INT32, CUDA)
//   x_out      : [num_seqs, seq_len, conv_dim]         (BF16, CUDA)
void gated_deltanet_causal_conv1d_silu_bf16(const Tensor& x_in,
                                            Tensor& conv_state,
                                            const Tensor& weight,
                                            const Tensor& slots,
                                            Tensor& x_out,
                                            cudaStream_t stream = nullptr);

// Gated Delta Rule Linear Attention (`Qwen4MoeTextGatedDeltaNet` core):
//   For each sequence `b` (using `slot = slots[b]`) and token `t` in `[0, seq_len)`:
//     - Grouped value heads: `k_head = v_head / (num_v_heads / num_k_heads)`
//     - FP32 L2-normalize `q_t` and `k_t` (eps = 1e-6), then scale `q_t /= sqrt(head_k_dim)`
//     - `beta_t = sigmoid(b_raw[b, t, v_head])`
//     - `g_t    = -exp(float(A_log[v_head])) * softplus(float(a_raw[b, t, v_head]) + float(dt_bias[v_head]))`
//     - Update FP32 recurrent matrix `S` `[head_k_dim, head_v_dim]` in `ssm_state[slot, v_head]`:
//         1. `S = S * exp(g_t)`
//         2. `kv_mem[v] = sum_k S[k, v] * k_t[k]`
//         3. `delta[v]  = (v_t[v] - kv_mem[v]) * beta_t`
//         4. `S[k, v]  += k_t[k] * delta[v]`
//         5. `out[b, t, v_head, v] = bf16(sum_k S[k, v] * q_t[k])`
//
//   q          : [num_seqs, seq_len, num_k_heads, head_k_dim] (BF16, CUDA)
//   k          : [num_seqs, seq_len, num_k_heads, head_k_dim] (BF16, CUDA)
//   v          : [num_seqs, seq_len, num_v_heads, head_v_dim] (BF16, CUDA)
//   a_raw      : [num_seqs, seq_len, num_v_heads]             (BF16, CUDA)
//   b_raw      : [num_seqs, seq_len, num_v_heads]             (BF16, CUDA)
//   A_log      : [num_v_heads]                                (FP32 or BF16, CUDA)
//   dt_bias    : [num_v_heads]                                (FP32 or BF16, CUDA)
//   ssm_state  : [max_slots, num_v_heads, head_k_dim, head_v_dim] (FP32, CUDA; updated in-place!)
//   slots      : [num_seqs]                                   (INT32, CUDA)
//   out        : [num_seqs, seq_len, num_v_heads, head_v_dim] (BF16, CUDA)
void gated_deltanet_recurrent_bf16(const Tensor& q,
                                   const Tensor& k,
                                   const Tensor& v,
                                   const Tensor& a_raw,
                                   const Tensor& b_raw,
                                   const Tensor& A_log,
                                   const Tensor& dt_bias,
                                   Tensor& ssm_state,
                                   const Tensor& slots,
                                   Tensor& out,
                                   cudaStream_t stream = nullptr);

// --- TODO(Lab6.3): Qwen Sparse Attention (QSA) Indexer & Gated Sparse Decode ---

// QSA Block Indexer Scoring (`Qwen4MoeTextQSAIndexer`):
//   Scores each complete compressed group `g` in `[0, num_complete_groups)`:
//     `score[b, g] = sum_{h=0..index_n_heads-1} relu(dot(q_idx[b, h], k_groups[b, g])) / sqrt(index_head_dim)`
//   and selects up to `group_budget` highest-scoring group indices (padded with `-1` when
//   `num_complete_groups < group_budget`).
//
//   q_idx             : [num_seqs, index_n_heads, index_head_dim] (BF16, CUDA)
//   k_groups          : [num_seqs, max_groups, index_head_dim]    (BF16, CUDA)
//   complete_groups   : [num_seqs]                                (INT32, CUDA)
//   group_budget      : max groups to select (e.g. 2048 / 4 = 512)
//   out_topk_groups   : [num_seqs, group_budget]                  (INT32, CUDA)
void qsa_indexer_select_groups_bf16(const Tensor& q_idx,
                                    const Tensor& k_groups,
                                    const Tensor& complete_groups,
                                    int64_t group_budget,
                                    Tensor& out_topk_groups,
                                    cudaStream_t stream = nullptr);

// QSA Gated Sparse Paged Decode Attention (`Qwen4MoeTextAttention`):
//   Attends ONLY to:
//     1. Tokens belonging to selected complete groups in `topk_groups[b, :]`
//        (each valid group `g >= 0` expands to `group_size` logical token positions
//         `g * group_size + 0 .. g * group_size + group_size - 1`), PLUS
//     2. Any unfinished tail tokens `[complete_groups * group_size .. seq_lens[b] - 1]`!
//   Finally applies Qwen4's output sigmoid gate: `out = attn_out * sigmoid(gate)`!
//
//   q            : [num_seqs, num_q_heads, head_dim]              (BF16, CUDA)
//   gate         : [num_seqs, num_q_heads, head_dim]              (BF16, CUDA)
//   k_pool       : [num_blocks, block_size, num_kv_heads, head_dim](BF16, CUDA)
//   v_pool       : [num_blocks, block_size, num_kv_heads, head_dim](BF16, CUDA)
//   block_tables : [num_seqs, max_blocks_per_seq]                 (INT32, CUDA)
//   seq_lens     : [num_seqs]                                     (INT32, CUDA)
//   topk_groups  : [num_seqs, group_budget]                       (INT32, CUDA)
//   group_size   : compression group size (4 in Qwen4-35B-A3B)
//   out          : [num_seqs, num_q_heads, head_dim]              (BF16, CUDA)
void qsa_sparse_decode_attention_bf16(const Tensor& q,
                                      const Tensor& gate,
                                      const Tensor& k_pool,
                                      const Tensor& v_pool,
                                      const Tensor& block_tables,
                                      const Tensor& seq_lens,
                                      const Tensor& topk_groups,
                                      int64_t group_size,
                                      Tensor& out,
                                      cudaStream_t stream = nullptr);

}  // namespace infersys
