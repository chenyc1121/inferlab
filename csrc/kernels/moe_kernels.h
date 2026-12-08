#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "core/allocator.h"
#include "core/tensor.h"
#include "kernels/gemm.h"

namespace infersys {

// --- TODO(Lab7.1): MoE Top-K Softmax Router & Expert Token Permutation ---

// Qwen4 Top-K Softmax Router (`Qwen4MoeTextTopKRouter`):
//   1. `logits = hidden @ router_weight^T`  ([num_tokens, num_experts])
//   2. `probs  = softmax(float(logits), dim=-1)`
//   3. Select Top-`top_k` probabilities and expert indices per token
//      (tie-breaking: smaller expert index).
//   4. If `norm_topk_prob`: normalize top-k weights so `sum_{k} w[t, k] == 1.0f`
//      (note: HF rounds normalized weights to BF16 before multiplying expert output!).
//
//   hidden        : [num_tokens, hidden_size] (BF16, CUDA)
//   router_weight : [num_experts, hidden_size](BF16, CUDA)
//   topk_indices  : [num_tokens, top_k]       (INT32, CUDA)
//   topk_weights  : [num_tokens, top_k]       (FP32, CUDA)
void moe_topk_softmax_router_bf16(const CublasLtHandle& cublas,
                                  const Tensor& hidden,
                                  const Tensor& router_weight,
                                  Tensor& topk_indices,
                                  Tensor& topk_weights,
                                  int64_t top_k,
                                  bool norm_topk_prob,
                                  CudaArenaAllocator& scratch,
                                  cudaStream_t stream = nullptr);

// Group `(token_idx, k_slot)` assignments by `expert_id` in `[0, num_experts)`
// so tokens routed to the same expert become contiguous for Grouped GEMM:
//   topk_indices       : [num_tokens, top_k]      (INT32, CUDA)
//   permuted_token_ids : [num_tokens * top_k]     (INT32, CUDA)
//   permuted_k_slots   : [num_tokens * top_k]     (INT32, CUDA)
//   expert_offsets     : [num_experts + 1]        (INT32, CUDA; prefix sums of counts)
void moe_build_expert_dispatch(const Tensor& topk_indices,
                               int64_t num_experts,
                               Tensor& permuted_token_ids,
                               Tensor& permuted_k_slots,
                               Tensor& expert_offsets,
                               cudaStream_t stream = nullptr);

// --- TODO(Lab7.2): Grouped Expert Execution (BF16 & W8A8 INT8) + Hyper-Connections ---

// Grouped Routed-Expert SwiGLU MLP Execution (BF16 3D packed weights):
//   gate_up_proj : [num_experts, 2 * moe_inter, hidden_size] (BF16, CUDA)
//   down_proj    : [num_experts, hidden_size, moe_inter]     (BF16, CUDA)
//   routed_out   : [num_tokens, hidden_size]                 (BF16, CUDA)
void moe_grouped_experts_bf16(const CublasLtHandle& cublas,
                              const Tensor& hidden,
                              const Tensor& gate_up_proj,
                              const Tensor& down_proj,
                              const Tensor& topk_indices,
                              const Tensor& topk_weights,
                              CudaArenaAllocator& scratch,
                              Tensor& routed_out,
                              cudaStream_t stream = nullptr);

// Grouped Routed-Expert SwiGLU MLP Execution using SM80 W8A8 INT8 Tensor Cores!
//   gate_up_qweight : [num_experts, 2 * moe_inter, hidden_size] (INT8, CUDA)
//   gate_up_scale   : [num_experts, 2 * moe_inter]              (FP32, CUDA)
//   down_qweight    : [num_experts, hidden_size, moe_inter]     (INT8, CUDA)
//   down_scale      : [num_experts, hidden_size]                (FP32, CUDA)
//   routed_out      : [num_tokens, hidden_size]                 (BF16, CUDA)
void moe_grouped_experts_w8a8(const CublasLtHandle& cublas,
                              const Tensor& hidden,
                              const Tensor& gate_up_qweight,
                              const Tensor& gate_up_scale,
                              const Tensor& down_qweight,
                              const Tensor& down_scale,
                              const Tensor& topk_indices,
                              const Tensor& topk_weights,
                              CudaArenaAllocator& scratch,
                              Tensor& routed_out,
                              cudaStream_t stream = nullptr);

// Qwen4 Multi-Stream Hyper-Connection Combine & Inject (`Qwen4MoeTextGatedResidual`):
//   1. `mix_weights [T, hc_count, H]` (already passed through up_proj, raw before sigmoid)
//      & `normed_hyper [T, hc_count * H]` ->
//      `mixed_out[t, d] = mean_{c=0..hc_count-1}(sigmoid(mix_logits[t, c*H + d]) * normed_hyper[t, c*H + d])`
void qwen4_hyper_mix_streams_bf16(const Tensor& normed_hyper,
                                  const Tensor& mix_up_logits,
                                  int64_t hc_count,
                                  Tensor& mixed_out,
                                  cudaStream_t stream = nullptr);

//   2. `inject_logits [T, hc_count]` & `block_out [T, H]` ->
//      `w[t, c] = 2.0f * sigmoid(float(inject_logits[t, c]) / hc_count)`
//      `hyper_inout[t, c*H + d] += w[t, c] * block_out[t, d]`
void qwen4_hyper_inject_inplace_bf16(Tensor& hyper_inout,
                                     const Tensor& block_out,
                                     const Tensor& inject_logits,
                                     int64_t hc_count,
                                     cudaStream_t stream = nullptr);

}  // namespace infersys
