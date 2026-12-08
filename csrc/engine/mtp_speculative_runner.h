#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "core/allocator.h"
#include "core/safetensors.h"
#include "core/tensor.h"
#include "engine/engram_prefetcher.h"
#include "kernels/gemm.h"
#include "models/qwen4.h"
#include "models/qwen4_config.h"
#include "quant/linear_op.h"
#include "state/paged_kv_pool.h"
#include "state/recurrent_state_pool.h"

namespace infersys {

// Authentic MTP Head weights matching `mtp.*` in Qwen/Qwen4-35B-A3B!
struct Qwen4MTPWeights {
  Tensor pre_fc_norm_embedding;          // [hidden_size] BF16 (Qwen4 +1 RMSNorm)
  Tensor pre_fc_norm_hidden;             // [hidden_size] BF16 (Qwen4 +1 RMSNorm)
  std::shared_ptr<LinearOp> fc_embedding;// [hidden_size, hidden_size]
  std::shared_ptr<LinearOp> fc_hidden;   // [hidden_size, hidden_size]
  Qwen4LayerWeights mtp_layer;           // `mtp.layers.0.*` (QSA + 256-expert MoE + HyperConn)
  Qwen4HyperConnectionWeights hc_mixer;  // `mtp.hyper_connection_mixer.*`

  static Qwen4MTPWeights load_from_archive(const Qwen4Config& config,
                                           const SafetensorsArchive& archive,
                                           const CublasLtHandle& cublas,
                                           CudaArenaAllocator& weight_arena,
                                           cudaStream_t stream = nullptr);
};

struct SpeculativeStats {
  int64_t num_verify_steps = 0;
  int64_t total_drafted_tokens = 0;
  int64_t total_accepted_tokens = 0;

  double acceptance_rate() const {
    if (total_drafted_tokens == 0) return 0.0;
    return static_cast<double>(total_accepted_tokens) /
           static_cast<double>(total_drafted_tokens);
  }

  double mean_tokens_per_step() const {
    if (num_verify_steps == 0) return 0.0;
    return static_cast<double>(total_accepted_tokens + num_verify_steps) /
           static_cast<double>(num_verify_steps);
  }
};

struct SpeculativeStepResult {
  // Always contains `num_accepted + 1` lossless target-verified tokens!
  std::vector<int32_t> emitted_tokens;
  int64_t num_accepted = 0;
};

// Native Multi-Token Prediction (MTP) Speculative Decoding Runner with
// Hybrid (Paged KV + QSA Indexer + Gated DeltaNet Recurrent + PLE) Rollback (Lab 9).
class Qwen4MTPRunner {
 public:
  Qwen4MTPRunner(std::shared_ptr<Qwen4TextModel> target_model,
                 Qwen4MTPWeights mtp_weights,
                 const CublasLtHandle* cublas,
                 std::shared_ptr<PagedKVPool> target_kv_pool,
                 std::shared_ptr<RecurrentStatePool> target_recurrent_pool,
                 std::shared_ptr<QSAIndexerPool> target_qsa_pool,
                 std::shared_ptr<PagedKVPool> mtp_kv_pool,
                 std::shared_ptr<QSAIndexerPool> mtp_qsa_pool,
                 std::shared_ptr<EngramPrefetcher> engram_prefetcher = nullptr);

  // --- TODO(Lab9.1): MTP Multi-Step Candidate Token Drafting ---
  //
  // Drafts `num_spec_tokens` ($K$) candidate tokens `[\hat{t}_1 .. \hat{t}_K]`
  // starting from `(committed_token, prev_target_hidden [1, hidden_size])` at
  // logical position `start_pos`!
  std::vector<int32_t> draft_tokens(int64_t seq_id,
                                    int64_t start_pos,
                                    int32_t committed_token,
                                    const Tensor& prev_target_hidden,
                                    int64_t num_spec_tokens,
                                    CudaArenaAllocator& scratch,
                                    cudaStream_t stream = nullptr);

  // --- TODO(Lab9.2): Parallel Target Verification & Hybrid State Rollback ---
  //
  // Verifies `[committed_token, draft_1, ..., draft_K]` ($K + 1$ tokens) in a SINGLE
  // `target_model_->forward_batch(..., last_token_only=false)` call:
  //   1. Snapshots `target_recurrent_pool_` (and `engram_prefetcher_` history) BEFORE verify!
  //   2. Finds longest accepted prefix `a` (`0 <= a <= K`) matching target greedy argmax,
  //      and emits `a + 1` tokens (`[draft_1 .. draft_a, bonus_target_token_{a+1}]`).
  //   3. When `a < K` (at least 1 draft token rejected!):
  //        - Truncates `target_kv_pool_`, `target_qsa_pool_`, `mtp_kv_pool_`, `mtp_qsa_pool_`
  //          to discard rejected trailing positions;
  //        - Rolls back `target_recurrent_pool_` to pre-verify snapshot and advances
  //          recurrent states ONLY across the `a + 1` accepted positions `[start_pos .. start_pos + a]`!
  //   4. Updates `next_target_hidden_out [1, hidden_size]` to the verified hidden state
  //      at accepted index `a` and updates `stats_`!
  SpeculativeStepResult verify_and_rollback(int64_t seq_id,
                                            int64_t start_pos,
                                            int32_t committed_token,
                                            const std::vector<int32_t>& draft_token_ids,
                                            CudaArenaAllocator& scratch,
                                            Tensor& next_target_hidden_out,
                                            cudaStream_t stream = nullptr);

  const SpeculativeStats& stats() const { return stats_; }
  void reset_stats() { stats_ = SpeculativeStats{}; }

 private:
  std::shared_ptr<Qwen4TextModel> target_model_;
  Qwen4MTPWeights mtp_weights_;
  const CublasLtHandle* cublas_ = nullptr;

  std::shared_ptr<PagedKVPool> target_kv_pool_;
  std::shared_ptr<RecurrentStatePool> target_recurrent_pool_;
  std::shared_ptr<QSAIndexerPool> target_qsa_pool_;

  std::shared_ptr<PagedKVPool> mtp_kv_pool_;
  std::shared_ptr<QSAIndexerPool> mtp_qsa_pool_;
  std::shared_ptr<EngramPrefetcher> engram_prefetcher_;

  SpeculativeStats stats_;
};

}  // namespace infersys
