#include "engine/mtp_speculative_runner.h"

#include "core/cuda_check.h"
#include "core/status.h"
#include "quant/w8a8_linear.h"

namespace infersys {

namespace {

std::shared_ptr<LinearOp> load_mtp_linear(const std::string& prefix,
                                          const SafetensorsArchive& archive,
                                          const CublasLtHandle& cublas,
                                          CudaArenaAllocator& arena,
                                          cudaStream_t stream) {
  if (archive.has_tensor(prefix + ".qweight") &&
      archive.has_tensor(prefix + ".weight_scale")) {
    Tensor qw = archive.load_tensor_to_cuda(prefix + ".qweight", arena, stream);
    Tensor sc = archive.load_tensor_to_cuda(prefix + ".weight_scale", arena, stream);
    return std::make_shared<W8A8LinearOp>(&cublas, std::move(qw), std::move(sc));
  }
  Tensor w = archive.load_tensor_to_cuda(prefix + ".weight", arena, stream);
  return std::make_shared<BF16LinearOp>(&cublas, std::move(w));
}

}  // namespace

Qwen4MTPWeights Qwen4MTPWeights::load_from_archive(const Qwen4Config& /*config*/,
                                                   const SafetensorsArchive& archive,
                                                   const CublasLtHandle& cublas,
                                                   CudaArenaAllocator& weight_arena,
                                                   cudaStream_t stream) {
  Qwen4MTPWeights mw;
  mw.pre_fc_norm_embedding = archive.load_tensor_to_cuda(
      "mtp.pre_fc_norm_embedding.weight", weight_arena, stream);
  mw.pre_fc_norm_hidden = archive.load_tensor_to_cuda(
      "mtp.pre_fc_norm_hidden.weight", weight_arena, stream);
  mw.fc_embedding =
      load_mtp_linear("mtp.fc_embedding", archive, cublas, weight_arena, stream);
  mw.fc_hidden =
      load_mtp_linear("mtp.fc_hidden", archive, cublas, weight_arena, stream);
  mw.mtp_layer = Qwen4Weights::load_single_decoder_layer(
      "mtp.layers.0", /*is_linear=*/false, /*has_ple=*/false, archive, cublas, weight_arena, stream);
  mw.hc_mixer = Qwen4Weights::load_hc(
      "mtp.hyper_connection_mixer", /*has_inject=*/false, archive, cublas, weight_arena, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return mw;
}

Qwen4MTPRunner::Qwen4MTPRunner(std::shared_ptr<Qwen4TextModel> target_model,
                               Qwen4MTPWeights mtp_weights,
                               const CublasLtHandle* cublas,
                               std::shared_ptr<PagedKVPool> target_kv_pool,
                               std::shared_ptr<RecurrentStatePool> target_recurrent_pool,
                               std::shared_ptr<QSAIndexerPool> target_qsa_pool,
                               std::shared_ptr<PagedKVPool> mtp_kv_pool,
                               std::shared_ptr<QSAIndexerPool> mtp_qsa_pool,
                               std::shared_ptr<EngramPrefetcher> engram_prefetcher)
    : target_model_(std::move(target_model)),
      mtp_weights_(std::move(mtp_weights)),
      cublas_(cublas),
      target_kv_pool_(std::move(target_kv_pool)),
      target_recurrent_pool_(std::move(target_recurrent_pool)),
      target_qsa_pool_(std::move(target_qsa_pool)),
      mtp_kv_pool_(std::move(mtp_kv_pool)),
      mtp_qsa_pool_(std::move(mtp_qsa_pool)),
      engram_prefetcher_(std::move(engram_prefetcher)) {
  INFERSYS_CHECK(target_model_ != nullptr && cublas_ != nullptr,
                 "Qwen4MTPRunner requires non-null target_model and cublas");
}

// ============================================================================
// TODO(Lab9.1): Implement Native MTP Multi-Step Candidate Token Drafting
// ============================================================================

std::vector<int32_t> Qwen4MTPRunner::draft_tokens(
    int64_t seq_id,
    int64_t start_pos,
    int32_t committed_token,
    const Tensor& prev_target_hidden,
    int64_t num_spec_tokens,
    CudaArenaAllocator& scratch,
    cudaStream_t stream) {
  // Hints:
  //   For step `j` in `0 .. num_spec_tokens - 1` (with `cur_tok`, `cur_hidden`):
  //     1. Embed `cur_tok` using `target_model_->weights().embed_tokens` -> `e [1, H]`.
  //     2. `e_norm = qwen4_rmsnorm_plus1_bf16(e, mtp_weights_.pre_fc_norm_embedding)`.
  //     3. `h_norm = qwen4_rmsnorm_plus1_bf16(cur_hidden, mtp_weights_.pre_fc_norm_hidden)`.
  //     4. `fused  = fc_embedding(e_norm) + fc_hidden(h_norm)` (`[1, H]`), tile `hc_count` times.
  //     5. Run `mtp_weights_.mtp_layer` (QSA + MoE at position `start_pos + j` on `mtp_kv_pool_`)
  //        followed by `mtp_weights_.hc_mixer` -> `next_hidden [1, H]`.
  //     6. Project through shared `target_model_->weights().lm_head` -> `argmax_sample_bf16` -> `draft_tok`.
  //     7. Append `draft_tok`, set `cur_tok = draft_tok`, `cur_hidden = next_hidden`.
  (void)seq_id;
  (void)start_pos;
  (void)committed_token;
  (void)prev_target_hidden;
  (void)num_spec_tokens;
  (void)scratch;
  (void)stream;
  INFERSYS_TODO("Lab9.1", "Implement Qwen4MTPRunner::draft_tokens()");
}

// ============================================================================
// TODO(Lab9.2): Implement Parallel Target Verification & Hybrid State Rollback
// ============================================================================

SpeculativeStepResult Qwen4MTPRunner::verify_and_rollback(
    int64_t seq_id,
    int64_t start_pos,
    int32_t committed_token,
    const std::vector<int32_t>& draft_token_ids,
    CudaArenaAllocator& scratch,
    Tensor& next_target_hidden_out,
    cudaStream_t stream) {
  // Hints:
  //   1. `int64_t K = static_cast<int64_t>(draft_token_ids.size());`
  //      Build `verify_tokens = [committed_token, draft_0, ..., draft_{K-1}]` (length `K + 1`).
  //   2. BEFORE mutating states:
  //        `int32_t rec_snap = target_recurrent_pool_->snapshot_sequence(seq_id);`
  //        `std::vector<int32_t> ple_snap;`
  //        `if (engram_prefetcher_) ple_snap = engram_prefetcher_->snapshot_history(seq_id);`
  //   3. Append `K + 1` KV slots in `target_kv_pool_`, build `ForwardBatch` for `verify_tokens`
  //      starting at `start_pos`, and run ONE single target pass:
  //        `target_model_->forward_batch(batch, *target_kv_pool_, *target_recurrent_pool_,`
  //        `                             *target_qsa_pool_, scratch, all_logits,`
  //        `                             /*last_token_only=*/false, &all_hiddens, stream);`
  //   4. Sample greedy argmax across all `K + 1` rows of `all_logits` -> `target_preds[0..K]`.
  //   5. Compare `draft_token_ids[i]` against `target_preds[i]` for `i = 0 .. K - 1`:
  //        Let `a` be the first mismatch index (or `a = K` if all `K` match!).
  //        `result.num_accepted = a;`
  //        `result.emitted_tokens = [target_preds[0], ..., target_preds[a]];` (length `a + 1`!).
  //        Copy `all_hiddens.slice(a, a + 1)` into `next_target_hidden_out`!
  //   6. CRITICAL HYBRID ROLLBACK when `a < K`:
  //        - `target_kv_pool_->truncate_sequence(seq_id, start_pos + a + 1);`
  //        - `target_qsa_pool_->truncate_sequence(seq_id, start_pos + a + 1);`
  //        - `mtp_kv_pool_->truncate_sequence(seq_id, start_pos + a);`
  //        - `mtp_qsa_pool_->truncate_sequence(seq_id, start_pos + a);`
  //        - `target_recurrent_pool_->rollback_sequence(seq_id, rec_snap);`
  //        - If `engram_prefetcher_`, `engram_prefetcher_->rollback_history(seq_id, ple_snap);`
  //        - Advance recurrent state across ONLY the accepted prefix `verify_tokens[0 .. a]`!
  //   7. Always `target_recurrent_pool_->free_snapshot(rec_snap);` and update `stats_`!
  (void)seq_id;
  (void)start_pos;
  (void)committed_token;
  (void)draft_token_ids;
  (void)scratch;
  (void)next_target_hidden_out;
  (void)stream;
  INFERSYS_TODO("Lab9.2", "Implement Qwen4MTPRunner::verify_and_rollback()");
}

}  // namespace infersys
