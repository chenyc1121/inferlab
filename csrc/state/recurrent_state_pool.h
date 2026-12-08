#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "core/allocator.h"
#include "core/tensor.h"
#include "state/paged_kv_pool.h"

namespace infersys {

// Fixed-size O(1) Recurrent + Short-Conv State Pool for Qwen4's 30 Gated DeltaNet
// layers (Lab 6), with explicit Snapshot / Rollback for Hybrid Prefix Caching
// and Lab 9 MTP Speculative Decoding!
//
// Per-linear-layer GPU state shapes:
//   conv_states_[l] : [max_slots, conv_dim, conv_state_len]      (BF16, CUDA)
//   ssm_states_[l]  : [max_slots, num_v_heads, head_k, head_v]   (FP32, CUDA)
class RecurrentStatePool : public LayerStatePoolBase {
 public:
  RecurrentStatePool(int64_t num_linear_layers,
                     int64_t max_slots,
                     int64_t max_snapshots,
                     int64_t conv_dim,
                     int64_t conv_state_len,
                     int64_t num_v_heads,
                     int64_t head_k_dim,
                     int64_t head_v_dim,
                     CudaArenaAllocator& arena);

  LayerStateKind kind() const override { return LayerStateKind::RECURRENT_GDN; }

  // --- TODO(Lab6.1): Implement slot lifecycle & snapshot/rollback ---

  bool has_sequence(int64_t seq_id) const override;

  // Allocate a fixed recurrent slot for `seq_id` and zero-initialize both its
  // conv_state and FP32 ssm_state across all linear layers!
  int32_t allocate_sequence(int64_t seq_id);

  int32_t slot_for(int64_t seq_id) const;

  void free_sequence(int64_t seq_id) override;

  // Save an exact GPU copy of `seq_id`'s conv_state & ssm_state across all
  // linear layers into a snapshot slot, returning `snapshot_id >= 0`.
  int32_t snapshot_sequence(int64_t seq_id) override;

  // Restore `seq_id`'s conv_state & ssm_state from `snapshot_id` (used when
  // MTP rejects drafted tokens after mutating Gated DeltaNet states in-place!).
  void rollback_sequence(int64_t seq_id, int32_t snapshot_id) override;

  void free_snapshot(int32_t snapshot_id);

  // --- Observability & state tensors ---
  int64_t num_linear_layers() const { return num_linear_layers_; }
  int64_t max_slots() const { return max_slots_; }
  int64_t num_free_slots() const { return static_cast<int64_t>(free_slots_.size()); }
  int64_t num_free_snapshots() const {
    return static_cast<int64_t>(free_snapshots_.size());
  }
  size_t bytes_per_sequence() const;

  Tensor& conv_state(int64_t linear_layer_idx) {
    return conv_states_.at(static_cast<size_t>(linear_layer_idx));
  }
  Tensor& ssm_state(int64_t linear_layer_idx) {
    return ssm_states_.at(static_cast<size_t>(linear_layer_idx));
  }

 private:
  int64_t num_linear_layers_ = 0;
  int64_t max_slots_ = 0;
  int64_t max_snapshots_ = 0;
  int64_t conv_dim_ = 0;
  int64_t conv_state_len_ = 0;
  int64_t num_v_heads_ = 0;
  int64_t head_k_dim_ = 0;
  int64_t head_v_dim_ = 0;

  std::vector<Tensor> conv_states_;
  std::vector<Tensor> ssm_states_;
  std::vector<Tensor> snap_conv_states_;
  std::vector<Tensor> snap_ssm_states_;

  std::vector<int32_t> free_slots_;
  std::vector<int32_t> free_snapshots_;
  std::unordered_map<int64_t, int32_t> seq_to_slot_;
};

// Block-summary Key Indexer Cache for Qwen4's 10 Qwen Sparse Attention (QSA) layers.
// Stores compressed 4-token group mean-key representations [max_groups, index_head_dim]
// per active sequence so QSA scores `S / 4` summaries instead of scanning 1M tokens!
class QSAIndexerPool : public LayerStatePoolBase {
 public:
  QSAIndexerPool(int64_t num_qsa_layers,
                 int64_t max_seqs,
                 int64_t max_groups_per_seq,
                 int64_t compress_ratio,
                 int64_t index_head_dim,
                 CudaArenaAllocator& arena);

  LayerStateKind kind() const override { return LayerStateKind::SPARSE_KV_INDEXER; }

  bool has_sequence(int64_t seq_id) const override;
  int32_t allocate_sequence(int64_t seq_id);
  void free_sequence(int64_t seq_id) override;

  // Truncate sequence length (used by Lab 9 MTP rollback on QSA layers!).
  void truncate_sequence(int64_t seq_id, int64_t new_seq_len);

  int32_t slot_for(int64_t seq_id) const;
  int64_t num_complete_groups(int64_t seq_id) const;
  void advance_tokens(int64_t seq_id, int64_t added_tokens);

  Tensor& compressed_keys(int64_t qsa_layer_idx) {
    return compressed_keys_.at(static_cast<size_t>(qsa_layer_idx));
  }
  Tensor& tail_keys(int64_t qsa_layer_idx) {
    return tail_keys_.at(static_cast<size_t>(qsa_layer_idx));
  }

 private:
  struct SeqIndexState {
    int32_t slot = -1;
    int64_t total_tokens = 0;
  };

  int64_t num_qsa_layers_ = 0;
  int64_t max_seqs_ = 0;
  int64_t max_groups_per_seq_ = 0;
  int64_t compress_ratio_ = 4;
  int64_t index_head_dim_ = 128;

  // [max_seqs, max_groups_per_seq, index_head_dim] BF16 per QSA layer
  std::vector<Tensor> compressed_keys_;
  // [max_seqs, compress_ratio, index_head_dim] BF16 incomplete group tail per QSA layer
  std::vector<Tensor> tail_keys_;
  std::vector<int32_t> free_slots_;
  std::unordered_map<int64_t, SeqIndexState> seqs_;
};

}  // namespace infersys
