#include "state/recurrent_state_pool.h"

#include "core/cuda_check.h"
#include "core/status.h"

namespace infersys {

RecurrentStatePool::RecurrentStatePool(int64_t num_linear_layers,
                                       int64_t max_slots,
                                       int64_t max_snapshots,
                                       int64_t conv_dim,
                                       int64_t conv_state_len,
                                       int64_t num_v_heads,
                                       int64_t head_k_dim,
                                       int64_t head_v_dim,
                                       CudaArenaAllocator& arena)
    : num_linear_layers_(num_linear_layers),
      max_slots_(max_slots),
      max_snapshots_(max_snapshots),
      conv_dim_(conv_dim),
      conv_state_len_(conv_state_len),
      num_v_heads_(num_v_heads),
      head_k_dim_(head_k_dim),
      head_v_dim_(head_v_dim) {
  INFERSYS_CHECK(num_linear_layers > 0 && max_slots > 0,
                 "RecurrentStatePool requires positive layers and slots");
  for (int64_t l = 0; l < num_linear_layers_; ++l) {
    conv_states_.push_back(arena.allocate_tensor(
        {max_slots_, conv_dim_, conv_state_len_}, DType::BF16));
    ssm_states_.push_back(arena.allocate_tensor(
        {max_slots_, num_v_heads_, head_k_dim_, head_v_dim_}, DType::FP32));
    if (max_snapshots_ > 0) {
      snap_conv_states_.push_back(arena.allocate_tensor(
          {max_snapshots_, conv_dim_, conv_state_len_}, DType::BF16));
      snap_ssm_states_.push_back(arena.allocate_tensor(
          {max_snapshots_, num_v_heads_, head_k_dim_, head_v_dim_}, DType::FP32));
    }
  }
  for (int64_t s = max_slots_ - 1; s >= 0; --s) {
    free_slots_.push_back(static_cast<int32_t>(s));
  }
  for (int64_t s = max_snapshots_ - 1; s >= 0; --s) {
    free_snapshots_.push_back(static_cast<int32_t>(s));
  }
}

size_t RecurrentStatePool::bytes_per_sequence() const {
  size_t conv_bytes = static_cast<size_t>(conv_dim_ * conv_state_len_) * dtype_size(DType::BF16);
  size_t ssm_bytes =
      static_cast<size_t>(num_v_heads_ * head_k_dim_ * head_v_dim_) * dtype_size(DType::FP32);
  return static_cast<size_t>(num_linear_layers_) * (conv_bytes + ssm_bytes);
}

bool RecurrentStatePool::has_sequence(int64_t seq_id) const {
  return seq_to_slot_.count(seq_id) > 0;
}

int32_t RecurrentStatePool::slot_for(int64_t seq_id) const {
  auto it = seq_to_slot_.find(seq_id);
  INFERSYS_CHECK(it != seq_to_slot_.end(), "Unknown recurrent seq_id: " << seq_id);
  return it->second;
}

// ============================================================================
// TODO(Lab6.1): Implement O(1) Recurrent Slot Lifecycle & Snapshot / Rollback
// ============================================================================

int32_t RecurrentStatePool::allocate_sequence(int64_t seq_id) {
  // Hints:
  //   1. Validate `!has_sequence(seq_id)` and `!free_slots_.empty()`.
  //   2. Pop `slot = free_slots_.back(); free_slots_.pop_back();`.
  //   3. Zero-initialize `conv_states_[l].slice(slot, slot + 1)` and
  //      `ssm_states_[l].slice(slot, slot + 1)` via `cudaMemset` across all `l`!
  //      (Crucial: stale recurrent state from a previous request would corrupt attention!).
  //   4. Record `seq_to_slot_[seq_id] = slot` and return `slot`.
  (void)seq_id;
  INFERSYS_TODO("Lab6.1", "Implement RecurrentStatePool::allocate_sequence()");
}

void RecurrentStatePool::free_sequence(int64_t seq_id) {
  // Hint: Erase `seq_id` from `seq_to_slot_` and push its `slot` back onto `free_slots_`.
  (void)seq_id;
  INFERSYS_TODO("Lab6.1", "Implement RecurrentStatePool::free_sequence()");
}

int32_t RecurrentStatePool::snapshot_sequence(int64_t seq_id) {
  // Hints:
  //   1. Look up `int32_t slot = slot_for(seq_id)` and check `!free_snapshots_.empty()`.
  //   2. Pop `int32_t snap_id = free_snapshots_.back(); free_snapshots_.pop_back();`.
  //   3. For each linear layer `l`, copy `conv_states_[l].slice(slot, slot + 1)` ->
  //      `snap_conv_states_[l].slice(snap_id, snap_id + 1)` and `ssm_states_[l]` ->
  //      `snap_ssm_states_[l]` using `cudaMemcpy(..., cudaMemcpyDeviceToDevice)`.
  //   4. Return `snap_id`.
  (void)seq_id;
  INFERSYS_TODO("Lab6.1", "Implement RecurrentStatePool::snapshot_sequence()");
}

void RecurrentStatePool::rollback_sequence(int64_t seq_id, int32_t snapshot_id) {
  // Hint: Copy `snap_conv_states_[l].slice(snapshot_id, snapshot_id + 1)` and
  // `snap_ssm_states_[l].slice(snapshot_id, snapshot_id + 1)` back into `seq_id`'s
  // active `slot` across all `num_linear_layers_`!
  (void)seq_id;
  (void)snapshot_id;
  INFERSYS_TODO("Lab6.1", "Implement RecurrentStatePool::rollback_sequence()");
}

void RecurrentStatePool::free_snapshot(int32_t snapshot_id) {
  INFERSYS_CHECK(snapshot_id >= 0 && snapshot_id < max_snapshots_,
                 "Invalid snapshot_id: " << snapshot_id);
  free_snapshots_.push_back(snapshot_id);
}

// ============================================================================
// QSAIndexerPool (Provided plumbing + truncate hook for Lab 9 MTP)
// ============================================================================

QSAIndexerPool::QSAIndexerPool(int64_t num_qsa_layers,
                               int64_t max_seqs,
                               int64_t max_groups_per_seq,
                               int64_t compress_ratio,
                               int64_t index_head_dim,
                               CudaArenaAllocator& arena)
    : num_qsa_layers_(num_qsa_layers),
      max_seqs_(max_seqs),
      max_groups_per_seq_(max_groups_per_seq),
      compress_ratio_(compress_ratio),
      index_head_dim_(index_head_dim) {
  for (int64_t l = 0; l < num_qsa_layers_; ++l) {
    compressed_keys_.push_back(arena.allocate_tensor(
        {max_seqs_, max_groups_per_seq_, index_head_dim_}, DType::BF16));
    tail_keys_.push_back(arena.allocate_tensor(
        {max_seqs_, compress_ratio_, index_head_dim_}, DType::BF16));
  }
  for (int64_t s = max_seqs_ - 1; s >= 0; --s) {
    free_slots_.push_back(static_cast<int32_t>(s));
  }
}

bool QSAIndexerPool::has_sequence(int64_t seq_id) const {
  return seqs_.count(seq_id) > 0;
}

int32_t QSAIndexerPool::allocate_sequence(int64_t seq_id) {
  INFERSYS_CHECK(!has_sequence(seq_id) && !free_slots_.empty(),
                 "Cannot allocate QSAIndexerPool slot for seq " << seq_id);
  int32_t slot = free_slots_.back();
  free_slots_.pop_back();
  seqs_[seq_id] = SeqIndexState{slot, 0};
  return slot;
}

void QSAIndexerPool::free_sequence(int64_t seq_id) {
  auto it = seqs_.find(seq_id);
  if (it != seqs_.end()) {
    free_slots_.push_back(it->second.slot);
    seqs_.erase(it);
  }
}

int32_t QSAIndexerPool::slot_for(int64_t seq_id) const {
  return seqs_.at(seq_id).slot;
}

int64_t QSAIndexerPool::num_complete_groups(int64_t seq_id) const {
  return seqs_.at(seq_id).total_tokens / compress_ratio_;
}

void QSAIndexerPool::advance_tokens(int64_t seq_id, int64_t added_tokens) {
  seqs_.at(seq_id).total_tokens += added_tokens;
}

void QSAIndexerPool::truncate_sequence(int64_t seq_id, int64_t new_seq_len) {
  auto& st = seqs_.at(seq_id);
  INFERSYS_CHECK(new_seq_len >= 0 && new_seq_len <= st.total_tokens,
                 "Invalid QSA truncate length");
  st.total_tokens = new_seq_len;
}

}  // namespace infersys
