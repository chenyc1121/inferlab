#include "state/state_manager.h"

#include <algorithm>

#include "core/cuda_check.h"
#include "core/status.h"

namespace infersys {

HybridStateManager::HybridStateManager(std::shared_ptr<PagedKVPool> kv_pool)
    : kv_pool_(std::move(kv_pool)) {
  INFERSYS_CHECK(kv_pool_ != nullptr, "HybridStateManager requires a non-null PagedKVPool");
}

void HybridStateManager::free_sequence(int64_t seq_id) {
  if (kv_pool_->has_sequence(seq_id)) {
    kv_pool_->free_sequence(seq_id);
  }
  for (auto& pool : aux_pools_) {
    if (pool->has_sequence(seq_id)) {
      pool->free_sequence(seq_id);
    }
  }
}

// ============================================================================
// TODO(Lab2.2): Assemble flattened ForwardBatch metadata on GPU
// ============================================================================

ForwardBatch HybridStateManager::build_forward_batch(
    const std::vector<SequenceStepInput>& seq_inputs,
    CudaArenaAllocator& meta_arena,
    cudaStream_t stream) const {
  // Hints:
  //   1. Validate `!seq_inputs.empty()`.
  //   2. Flatten host vectors across all `seq_inputs`:
  //        - `h_token_ids`    [total_tokens]
  //        - `h_positions`    [total_tokens] (`start_pos + i` for each sequence)
  //        - `h_slot_mapping` [total_tokens] (via `kv_pool_->get_slot_mapping(...)`)
  //        - `h_cu_seqlens_q` [num_seqs + 1] (`0, qlen_0, qlen_0 + qlen_1, ...`)
  //        - `h_seq_lens`     [num_seqs]     (`start_pos + qlen` for each sequence!)
  //        - `is_decode_only` = true iff every sequence has `qlen == 1`.
  //   3. Find `max_blocks_per_seq` across `kv_pool_->block_table(seq_id).size()`
  //      (at least 1) and pack `h_block_tables` `[num_seqs * max_blocks_per_seq]`
  //      padded with `-1`.
  //   4. Allocate INT32 CUDA tensors in `meta_arena` and copy host vectors H2D on `stream`.
  (void)seq_inputs;
  (void)meta_arena;
  (void)stream;
  INFERSYS_TODO("Lab2.2", "Implement HybridStateManager::build_forward_batch()");
}

}  // namespace infersys
