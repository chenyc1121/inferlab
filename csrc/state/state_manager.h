#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "core/allocator.h"
#include "engine/forward_batch.h"
#include "state/paged_kv_pool.h"

namespace infersys {

// Per-sequence step input passed from Scheduler (or manual caller) to HybridStateManager.
struct SequenceStepInput {
  int64_t seq_id = 0;
  int64_t start_pos = 0;                 // Logical position of token_ids[0]
  std::vector<int32_t> token_ids;        // Query tokens scheduled for this iteration
};

// Coordinates one or more LayerStatePoolBase instances (PagedKVPool in Stage 1;
// PagedKVPool + RecurrentStatePool + SparseKVIndexerPool in Stage 2) and packs
// per-step device metadata into a unified `ForwardBatch`.
class HybridStateManager {
 public:
  explicit HybridStateManager(std::shared_ptr<PagedKVPool> kv_pool);

  PagedKVPool& kv_pool() { return *kv_pool_; }
  const PagedKVPool& kv_pool() const { return *kv_pool_; }

  // Register auxiliary state pools (Stage 2 Lab 6: Gated DeltaNet / QSA Indexer)
  void register_auxiliary_pool(std::shared_ptr<LayerStatePoolBase> pool) {
    aux_pools_.push_back(std::move(pool));
  }

  // Free sequence across ALL registered state pools (KV + Recurrent + Indexer).
  void free_sequence(int64_t seq_id);

  // --- TODO(Lab2.2): Implement in csrc/state/state_manager.cc ---
  //
  // Build a `ForwardBatch` on GPU (allocating metadata tensors from `meta_arena`)
  // for the given `seq_inputs`.
  //   - NOTE: Assumes KV blocks for `[start_pos, start_pos + token_ids.size())`
  //     have already been allocated in `kv_pool_`.
  //   - Sets `is_decode_only = true` iff every sequence has `token_ids.size() == 1`.
  //   - Pads `block_tables` rows with `-1` up to `max_blocks_per_seq`.
  ForwardBatch build_forward_batch(const std::vector<SequenceStepInput>& seq_inputs,
                                   CudaArenaAllocator& meta_arena,
                                   cudaStream_t stream = nullptr) const;

 private:
  std::shared_ptr<PagedKVPool> kv_pool_;
  std::vector<std::shared_ptr<LayerStatePoolBase>> aux_pools_;
};

}  // namespace infersys
