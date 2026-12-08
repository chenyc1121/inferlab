#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "core/allocator.h"
#include "core/tensor.h"

namespace infersys {

enum class LayerStateKind : uint8_t {
  PAGED_KV = 0,
  RECURRENT_GDN = 1,       // Stage 2 (Lab 6): Qwen4 Gated DeltaNet
  SPARSE_KV_INDEXER = 2,   // Stage 2 (Lab 6): Qwen4 Sparse Attention (QSA)
};

// Polymorphic base class for per-layer or layer-group sequence state pools.
// Ensures Scheduler and HybridStateManager remain agnostic to Dense vs Hybrid models.
class LayerStatePoolBase {
 public:
  virtual ~LayerStatePoolBase() = default;

  virtual LayerStateKind kind() const = 0;
  virtual bool has_sequence(int64_t seq_id) const = 0;
  virtual void free_sequence(int64_t seq_id) = 0;

  // Stage-2 hooks for Hybrid Prefix Cache Checkpointing & MTP Speculative Rollback:
  virtual int32_t snapshot_sequence(int64_t /*seq_id*/) { return -1; }
  virtual void rollback_sequence(int64_t /*seq_id*/, int32_t /*snapshot_id*/) {}
};

// Physical Paged KV Cache Pool managing fixed-size token blocks across KV layers.
//
// Tensor layout per KV layer:
//   k_cache[layer] : [num_blocks, block_size, num_kv_heads, head_dim] (BF16, CUDA)
//   v_cache[layer] : [num_blocks, block_size, num_kv_heads, head_dim] (BF16, CUDA)
class PagedKVPool : public LayerStatePoolBase {
 public:
  static constexpr int64_t kDefaultBlockSize = 16;

  PagedKVPool(int64_t num_layers,
              int64_t num_blocks,
              int64_t block_size,
              int64_t num_kv_heads,
              int64_t head_dim,
              CudaArenaAllocator& arena);

  LayerStateKind kind() const override { return LayerStateKind::PAGED_KV; }

  // --- TODO(Lab2.1): Implement in csrc/state/paged_kv_pool.cc ---

  bool has_sequence(int64_t seq_id) const override;

  // Returns how many additional physical blocks `seq_id` needs to grow by `num_new_tokens`.
  // (If `seq_id` is new, computes ceil(num_new_tokens / block_size)).
  int64_t blocks_needed_for(int64_t seq_id, int64_t num_new_tokens) const;

  bool can_allocate(int64_t seq_id, int64_t num_new_tokens) const;

  // Register a new sequence, optionally seeding it with pre-matched prefix `shared_blocks`
  // (whose ref_counts were already incremented by RadixPrefixCache), covering `cached_tokens`,
  // and allocate blocks for `uncached_new_tokens`.
  void allocate_sequence(int64_t seq_id,
                         int64_t uncached_new_tokens,
                         const std::vector<int32_t>& shared_blocks = {},
                         int64_t cached_tokens = 0);

  // Grow an existing sequence by `num_new_tokens`, reusing tail block slack first.
  // Note: If the tail block is shared (ref_count > 1) and needs mutation, perform
  // Copy-on-Write or allocate fresh blocks for newly appended full/partial blocks.
  void append_tokens(int64_t seq_id, int64_t num_new_tokens);

  // Compute physical slot indices (`block_id * block_size + block_offset`) for tokens
  // at logical positions `[start_pos, start_pos + num_tokens)`.
  std::vector<int32_t> get_slot_mapping(int64_t seq_id,
                                        int64_t start_pos,
                                        int64_t num_tokens) const;

  // Release sequence and decrement ref_counts on all its blocks (freeing those hitting 0).
  void free_sequence(int64_t seq_id) override;

  // Truncate sequence back to `new_num_tokens <= seq_len(seq_id)`, releasing any
  // excess trailing blocks via `dec_block_ref` (used by Lab 9 MTP Speculative Rollback!).
  void truncate_sequence(int64_t seq_id, int64_t new_num_tokens);

  // Reference-counting primitives used by Lab 3's RadixPrefixCache:
  void inc_block_ref(int32_t block_id);
  void dec_block_ref(int32_t block_id);
  int32_t block_ref_count(int32_t block_id) const;

  // --- Accessors ---
  int64_t num_layers() const { return num_layers_; }
  int64_t num_blocks() const { return num_blocks_; }
  int64_t block_size() const { return block_size_; }
  int64_t num_kv_heads() const { return num_kv_heads_; }
  int64_t head_dim() const { return head_dim_; }
  int64_t num_free_blocks() const { return static_cast<int64_t>(free_blocks_.size()); }

  int64_t seq_len(int64_t seq_id) const;
  const std::vector<int32_t>& block_table(int64_t seq_id) const;

  Tensor& k_cache(int64_t layer_idx) { return k_caches_.at(static_cast<size_t>(layer_idx)); }
  Tensor& v_cache(int64_t layer_idx) { return v_caches_.at(static_cast<size_t>(layer_idx)); }
  const Tensor& k_cache(int64_t layer_idx) const {
    return k_caches_.at(static_cast<size_t>(layer_idx));
  }
  const Tensor& v_cache(int64_t layer_idx) const {
    return v_caches_.at(static_cast<size_t>(layer_idx));
  }

 private:
  struct SeqEntry {
    int64_t num_tokens = 0;
    std::vector<int32_t> blocks;
  };

  int32_t pop_free_block();

  int64_t num_layers_ = 0;
  int64_t num_blocks_ = 0;
  int64_t block_size_ = kDefaultBlockSize;
  int64_t num_kv_heads_ = 0;
  int64_t head_dim_ = 0;

  std::vector<Tensor> k_caches_;
  std::vector<Tensor> v_caches_;
  std::vector<int32_t> free_blocks_;
  std::vector<int32_t> ref_counts_;
  std::unordered_map<int64_t, SeqEntry> seqs_;
};

}  // namespace infersys
