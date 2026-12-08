#include "state/paged_kv_pool.h"

#include "core/status.h"

namespace infersys {

PagedKVPool::PagedKVPool(int64_t num_layers,
                         int64_t num_blocks,
                         int64_t block_size,
                         int64_t num_kv_heads,
                         int64_t head_dim,
                         CudaArenaAllocator& arena)
    : num_layers_(num_layers),
      num_blocks_(num_blocks),
      block_size_(block_size),
      num_kv_heads_(num_kv_heads),
      head_dim_(head_dim),
      ref_counts_(static_cast<size_t>(num_blocks), 0) {
  INFERSYS_CHECK(num_layers > 0 && num_blocks > 0 && block_size > 0,
                 "PagedKVPool dimensions must be positive");
  k_caches_.reserve(static_cast<size_t>(num_layers));
  v_caches_.reserve(static_cast<size_t>(num_layers));
  for (int64_t l = 0; l < num_layers; ++l) {
    k_caches_.push_back(arena.allocate_tensor(
        {num_blocks, block_size, num_kv_heads, head_dim}, DType::BF16));
    v_caches_.push_back(arena.allocate_tensor(
        {num_blocks, block_size, num_kv_heads, head_dim}, DType::BF16));
  }
  // Push block IDs in reverse so block 0 is popped first (deterministic testing!)
  free_blocks_.reserve(static_cast<size_t>(num_blocks));
  for (int64_t b = num_blocks - 1; b >= 0; --b) {
    free_blocks_.push_back(static_cast<int32_t>(b));
  }
}

int32_t PagedKVPool::pop_free_block() {
  INFERSYS_CHECK(!free_blocks_.empty(), "PagedKVPool out of free KV blocks!");
  int32_t bid = free_blocks_.back();
  free_blocks_.pop_back();
  ref_counts_[static_cast<size_t>(bid)] = 1;
  return bid;
}

bool PagedKVPool::has_sequence(int64_t seq_id) const {
  return seqs_.count(seq_id) > 0;
}

int64_t PagedKVPool::seq_len(int64_t seq_id) const {
  auto it = seqs_.find(seq_id);
  INFERSYS_CHECK(it != seqs_.end(), "Unknown seq_id: " << seq_id);
  return it->second.num_tokens;
}

const std::vector<int32_t>& PagedKVPool::block_table(int64_t seq_id) const {
  auto it = seqs_.find(seq_id);
  INFERSYS_CHECK(it != seqs_.end(), "Unknown seq_id: " << seq_id);
  return it->second.blocks;
}

int32_t PagedKVPool::block_ref_count(int32_t block_id) const {
  INFERSYS_CHECK(block_id >= 0 && block_id < num_blocks_,
                 "block_id out of range: " << block_id);
  return ref_counts_[static_cast<size_t>(block_id)];
}

// ============================================================================
// TODO(Lab2.1): Implement PagedKVPool block allocation, slot mapping & refcounts
// ============================================================================

int64_t PagedKVPool::blocks_needed_for(int64_t seq_id, int64_t num_new_tokens) const {
  // Hints:
  //   - Validate num_new_tokens >= 0.
  //   - If `seq_id` is not registered yet:
  //       total_blocks = (num_new_tokens + block_size_ - 1) / block_size_.
  //   - If `seq_id` already exists with `cur = entry.num_tokens` and `cur_blocks = entry.blocks.size()`:
  //       total_blocks_after = (cur + num_new_tokens + block_size_ - 1) / block_size_;
  //       needed = total_blocks_after - cur_blocks.
  (void)seq_id;
  (void)num_new_tokens;
  INFERSYS_TODO("Lab2.1", "Implement PagedKVPool::blocks_needed_for()");
}

bool PagedKVPool::can_allocate(int64_t seq_id, int64_t num_new_tokens) const {
  return blocks_needed_for(seq_id, num_new_tokens) <= num_free_blocks();
}

void PagedKVPool::allocate_sequence(int64_t seq_id,
                                    int64_t uncached_new_tokens,
                                    const std::vector<int32_t>& shared_blocks,
                                    int64_t cached_tokens) {
  // Hints:
  //   1. Validate `!has_sequence(seq_id)`, `cached_tokens == shared_blocks.size() * block_size_`
  //      (or `cached_tokens <= shared_blocks.size() * block_size_`), and `uncached_new_tokens >= 0`.
  //   2. Create `SeqEntry` initialized with `blocks = shared_blocks`, `num_tokens = cached_tokens`.
  //      (Note: caller / RadixPrefixCache already incremented ref_counts on `shared_blocks`;
  //       if `shared_blocks` is non-empty and ref_count == 0, guard with INFERSYS_CHECK!).
  //   3. Call `append_tokens(seq_id, uncached_new_tokens)` (or allocate needed blocks directly).
  (void)seq_id;
  (void)uncached_new_tokens;
  (void)shared_blocks;
  (void)cached_tokens;
  INFERSYS_TODO("Lab2.1", "Implement PagedKVPool::allocate_sequence()");
}

void PagedKVPool::append_tokens(int64_t seq_id, int64_t num_new_tokens) {
  // Hints:
  //   1. Look up `SeqEntry& entry = seqs_.at(seq_id)`.
  //   2. Compute `int64_t needed = blocks_needed_for(seq_id, num_new_tokens)`.
  //   3. Check `needed <= num_free_blocks()`.
  //   4. Pop `needed` blocks via `pop_free_block()` and append to `entry.blocks`.
  //   5. Advance `entry.num_tokens += num_new_tokens`.
  (void)seq_id;
  (void)num_new_tokens;
  INFERSYS_TODO("Lab2.1", "Implement PagedKVPool::append_tokens()");
}

std::vector<int32_t> PagedKVPool::get_slot_mapping(int64_t seq_id,
                                                   int64_t start_pos,
                                                   int64_t num_tokens) const {
  // Hints:
  //   - Validate `start_pos >= 0 && start_pos + num_tokens <= entry.num_tokens`.
  //   - For `i` in `0 .. num_tokens - 1`:
  //       int64_t logical_pos = start_pos + i;
  //       int32_t phys_block  = entry.blocks[logical_pos / block_size_];
  //       int32_t offset      = static_cast<int32_t>(logical_pos % block_size_);
  //       slot                = phys_block * static_cast<int32_t>(block_size_) + offset;
  (void)seq_id;
  (void)start_pos;
  (void)num_tokens;
  INFERSYS_TODO("Lab2.1", "Implement PagedKVPool::get_slot_mapping()");
}

void PagedKVPool::free_sequence(int64_t seq_id) {
  // Hints:
  //   - Look up `seq_id` in `seqs_`; if present, call `dec_block_ref(bid)` for every
  //     `bid` in `entry.blocks`, then `seqs_.erase(it)`.
  (void)seq_id;
  INFERSYS_TODO("Lab2.1", "Implement PagedKVPool::free_sequence()");
}

void PagedKVPool::truncate_sequence(int64_t seq_id, int64_t new_num_tokens) {
  // Hints (used by Lab 9 MTP Speculative Rollback):
  //   1. Validate `0 <= new_num_tokens <= entry.num_tokens`.
  //   2. `keep_blocks = (new_num_tokens + block_size_ - 1) / block_size_`.
  //   3. While `entry.blocks.size() > keep_blocks`, `dec_block_ref(entry.blocks.back())`
  //      and `entry.blocks.pop_back()`.
  //   4. `entry.num_tokens = new_num_tokens`.
  (void)seq_id;
  (void)new_num_tokens;
  INFERSYS_TODO("Lab9.2", "Implement PagedKVPool::truncate_sequence()");
}

void PagedKVPool::inc_block_ref(int32_t block_id) {
  // Hint: Validate bounds and `ref_counts_[block_id] >= 1`, then increment.
  (void)block_id;
  INFERSYS_TODO("Lab2.1", "Implement PagedKVPool::inc_block_ref()");
}

void PagedKVPool::dec_block_ref(int32_t block_id) {
  // Hint: Validate bounds and `ref_counts_[block_id] >= 1`; decrement, and if it
  // reaches 0, push `block_id` back onto `free_blocks_`.
  (void)block_id;
  INFERSYS_TODO("Lab2.1", "Implement PagedKVPool::dec_block_ref()");
}

}  // namespace infersys
