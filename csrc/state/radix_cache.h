#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "state/paged_kv_pool.h"

namespace infersys {

struct PrefixMatchResult {
  int64_t matched_tokens = 0;
  std::vector<int32_t> matched_blocks;
  // Reserved for Stage 2 (Qwen4 Gated DeltaNet recurrent state checkpoint ID):
  int32_t recurrent_ckpt_id = -1;
};

// Block-granularity Radix Tree Prefix Cache with LRU leaf eviction.
//
// Ownership / refcount contract with PagedKVPool:
//   - When a full block is inserted into RadixPrefixCache, the cache increments
//     that physical block's ref_count (+1 cache retention ref).
//   - When `match_prefix()` matches cached blocks for a new active sequence,
//     it increments ref_count (+1 active sequence ref) on every matched block.
//   - Therefore a cached block has `ref_count == 1` iff NO active sequence is
//     currently using it (making leaf nodes with `ref_count == 1` safe to evict!).
class RadixPrefixCache {
 public:
  explicit RadixPrefixCache(std::shared_ptr<PagedKVPool> kv_pool);
  ~RadixPrefixCache();

  RadixPrefixCache(const RadixPrefixCache&) = delete;
  RadixPrefixCache& operator=(const RadixPrefixCache&) = delete;

  // --- TODO(Lab3.1): Implement in csrc/state/radix_cache.cc ---

  // Match longest cached prefix of full blocks, ALWAYS leaving at least 1 token
  // uncached (`max_matchable_blocks = (prompt_tokens.size() - 1) / block_size`)
  // so the forward pass has >= 1 query token to produce next-token logits!
  // Increments `kv_pool_->inc_block_ref(bid)` on each returned block and updates LRU ticks.
  PrefixMatchResult match_prefix(const std::vector<int32_t>& prompt_tokens);

  // Insert full blocks (`num_full = min(tokens.size() / block_size, block_ids.size())`)
  // into the tree. For newly created tree nodes, calls `kv_pool_->inc_block_ref(bid)`.
  void insert_prefix(const std::vector<int32_t>& tokens,
                     const std::vector<int32_t>& block_ids,
                     int32_t recurrent_ckpt_id = -1);

  // Evict unpinned leaf nodes (`kv_pool_->block_ref_count(bid) == 1`) in LRU order
  // until at least `num_blocks_needed` physical blocks are freed (or none evictable).
  // Returns actual number of blocks evicted.
  int64_t evict(int64_t num_blocks_needed);

  int64_t num_cached_blocks() const { return num_cached_blocks_; }

 private:
  struct Node {
    int32_t block_id = -1;
    uint64_t last_access_tick = 0;
    int32_t recurrent_ckpt_id = -1;
    Node* parent = nullptr;
    std::vector<int32_t> edge_key;  // block_size token IDs leading to this node
    std::map<std::vector<int32_t>, std::unique_ptr<Node>> children;
  };

  void release_subtree(Node* node);

  std::shared_ptr<PagedKVPool> kv_pool_;
  std::unique_ptr<Node> root_;
  uint64_t tick_ = 0;
  int64_t num_cached_blocks_ = 0;
};

}  // namespace infersys
