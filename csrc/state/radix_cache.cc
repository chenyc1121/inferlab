#include "state/radix_cache.h"

#include "core/status.h"

namespace infersys {

RadixPrefixCache::RadixPrefixCache(std::shared_ptr<PagedKVPool> kv_pool)
    : kv_pool_(std::move(kv_pool)), root_(std::make_unique<Node>()) {
  INFERSYS_CHECK(kv_pool_ != nullptr, "RadixPrefixCache requires non-null PagedKVPool");
}

RadixPrefixCache::~RadixPrefixCache() {
  if (root_) {
    release_subtree(root_.get());
  }
}

void RadixPrefixCache::release_subtree(Node* node) {
  for (auto& [_, child] : node->children) {
    release_subtree(child.get());
  }
  node->children.clear();
  if (node->block_id >= 0 && kv_pool_->block_ref_count(node->block_id) > 0) {
    kv_pool_->dec_block_ref(node->block_id);
  }
}

// ============================================================================
// TODO(Lab3.1): Implement Radix Tree prefix matching, insertion & LRU eviction
// ============================================================================

PrefixMatchResult RadixPrefixCache::match_prefix(
    const std::vector<int32_t>& prompt_tokens) {
  // Hints:
  //   1. If `prompt_tokens.size() <= 1`, return empty PrefixMatchResult.
  //   2. `int64_t bs = kv_pool_->block_size();`
  //      `int64_t max_blocks = (static_cast<int64_t>(prompt_tokens.size()) - 1) / bs;`
  //   3. Walk down from `root_.get()` block-by-block (`key = slice of bs tokens`):
  //        - If child exists: advance `++tick_`, update `child->last_access_tick = tick_`,
  //          `kv_pool_->inc_block_ref(child->block_id)`, append `child->block_id` to result.
  //        - Else: break.
  (void)prompt_tokens;
  INFERSYS_TODO("Lab3.1", "Implement RadixPrefixCache::match_prefix()");
}

void RadixPrefixCache::insert_prefix(const std::vector<int32_t>& tokens,
                                     const std::vector<int32_t>& block_ids,
                                     int32_t recurrent_ckpt_id) {
  // Hints:
  //   1. `int64_t bs = kv_pool_->block_size();`
  //      `int64_t num_full = std::min<int64_t>(tokens.size() / bs, block_ids.size());`
  //   2. Walk from `root_.get()` for `b` in `0 .. num_full - 1`:
  //        - If child for `key` already exists, update `last_access_tick = ++tick_` and continue.
  //        - If child does NOT exist, create `Node`, set `block_id = block_ids[b]`,
  //          `parent = cur`, `edge_key = key`, `last_access_tick = ++tick_`,
  //          call `kv_pool_->inc_block_ref(block_ids[b])`, and `++num_cached_blocks_`.
  (void)tokens;
  (void)block_ids;
  (void)recurrent_ckpt_id;
  INFERSYS_TODO("Lab3.1", "Implement RadixPrefixCache::insert_prefix()");
}

int64_t RadixPrefixCache::evict(int64_t num_blocks_needed) {
  // Hints:
  //   - Repeat while `evicted < num_blocks_needed`:
  //       1. Collect or find the leaf node (`node != root_.get() && node->children.empty()`)
  //          with `kv_pool_->block_ref_count(node->block_id) == 1` that has the
  //          SMALLEST `last_access_tick`.
  //       2. If no such evictable leaf exists, break!
  //       3. Call `kv_pool_->dec_block_ref(victim->block_id)`, `--num_cached_blocks_`,
  //          `++evicted`, and erase `victim` from `victim->parent->children`
  //          (which may turn `victim->parent` into a new evictable leaf in the next iteration!).
  (void)num_blocks_needed;
  INFERSYS_TODO("Lab3.1", "Implement RadixPrefixCache::evict()");
}

}  // namespace infersys
