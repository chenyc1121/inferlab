#include <vector>

#include "common/test_harness.h"
#include "core/allocator.h"
#include "scheduler/scheduler.h"
#include "state/paged_kv_pool.h"
#include "state/radix_cache.h"

using namespace infersys;

INFERSYS_TEST(Task31_RadixPrefixCacheMatchPinAndLRUEvict) {
  CudaArenaAllocator arena(16 * 1024 * 1024, 0);
  // block_size = 4, 8 blocks total
  auto pool = std::make_shared<PagedKVPool>(1, 8, 4, 2, 8, arena);
  RadixPrefixCache cache(pool);

  // Request A has 9 tokens -> 3 blocks [0, 1, 2], first 2 blocks (8 tokens) are full
  std::vector<int32_t> toks_a = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  pool->allocate_sequence(1, 9);
  cache.insert_prefix(toks_a, pool->block_table(1));
  EXPECT_EQ(cache.num_cached_blocks(), 2);
  pool->free_sequence(1);
  // Blocks 0 & 1 retained by RadixPrefixCache (ref_count == 1), block 2 freed -> 6 free blocks
  EXPECT_EQ(pool->num_free_blocks(), 6);

  // Exact same 8-token prompt must leave >= 1 uncached token -> matches only 1 block (4 tokens)!
  std::vector<int32_t> exact_8 = {1, 2, 3, 4, 5, 6, 7, 8};
  auto m1 = cache.match_prefix(exact_8);
  EXPECT_EQ(m1.matched_tokens, 4);
  EXPECT_EQ(m1.matched_blocks.size(), 1ULL);
  EXPECT_EQ(pool->block_ref_count(m1.matched_blocks[0]), 2);  // Pinned!

  // Evicting 1 block must evict unpinned leaf block 1, NOT pinned block 0!
  int64_t evicted = cache.evict(1);
  EXPECT_EQ(evicted, 1);
  EXPECT_EQ(pool->num_free_blocks(), 7);
  EXPECT_EQ(pool->block_ref_count(m1.matched_blocks[0]), 2);

  // Release active sequence reference on block 0 -> now block 0 becomes evictable
  pool->dec_block_ref(m1.matched_blocks[0]);
  EXPECT_EQ(cache.evict(1), 1);
  EXPECT_EQ(pool->num_free_blocks(), 8);
}

INFERSYS_TEST(Task32_SchedulerChunkedPrefillAndContinuousBatching) {
  CudaArenaAllocator arena(16 * 1024 * 1024, 0);
  auto pool = std::make_shared<PagedKVPool>(1, 32, 4, 2, 8, arena);
  auto cache = std::make_shared<RadixPrefixCache>(pool);

  SchedulerConfig cfg;
  cfg.max_num_seqs = 4;
  cfg.max_num_batched_tokens = 5;  // Tight token budget of 5 tokens/step!
  cfg.enable_chunked_prefill = true;
  cfg.enable_prefix_caching = true;
  Scheduler sched(cfg, pool, cache);

  // Req 1: short 3-token prompt, generate 2 tokens
  int64_t r1 = sched.add_request({10, 11, 12}, SamplingParams{2, -1, false});
  // Req 2: long 9-token prompt, generate 1 token
  int64_t r2 = sched.add_request({20, 21, 22, 23, 24, 25, 26, 27, 28},
                                 SamplingParams{1, -1, false});

  // Step 1 (budget 5): Req 1 takes 3 tokens (completes prefill -> emit=true),
  //                    Req 2 takes remaining 2 tokens (chunk [0..2) -> emit=false!)
  auto s1 = sched.schedule_next_step();
  EXPECT_EQ(s1.scheduled_seqs.size(), 2ULL);
  EXPECT_EQ(s1.scheduled_seqs[0].seq_id, r1);
  EXPECT_EQ(s1.scheduled_seqs[0].token_ids.size(), 3ULL);
  EXPECT_TRUE(s1.emit_token[0]);
  EXPECT_EQ(s1.scheduled_seqs[1].seq_id, r2);
  EXPECT_EQ(s1.scheduled_seqs[1].token_ids.size(), 2ULL);
  EXPECT_TRUE(!s1.emit_token[1]);

  auto e1 = sched.update_after_step(s1, {100, 999});
  EXPECT_EQ(e1.size(), 1ULL);
  EXPECT_EQ(e1[0].first, r1);
  EXPECT_EQ(e1[0].second, 100);

  // Step 2 (budget 5): Req 1 decodes 1 token (finishes 2nd token -> FINISHED!),
  //                    Req 2 prefills next 4 tokens ([2..6) -> emit=false!)
  auto s2 = sched.schedule_next_step();
  EXPECT_EQ(s2.scheduled_seqs.size(), 2ULL);
  EXPECT_EQ(s2.scheduled_seqs[0].token_ids.size(), 1ULL);
  EXPECT_TRUE(s2.emit_token[0]);
  EXPECT_EQ(s2.scheduled_seqs[1].token_ids.size(), 4ULL);
  EXPECT_TRUE(!s2.emit_token[1]);

  auto e2 = sched.update_after_step(s2, {101, 999});
  EXPECT_EQ(e2.size(), 1ULL);
  EXPECT_EQ(sched.get_request(r1).status, SequenceStatus::FINISHED);

  // Step 3 (budget 5): Req 2 prefills remaining 3 tokens ([6..9) -> emit=true -> FINISHED!)
  auto s3 = sched.schedule_next_step();
  EXPECT_EQ(s3.scheduled_seqs.size(), 1ULL);
  EXPECT_EQ(s3.scheduled_seqs[0].seq_id, r2);
  EXPECT_EQ(s3.scheduled_seqs[0].token_ids.size(), 3ULL);
  EXPECT_TRUE(s3.emit_token[0]);

  auto e3 = sched.update_after_step(s3, {200});
  EXPECT_EQ(e3.size(), 1ULL);
  EXPECT_EQ(e3[0].second, 200);
  EXPECT_TRUE(!sched.has_unfinished_requests());
}

int main(int argc, char** argv) {
  std::string filter = (argc > 1) ? argv[1] : "";
  return infersys::test::run_all_tests(filter);
}
