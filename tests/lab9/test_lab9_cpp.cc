#include <vector>

#include "common/test_harness.h"
#include "core/allocator.h"
#include "state/paged_kv_pool.h"
#include "state/recurrent_state_pool.h"

using namespace infersys;

INFERSYS_TEST(Task92_PagedKVTruncateAndRecurrentRollbackCoordination) {
  CudaArenaAllocator arena(32 * 1024 * 1024, 0);
  // block_size = 4: sequence starts at 3 tokens (1 block), verify adds 4 tokens -> 7 tokens (2 blocks)
  PagedKVPool kv_pool(1, 16, 4, 2, 8, arena);
  RecurrentStatePool rec_pool(1, 4, 4, 8, 3, 2, 4, 4, arena);

  kv_pool.allocate_sequence(77, 3);
  int32_t slot = rec_pool.allocate_sequence(77);
  EXPECT_EQ(kv_pool.num_free_blocks(), 15);

  std::vector<float> pre_ssm(2 * 4 * 4, 3.25f);
  rec_pool.ssm_state(0).slice(slot, slot + 1).copy_from_host(
      pre_ssm.data(), pre_ssm.size() * sizeof(float));
  int32_t snap = rec_pool.snapshot_sequence(77);

  // Simulate speculative verify appending 4 tokens (crosses block boundary -> allocates 2nd block!)
  kv_pool.append_tokens(77, 4);
  EXPECT_EQ(kv_pool.seq_len(77), 7);
  EXPECT_EQ(kv_pool.num_free_blocks(), 14);

  std::vector<float> polluted_ssm(2 * 4 * 4, -99.0f);
  rec_pool.ssm_state(0).slice(slot, slot + 1).copy_from_host(
      polluted_ssm.data(), polluted_ssm.size() * sizeof(float));

  // Suppose 0 of 3 draft tokens were accepted -> only 1 bonus token kept (new_len = 4, fits in 1 block!)
  kv_pool.truncate_sequence(77, 4);
  rec_pool.rollback_sequence(77, snap);
  rec_pool.free_snapshot(snap);

  // 2nd KV block must be freed back to pool, and recurrent state restored to 3.25f!
  EXPECT_EQ(kv_pool.seq_len(77), 4);
  EXPECT_EQ(kv_pool.num_free_blocks(), 15);

  std::vector<float> check_ssm(2 * 4 * 4, 0.0f);
  rec_pool.ssm_state(0).slice(slot, slot + 1).copy_to_host(
      check_ssm.data(), check_ssm.size() * sizeof(float));
  EXPECT_EQ(check_ssm[0], 3.25f);
}

int main(int argc, char** argv) {
  std::string filter = (argc > 1) ? argv[1] : "";
  return infersys::test::run_all_tests(filter);
}
