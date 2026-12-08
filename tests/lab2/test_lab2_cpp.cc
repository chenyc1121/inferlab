#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <vector>

#include "common/test_harness.h"
#include "core/allocator.h"
#include "core/cuda_check.h"
#include "kernels/paged_attention.h"
#include "state/paged_kv_pool.h"
#include "state/state_manager.h"

using namespace infersys;

INFERSYS_TEST(Task21_PagedKVPoolAllocationSlackAndRefcount) {
  CudaArenaAllocator arena(16 * 1024 * 1024, 0);
  // 2 layers, 8 blocks, block_size = 4, 2 kv_heads, head_dim = 8
  PagedKVPool pool(2, 8, 4, 2, 8, arena);
  EXPECT_EQ(pool.num_free_blocks(), 8);

  // Allocate seq 100 with 5 tokens -> needs ceil(5/4) = 2 blocks (blocks 0 and 1; 3 slots left in block 1)
  EXPECT_EQ(pool.blocks_needed_for(100, 5), 2);
  pool.allocate_sequence(100, 5);
  EXPECT_EQ(pool.num_free_blocks(), 6);
  EXPECT_EQ(pool.seq_len(100), 5);

  // Appending 3 more tokens fits entirely in tail block slack -> 0 new blocks!
  EXPECT_EQ(pool.blocks_needed_for(100, 3), 0);
  pool.append_tokens(100, 3);
  EXPECT_EQ(pool.num_free_blocks(), 6);
  EXPECT_EQ(pool.seq_len(100), 8);

  // Appending 1 more token crosses boundary -> 1 new block (block 2)
  EXPECT_EQ(pool.blocks_needed_for(100, 1), 1);
  pool.append_tokens(100, 1);
  EXPECT_EQ(pool.num_free_blocks(), 5);

  auto slots = pool.get_slot_mapping(100, 3, 3);  // logical pos 3, 4, 5
  EXPECT_EQ(slots.size(), 3ULL);
  EXPECT_EQ(slots[0], 0 * 4 + 3);  // block 0, offset 3
  EXPECT_EQ(slots[1], 1 * 4 + 0);  // block 1, offset 0
  EXPECT_EQ(slots[2], 1 * 4 + 1);  // block 1, offset 1

  // Reference counting (simulate Prefix Cache pinning block 0)
  pool.inc_block_ref(0);
  EXPECT_EQ(pool.block_ref_count(0), 2);
  pool.free_sequence(100);
  // Blocks 1 and 2 freed (free count: 5 + 2 = 7), block 0 still pinned (ref_count == 1)!
  EXPECT_EQ(pool.num_free_blocks(), 7);
  EXPECT_EQ(pool.block_ref_count(0), 1);
  pool.dec_block_ref(0);
  EXPECT_EQ(pool.num_free_blocks(), 8);
}

INFERSYS_TEST(Task22_HybridStateManagerBuildForwardBatch) {
  CudaArenaAllocator arena(16 * 1024 * 1024, 0);
  auto pool = std::make_shared<PagedKVPool>(1, 16, 4, 2, 8, arena);
  HybridStateManager mgr(pool);

  pool->allocate_sequence(1, 5);  // 2 blocks
  pool->allocate_sequence(2, 3);  // 1 block

  // Mixed step: seq 1 decodes 1 token at start_pos=4, seq 2 prefills 3 tokens at start_pos=0
  std::vector<SequenceStepInput> inputs = {
      SequenceStepInput{1, 4, {42}},
      SequenceStepInput{2, 0, {10, 11, 12}},
  };
  ForwardBatch batch = mgr.build_forward_batch(inputs, arena);
  EXPECT_EQ(batch.num_seqs, 2);
  EXPECT_EQ(batch.total_tokens, 4);
  EXPECT_TRUE(!batch.is_decode_only);
  EXPECT_EQ(batch.max_blocks_per_seq, 2);

  int32_t cu_h[3] = {0};
  batch.cu_seqlens_q.copy_to_host(cu_h, sizeof(cu_h));
  EXPECT_EQ(cu_h[0], 0);
  EXPECT_EQ(cu_h[1], 1);
  EXPECT_EQ(cu_h[2], 4);
}

INFERSYS_TEST(Task23_PagedScatterAndDecodeAttention) {
  CudaArenaAllocator arena(16 * 1024 * 1024, 0);
  // Non-contiguous physical blocks: block 5 (tokens 0..1) and block 2 (token 2), block_size=2
  Tensor k_pool = arena.allocate_tensor({8, 2, 2, 4}, DType::BF16);
  Tensor v_pool = arena.allocate_tensor({8, 2, 2, 4}, DType::BF16);

  Tensor k_in = arena.allocate_tensor({3, 2, 4}, DType::BF16);
  Tensor v_in = arena.allocate_tensor({3, 2, 4}, DType::BF16);
  std::vector<__nv_bfloat16> k_h(24, __float2bfloat16(0.5f));
  std::vector<__nv_bfloat16> v_h(24);
  for (int t = 0; t < 3; ++t) {
    for (int i = 0; i < 8; ++i) {
      v_h[t * 8 + i] = __float2bfloat16(static_cast<float>((t + 1) * 2));  // 2.0, 4.0, 6.0
    }
  }
  k_in.copy_from_host(k_h.data(), k_h.size() * 2);
  v_in.copy_from_host(v_h.data(), v_h.size() * 2);

  // Slots in block 5 (5*2+0=10, 5*2+1=11) and block 2 (2*2+0=4)
  int32_t slots_h[3] = {10, 11, 4};
  Tensor slots = arena.allocate_tensor({3}, DType::INT32);
  slots.copy_from_host(slots_h, sizeof(slots_h));

  reshape_and_cache_kv_bf16(k_in, v_in, k_pool, v_pool, slots);

  // Decode query [1, 4, 4] (4 Q heads, 2 KV heads) against block_table [5, 2], seq_len = 3
  Tensor q = arena.allocate_tensor({1, 4, 4}, DType::BF16);
  std::vector<__nv_bfloat16> q_h(16, __float2bfloat16(0.5f));
  q.copy_from_host(q_h.data(), q_h.size() * 2);

  int32_t bt_h[2] = {5, 2};
  int32_t sl_h[1] = {3};
  Tensor bt = arena.allocate_tensor({1, 2}, DType::INT32);
  Tensor sl = arena.allocate_tensor({1}, DType::INT32);
  bt.copy_from_host(bt_h, sizeof(bt_h));
  sl.copy_from_host(sl_h, sizeof(sl_h));

  Tensor out = arena.allocate_tensor({1, 4, 4}, DType::BF16);
  paged_decode_attention_bf16(q, k_pool, v_pool, out, bt, sl);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> out_h(16);
  out.copy_to_host(out_h.data(), out_h.size() * 2);
  // Uniform keys => uniform softmax weights over [2.0, 4.0, 6.0] => average = 4.0!
  EXPECT_NEAR(__bfloat162float(out_h[0]), 4.0f, 2e-2f);
}

int main(int argc, char** argv) {
  std::string filter = (argc > 1) ? argv[1] : "";
  return infersys::test::run_all_tests(filter);
}
