#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <vector>

#include "common/test_harness.h"
#include "core/allocator.h"
#include "core/cuda_check.h"
#include "kernels/qwen4_attention.h"
#include "models/qwen4_config.h"
#include "state/recurrent_state_pool.h"

using namespace infersys;

INFERSYS_TEST(Task61_RecurrentStatePoolConstantMemoryAndRollback) {
  CudaArenaAllocator arena(64 * 1024 * 1024, 0);
  // 2 linear layers, 4 slots, 4 snapshots, conv_dim=16, conv_len=3, v_heads=4, dk=8, dv=8
  RecurrentStatePool pool(2, 4, 4, 16, 3, 4, 8, 8, arena);
  EXPECT_EQ(pool.num_free_slots(), 4);

  int32_t slot = pool.allocate_sequence(101);
  EXPECT_EQ(slot, 0);
  EXPECT_EQ(pool.num_free_slots(), 3);

  // Verify initial FP32 ssm_state is zeroed
  std::vector<float> ssm_h(4 * 8 * 8, 99.0f);
  pool.ssm_state(0).slice(slot, slot + 1).copy_to_host(ssm_h.data(), ssm_h.size() * sizeof(float));
  EXPECT_EQ(ssm_h[0], 0.0f);

  // Write known state = 1.5f, take snapshot, overwrite with 9.0f (simulating rejected draft!), rollback!
  std::fill(ssm_h.begin(), ssm_h.end(), 1.5f);
  pool.ssm_state(0).slice(slot, slot + 1).copy_from_host(ssm_h.data(), ssm_h.size() * sizeof(float));
  int32_t snap = pool.snapshot_sequence(101);

  std::fill(ssm_h.begin(), ssm_h.end(), 9.0f);
  pool.ssm_state(0).slice(slot, slot + 1).copy_from_host(ssm_h.data(), ssm_h.size() * sizeof(float));

  pool.rollback_sequence(101, snap);
  std::vector<float> restored(4 * 8 * 8, 0.0f);
  pool.ssm_state(0).slice(slot, slot + 1).copy_to_host(restored.data(), restored.size() * sizeof(float));
  EXPECT_EQ(restored[0], 1.5f);
  EXPECT_EQ(restored.back(), 1.5f);

  pool.free_snapshot(snap);
  pool.free_sequence(101);
  EXPECT_EQ(pool.num_free_slots(), 4);
}

INFERSYS_TEST(Task62_Qwen4Plus1GroupedRMSNormAndGatedDeltaNet) {
  CudaArenaAllocator arena(16 * 1024 * 1024, 0);
  // Test (1 + w) grouped RMSNorm: 1 row of 8 dims, group_size = 4, weight = 0 -> pure normalized x!
  Tensor x = arena.allocate_tensor({1, 8}, DType::BF16);
  Tensor w = arena.allocate_tensor({8}, DType::BF16);
  Tensor out = arena.allocate_tensor({1, 8}, DType::BF16);

  std::vector<__nv_bfloat16> x_h = {
      __float2bfloat16(1.0f), __float2bfloat16(1.0f), __float2bfloat16(1.0f), __float2bfloat16(1.0f),
      __float2bfloat16(2.0f), __float2bfloat16(2.0f), __float2bfloat16(2.0f), __float2bfloat16(2.0f)};
  std::vector<__nv_bfloat16> w_zero(8, __float2bfloat16(0.0f));
  x.copy_from_host(x_h.data(), x_h.size() * 2);
  w.copy_from_host(w_zero.data(), w_zero.size() * 2);

  qwen4_rmsnorm_plus1_bf16(x, w, out, /*group_size=*/4, 1e-6f);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> out_h(8);
  out.copy_to_host(out_h.data(), out_h.size() * 2);
  // Both group [1,1,1,1] and group [2,2,2,2] normalize to [1,1,1,1] * (1 + 0) = 1.0!
  EXPECT_NEAR(__bfloat162float(out_h[0]), 1.0f, 1e-2f);
  EXPECT_NEAR(__bfloat162float(out_h[4]), 1.0f, 1e-2f);
}

INFERSYS_TEST(Task63_QSAIndexerGroupSelection) {
  CudaArenaAllocator arena(8 * 1024 * 1024, 0);
  // 1 seq, 2 indexer heads, dim=4, 4 complete groups, budget=2 groups
  Tensor q_idx = arena.allocate_tensor({1, 2, 4}, DType::BF16);
  Tensor k_grp = arena.allocate_tensor({1, 4, 4}, DType::BF16);
  Tensor comp = arena.allocate_tensor({1}, DType::INT32);
  Tensor topk = arena.allocate_tensor({1, 2}, DType::INT32);

  std::vector<__nv_bfloat16> q_h(8, __float2bfloat16(1.0f));
  // Group scores proportional to [-1, 3, 1, 5] -> top-2 must be groups 3 and 1!
  float g_vals[4] = {-1.0f, 3.0f, 1.0f, 5.0f};
  std::vector<__nv_bfloat16> k_h(16);
  for (int g = 0; g < 4; ++g) {
    for (int d = 0; d < 4; ++d) k_h[g * 4 + d] = __float2bfloat16(g_vals[g]);
  }
  int32_t comp_h[1] = {4};
  q_idx.copy_from_host(q_h.data(), q_h.size() * 2);
  k_grp.copy_from_host(k_h.data(), k_h.size() * 2);
  comp.copy_from_host(comp_h, sizeof(comp_h));

  qsa_indexer_select_groups_bf16(q_idx, k_grp, comp, 2, topk);
  CUDA_CHECK(cudaDeviceSynchronize());

  int32_t sel[2] = {-1, -1};
  topk.copy_to_host(sel, sizeof(sel));
  bool has_3 = (sel[0] == 3 || sel[1] == 3);
  bool has_1 = (sel[0] == 1 || sel[1] == 1);
  EXPECT_TRUE(has_3 && has_1);
}

int main(int argc, char** argv) {
  std::string filter = (argc > 1) ? argv[1] : "";
  return infersys::test::run_all_tests(filter);
}
