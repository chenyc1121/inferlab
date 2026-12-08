#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <vector>

#include "common/test_harness.h"
#include "core/allocator.h"
#include "core/cuda_check.h"
#include "kernels/gemm.h"
#include "kernels/moe_kernels.h"

using namespace infersys;

INFERSYS_TEST(Task71_MoETopKSoftmaxRouterAndDispatch) {
  CublasLtHandle cublas;
  CudaArenaAllocator arena(16 * 1024 * 1024, 0);
  CudaArenaAllocator scratch(16 * 1024 * 1024, 0);

  // 2 tokens, hidden=16, 4 experts, top_k=2
  Tensor x = arena.allocate_tensor({2, 16}, DType::BF16);
  Tensor gw = arena.allocate_tensor({4, 16}, DType::BF16);
  Tensor top_idx = arena.allocate_tensor({2, 2}, DType::INT32);
  Tensor top_w = arena.allocate_tensor({2, 2}, DType::FP32);

  std::vector<__nv_bfloat16> x_h(32, __float2bfloat16(0.5f));
  std::vector<__nv_bfloat16> gw_h(64, __float2bfloat16(0.0f));
  // Make expert 3 strongest, expert 1 second strongest for positive input!
  for (int d = 0; d < 16; ++d) {
    gw_h[1 * 16 + d] = __float2bfloat16(0.5f);
    gw_h[3 * 16 + d] = __float2bfloat16(1.0f);
  }
  x.copy_from_host(x_h.data(), x_h.size() * 2);
  gw.copy_from_host(gw_h.data(), gw_h.size() * 2);

  moe_topk_softmax_router_bf16(cublas, x, gw, top_idx, top_w, 2, /*norm_topk_prob=*/true, scratch);

  Tensor perm_tok = arena.allocate_tensor({4}, DType::INT32);
  Tensor perm_k = arena.allocate_tensor({4}, DType::INT32);
  Tensor offsets = arena.allocate_tensor({5}, DType::INT32);
  moe_build_expert_dispatch(top_idx, 4, perm_tok, perm_k, offsets);
  CUDA_CHECK(cudaDeviceSynchronize());

  int32_t idx_h[4] = {0};
  float w_h[4] = {0.0f};
  int32_t off_h[5] = {0};
  top_idx.copy_to_host(idx_h, sizeof(idx_h));
  top_w.copy_to_host(w_h, sizeof(w_h));
  offsets.copy_to_host(off_h, sizeof(off_h));

  EXPECT_EQ(idx_h[0], 3);
  EXPECT_EQ(idx_h[1], 1);
  EXPECT_NEAR(w_h[0] + w_h[1], 1.0f, 1e-2f);
  // Experts 1 and 3 each receive 2 tokens; experts 0 and 2 receive 0 tokens
  EXPECT_EQ(off_h[1] - off_h[0], 0);
  EXPECT_EQ(off_h[2] - off_h[1], 2);
  EXPECT_EQ(off_h[3] - off_h[2], 0);
  EXPECT_EQ(off_h[4] - off_h[3], 2);
}

INFERSYS_TEST(Task72_HyperConnectionMixAndInject) {
  CudaArenaAllocator arena(4 * 1024 * 1024, 0);
  // 1 token, hc_count=2, hidden=4 -> hyper dim = 8
  Tensor normed = arena.allocate_tensor({1, 8}, DType::BF16);
  Tensor mix_logits = arena.allocate_tensor({1, 8}, DType::BF16);
  Tensor mixed = arena.allocate_tensor({1, 4}, DType::BF16);

  std::vector<__nv_bfloat16> n_h(8, __float2bfloat16(2.0f));
  std::vector<__nv_bfloat16> z_h(8, __float2bfloat16(0.0f));  // sigmoid(0) = 0.5
  normed.copy_from_host(n_h.data(), n_h.size() * 2);
  mix_logits.copy_from_host(z_h.data(), z_h.size() * 2);

  qwen4_hyper_mix_streams_bf16(normed, mix_logits, 2, mixed);

  Tensor inj_logits = arena.allocate_tensor({1, 2}, DType::BF16);
  std::vector<__nv_bfloat16> iz_h(2, __float2bfloat16(0.0f));  // 2 * sigmoid(0) = 1.0!
  inj_logits.copy_from_host(iz_h.data(), iz_h.size() * 2);
  qwen4_hyper_inject_inplace_bf16(normed, mixed, inj_logits, 2);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> m_out(4), h_out(8);
  mixed.copy_to_host(m_out.data(), m_out.size() * 2);
  normed.copy_to_host(h_out.data(), h_out.size() * 2);
  // mean(0.5 * 2.0, 0.5 * 2.0) = 1.0; injected: 2.0 + 1.0 * 1.0 = 3.0!
  EXPECT_NEAR(__bfloat162float(m_out[0]), 1.0f, 1e-2f);
  EXPECT_NEAR(__bfloat162float(h_out[0]), 3.0f, 1e-2f);
}

int main(int argc, char** argv) {
  std::string filter = (argc > 1) ? argv[1] : "";
  return infersys::test::run_all_tests(filter);
}
