#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <vector>

#include "common/test_harness.h"
#include "core/allocator.h"
#include "core/cuda_check.h"
#include "kernels/attention_naive.h"
#include "kernels/elementwise.h"
#include "kernels/sampling.h"

using namespace infersys;

INFERSYS_TEST(Task11_RMSNormAndSwiGLUAndResidual) {
  CudaArenaAllocator arena(4 * 1024 * 1024, 0);

  // RMSNorm on [2, 4]
  std::vector<__nv_bfloat16> x_h = {
      __float2bfloat16(1.0f), __float2bfloat16(2.0f), __float2bfloat16(3.0f), __float2bfloat16(4.0f),
      __float2bfloat16(-1.0f), __float2bfloat16(1.0f), __float2bfloat16(-1.0f), __float2bfloat16(1.0f)};
  std::vector<__nv_bfloat16> w_h = {
      __float2bfloat16(1.0f), __float2bfloat16(0.5f), __float2bfloat16(2.0f), __float2bfloat16(1.0f)};

  Tensor x = arena.allocate_tensor({2, 4}, DType::BF16);
  Tensor w = arena.allocate_tensor({4}, DType::BF16);
  Tensor out = arena.allocate_tensor({2, 4}, DType::BF16);
  x.copy_from_host(x_h.data(), x_h.size() * 2);
  w.copy_from_host(w_h.data(), w_h.size() * 2);

  rmsnorm_bf16(x, w, out, 1e-6f);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> out_h(8);
  out.copy_to_host(out_h.data(), 16);
  // Row 1: [-1, 1, -1, 1] -> mean_sq = 1.0 -> inv_rms = 1.0
  EXPECT_NEAR(__bfloat162float(out_h[4]), -1.0f, 1e-2f);
  EXPECT_NEAR(__bfloat162float(out_h[5]), 0.5f, 1e-2f);
  EXPECT_NEAR(__bfloat162float(out_h[6]), -2.0f, 1e-2f);

  // SwiGLU + Residual
  Tensor g = arena.allocate_tensor({1, 4}, DType::BF16);
  Tensor u = arena.allocate_tensor({1, 4}, DType::BF16);
  Tensor s = arena.allocate_tensor({1, 4}, DType::BF16);
  g.copy_from_host(x_h.data(), 8);
  u.copy_from_host(w_h.data(), 8);
  swiglu_bf16(g, u, s);
  residual_add_inplace_bf16(s, u);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> s_h(4);
  s.copy_to_host(s_h.data(), 8);
  float g0 = __bfloat162float(x_h[0]);
  float u0 = __bfloat162float(w_h[0]);
  float expected0 = (g0 / (1.0f + std::exp(-g0))) * u0 + u0;
  EXPECT_NEAR(__bfloat162float(s_h[0]), expected0, 2e-2f);
}

INFERSYS_TEST(Task12_NaiveKVAppendAndCausalGQA) {
  CudaArenaAllocator arena(4 * 1024 * 1024, 0);
  // 2 tokens, 4 Q heads, 2 KV heads, head_dim = 4
  Tensor q = arena.allocate_tensor({2, 4, 4}, DType::BF16);
  Tensor k = arena.allocate_tensor({2, 2, 4}, DType::BF16);
  Tensor v = arena.allocate_tensor({2, 2, 4}, DType::BF16);
  Tensor k_cache = arena.allocate_tensor({8, 2, 4}, DType::BF16);
  Tensor v_cache = arena.allocate_tensor({8, 2, 4}, DType::BF16);
  Tensor out = arena.allocate_tensor({2, 4, 4}, DType::BF16);

  std::vector<__nv_bfloat16> q_h(32, __float2bfloat16(0.5f));
  std::vector<__nv_bfloat16> k_h(16, __float2bfloat16(0.5f));
  std::vector<__nv_bfloat16> v_h(16);
  // Token 0 V = 1.0, Token 1 V = 3.0
  for (int i = 0; i < 8; ++i) v_h[i] = __float2bfloat16(1.0f);
  for (int i = 8; i < 16; ++i) v_h[i] = __float2bfloat16(3.0f);

  q.copy_from_host(q_h.data(), q_h.size() * 2);
  k.copy_from_host(k_h.data(), k_h.size() * 2);
  v.copy_from_host(v_h.data(), v_h.size() * 2);

  append_naive_kv_cache_bf16(k, v, k_cache, v_cache, /*start_pos=*/0);
  causal_gqa_attention_naive_bf16(q, k_cache, v_cache, out, /*start_pos=*/0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> out_h(32);
  out.copy_to_host(out_h.data(), out_h.size() * 2);
  // Token 0 only sees Token 0 -> output must be 1.0
  EXPECT_NEAR(__bfloat162float(out_h[0]), 1.0f, 1e-2f);
  // Token 1 sees identical keys for Token 0 & 1 -> average of 1.0 and 3.0 = 2.0!
  EXPECT_NEAR(__bfloat162float(out_h[16]), 2.0f, 1e-2f);
}

INFERSYS_TEST(Task13_ArgmaxSample) {
  CudaArenaAllocator arena(1024 * 1024, 0);
  Tensor logits = arena.allocate_tensor({2, 5}, DType::BF16);
  Tensor ids = arena.allocate_tensor({2}, DType::INT32);

  std::vector<__nv_bfloat16> l_h = {
      __float2bfloat16(0.1f), __float2bfloat16(2.5f), __float2bfloat16(1.2f),
      __float2bfloat16(2.5f), __float2bfloat16(-1.0f),
      __float2bfloat16(-3.0f), __float2bfloat16(-2.0f), __float2bfloat16(-1.0f),
      __float2bfloat16(-0.5f), __float2bfloat16(-0.1f)};
  logits.copy_from_host(l_h.data(), l_h.size() * 2);

  argmax_sample_bf16(logits, ids);
  CUDA_CHECK(cudaDeviceSynchronize());

  int32_t out_ids[2] = {-1, -1};
  ids.copy_to_host(out_ids, sizeof(out_ids));
  EXPECT_EQ(out_ids[0], 1);  // Tie between idx 1 and 3 -> smallest index 1
  EXPECT_EQ(out_ids[1], 4);
}

int main(int argc, char** argv) {
  std::string filter = (argc > 1) ? argv[1] : "";
  return infersys::test::run_all_tests(filter);
}
