#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <vector>

#include "common/test_harness.h"
#include "core/allocator.h"
#include "core/cuda_check.h"
#include "kernels/elementwise.h"
#include "kernels/fused_ops.h"

using namespace infersys;

INFERSYS_TEST(Task41_FusedAddRMSNormMatchesUnfused) {
  CudaArenaAllocator arena(8 * 1024 * 1024, 0);
  const int rows = 4, dim = 128;

  std::vector<__nv_bfloat16> h_init(rows * dim), r_init(rows * dim), w_init(dim);
  for (int i = 0; i < rows * dim; ++i) {
    h_init[i] = __float2bfloat16(0.1f * static_cast<float>((i % 11) - 5));
    r_init[i] = __float2bfloat16(0.2f * static_cast<float>((i % 7) - 3));
  }
  for (int i = 0; i < dim; ++i) {
    w_init[i] = __float2bfloat16(0.5f + 0.01f * static_cast<float>(i % 13));
  }

  Tensor h = arena.allocate_tensor({rows, dim}, DType::BF16);
  Tensor r_ref = arena.allocate_tensor({rows, dim}, DType::BF16);
  Tensor r_fused = arena.allocate_tensor({rows, dim}, DType::BF16);
  Tensor w = arena.allocate_tensor({dim}, DType::BF16);
  Tensor out_ref = arena.allocate_tensor({rows, dim}, DType::BF16);
  Tensor out_fused = arena.allocate_tensor({rows, dim}, DType::BF16);

  h.copy_from_host(h_init.data(), h_init.size() * 2);
  r_ref.copy_from_host(r_init.data(), r_init.size() * 2);
  r_fused.copy_from_host(r_init.data(), r_init.size() * 2);
  w.copy_from_host(w_init.data(), w_init.size() * 2);

  // Unfused baseline
  residual_add_inplace_bf16(r_ref, h);
  rmsnorm_bf16(r_ref, w, out_ref, 1e-6f);

  // Fused single-pass kernel
  fused_add_rmsnorm_bf16(h, r_fused, w, out_fused, 1e-6f);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> o1(rows * dim), o2(rows * dim), rf1(rows * dim), rf2(rows * dim);
  out_ref.copy_to_host(o1.data(), o1.size() * 2);
  out_fused.copy_to_host(o2.data(), o2.size() * 2);
  r_ref.copy_to_host(rf1.data(), rf1.size() * 2);
  r_fused.copy_to_host(rf2.data(), rf2.size() * 2);

  for (int i = 0; i < rows * dim; ++i) {
    EXPECT_NEAR(__bfloat162float(rf1[i]), __bfloat162float(rf2[i]), 1e-3f);
    EXPECT_NEAR(__bfloat162float(o1[i]), __bfloat162float(o2[i]), 1e-2f);
  }
}

INFERSYS_TEST(Task41_FusedQKNormRopeCacheSkipsNegativeSlot) {
  CudaArenaAllocator arena(8 * 1024 * 1024, 0);
  // 2 tokens: token 0 writes to slot 3, token 1 has slot = -1 (CUDA Graph padding!)
  Tensor q = arena.allocate_tensor({2, 4, 32}, DType::BF16);
  Tensor k = arena.allocate_tensor({2, 2, 32}, DType::BF16);
  Tensor v = arena.allocate_tensor({2, 2, 32}, DType::BF16);
  Tensor qnw = arena.allocate_tensor({32}, DType::BF16);
  Tensor knw = arena.allocate_tensor({32}, DType::BF16);
  Tensor pos = arena.allocate_tensor({2}, DType::INT32);
  Tensor slots = arena.allocate_tensor({2}, DType::INT32);
  Tensor q_out = arena.allocate_tensor({2, 4, 32}, DType::BF16);
  Tensor k_pool = arena.allocate_tensor({4, 4, 2, 32}, DType::BF16);
  Tensor v_pool = arena.allocate_tensor({4, 4, 2, 32}, DType::BF16);

  CUDA_CHECK(cudaMemset(k_pool.data_ptr(), 0, k_pool.nbytes()));
  CUDA_CHECK(cudaMemset(v_pool.data_ptr(), 0, v_pool.nbytes()));

  std::vector<__nv_bfloat16> ones_q(2 * 4 * 32, __float2bfloat16(1.0f));
  std::vector<__nv_bfloat16> ones_kv(2 * 2 * 32, __float2bfloat16(2.0f));
  std::vector<__nv_bfloat16> ones_w(32, __float2bfloat16(1.0f));
  int32_t pos_h[2] = {5, 0};
  int32_t slot_h[2] = {3, -1};

  q.copy_from_host(ones_q.data(), ones_q.size() * 2);
  k.copy_from_host(ones_kv.data(), ones_kv.size() * 2);
  v.copy_from_host(ones_kv.data(), ones_kv.size() * 2);
  qnw.copy_from_host(ones_w.data(), ones_w.size() * 2);
  knw.copy_from_host(ones_w.data(), ones_w.size() * 2);
  pos.copy_from_host(pos_h, sizeof(pos_h));
  slots.copy_from_host(slot_h, sizeof(slot_h));

  fused_qknorm_rope_cache_bf16(
      q, k, v, qnw, knw, pos, slots, q_out, k_pool, v_pool, 1e-6f, 1000000.0f, true);
  CUDA_CHECK(cudaDeviceSynchronize());

  // Verify slot 0 was NOT touched by dummy token 1, while slot 3 WAS written by token 0!
  std::vector<__nv_bfloat16> vp_h(4 * 4 * 2 * 32);
  v_pool.copy_to_host(vp_h.data(), vp_h.size() * 2);
  EXPECT_EQ(__bfloat162float(vp_h[0]), 0.0f);
  EXPECT_EQ(__bfloat162float(vp_h[3 * 2 * 32]), 2.0f);
}

int main(int argc, char** argv) {
  std::string filter = (argc > 1) ? argv[1] : "";
  return infersys::test::run_all_tests(filter);
}
