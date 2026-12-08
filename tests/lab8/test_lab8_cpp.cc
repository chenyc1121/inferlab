#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <vector>

#include "common/test_harness.h"
#include "core/allocator.h"
#include "core/cuda_check.h"
#include "kernels/ple_kernels.h"

using namespace infersys;

INFERSYS_TEST(Task82_PLEGatedValuesSignedSqrtFormula) {
  CudaArenaAllocator arena(4 * 1024 * 1024, 0);
  // 1 token, hc_count = 2, hidden_size = 4
  Tensor k_norm = arena.allocate_tensor({1, 8}, DType::BF16);
  Tensor q_norm = arena.allocate_tensor({1, 8}, DType::BF16);
  Tensor val = arena.allocate_tensor({1, 4}, DType::BF16);
  Tensor out = arena.allocate_tensor({1, 8}, DType::BF16);

  // Stream 0: k=[1,1,1,1], q=[1,1,1,1] -> sum=4, /sqrt(4)=2.0 -> g = +sqrt(2.0)
  // Stream 1: k=[1,1,1,1], q=[-1,-1,-1,-1] -> sum=-4, /sqrt(4)=-2.0 -> g = -sqrt(2.0)
  std::vector<__nv_bfloat16> kh(8, __float2bfloat16(1.0f));
  std::vector<__nv_bfloat16> qh = {
      __float2bfloat16(1.0f),  __float2bfloat16(1.0f),  __float2bfloat16(1.0f),  __float2bfloat16(1.0f),
      __float2bfloat16(-1.0f), __float2bfloat16(-1.0f), __float2bfloat16(-1.0f), __float2bfloat16(-1.0f)};
  std::vector<__nv_bfloat16> vh(4, __float2bfloat16(2.0f));

  k_norm.copy_from_host(kh.data(), kh.size() * 2);
  q_norm.copy_from_host(qh.data(), qh.size() * 2);
  val.copy_from_host(vh.data(), vh.size() * 2);

  qwen4_ple_gate_values_bf16(k_norm, q_norm, val, /*hc_count=*/2, out);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> out_h(8);
  out.copy_to_host(out_h.data(), out_h.size() * 2);

  float g_pos = std::sqrt(2.0f);
  float exp0 = (1.0f / (1.0f + std::exp(-g_pos))) * 2.0f;
  float exp1 = (1.0f / (1.0f + std::exp(g_pos))) * 2.0f;
  EXPECT_NEAR(__bfloat162float(out_h[0]), exp0, 2e-2f);
  EXPECT_NEAR(__bfloat162float(out_h[4]), exp1, 2e-2f);
}

int main(int argc, char** argv) {
  std::string filter = (argc > 1) ? argv[1] : "";
  return infersys::test::run_all_tests(filter);
}
