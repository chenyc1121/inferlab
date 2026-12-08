#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "common/test_harness.h"
#include "core/allocator.h"
#include "core/cuda_check.h"
#include "kernels/gemm.h"
#include "kernels/w8a8_kernels.h"
#include "quant/w8a8_linear.h"

using namespace infersys;

INFERSYS_TEST(Task51_DynamicPerTokenQuantization) {
  CudaArenaAllocator arena(4 * 1024 * 1024, 0);
  const int M = 2, K = 16;

  std::vector<__nv_bfloat16> x_h(M * K);
  for (int k = 0; k < K; ++k) {
    x_h[k] = __float2bfloat16(static_cast<float>(k - 8) * 1.5f);         // max = 12.0
    x_h[K + k] = __float2bfloat16(static_cast<float>(k - 4) * 10.0f);    // max = 110.0
  }

  Tensor x = arena.allocate_tensor({M, K}, DType::BF16);
  Tensor q = arena.allocate_tensor({M, K}, DType::INT8);
  Tensor s = arena.allocate_tensor({M}, DType::FP32);
  x.copy_from_host(x_h.data(), x_h.size() * 2);

  dynamic_per_token_quant_bf16_to_int8(x, q, s);
  CUDA_CHECK(cudaDeviceSynchronize());

  float scales_h[2] = {0.0f, 0.0f};
  std::vector<int8_t> q_h(M * K);
  s.copy_to_host(scales_h, sizeof(scales_h));
  q.copy_to_host(q_h.data(), q_h.size());

  EXPECT_NEAR(scales_h[0], 12.0f / 127.0f, 1e-3f);
  EXPECT_NEAR(scales_h[1], 110.0f / 127.0f, 1e-2f);
  EXPECT_EQ(static_cast<int>(q_h[0]), -127);       // -12.0 / (12/127) = -127
  EXPECT_EQ(static_cast<int>(q_h[K + 15]), 127);   // +110.0 / (110/127) = +127
}

INFERSYS_TEST(Task52_Sm80Int8TensorCoreGemmAndW8A8Linear) {
  CublasLtHandle handle;
  CudaArenaAllocator arena(16 * 1024 * 1024, 0);
  CudaArenaAllocator scratch(16 * 1024 * 1024, 0);

  // K = 64 (multiple of 16 for SM80 INT8 IMMA Tensor Core!)
  const int M = 8, K = 64, N = 32;
  std::vector<__nv_bfloat16> x_h(M * K);
  std::vector<int8_t> qw_h(N * K);
  std::vector<float> ws_h(N);
  std::vector<float> w_deq_ref(N * K);

  for (int i = 0; i < M * K; ++i) {
    x_h[i] = __float2bfloat16(0.1f * static_cast<float>((i % 17) - 8));
  }
  for (int n = 0; n < N; ++n) {
    ws_h[n] = 0.02f * static_cast<float>(1 + (n % 5));
    for (int k = 0; k < K; ++k) {
      int8_t qv = static_cast<int8_t>(((n * 7 + k * 3) % 101) - 50);
      qw_h[n * K + k] = qv;
      w_deq_ref[n * K + k] = static_cast<float>(qv) * ws_h[n];
    }
  }

  Tensor x = arena.allocate_tensor({M, K}, DType::BF16);
  Tensor qw = arena.allocate_tensor({N, K}, DType::INT8);
  Tensor ws = arena.allocate_tensor({N}, DType::FP32);
  Tensor out = arena.allocate_tensor({M, N}, DType::BF16);
  x.copy_from_host(x_h.data(), x_h.size() * 2);
  qw.copy_from_host(qw_h.data(), qw_h.size());
  ws.copy_from_host(ws_h.data(), ws_h.size() * sizeof(float));

  W8A8LinearOp op(&handle, qw, ws);
  EXPECT_EQ(op.weight_bytes(), static_cast<size_t>(N * K + N * 4));

  size_t scratch_before = scratch.used();
  op.forward(x, out, scratch);
  CUDA_CHECK(cudaDeviceSynchronize());
  EXPECT_EQ(scratch.used(), scratch_before);  // Zero scratch leak!

  std::vector<__nv_bfloat16> out_h(M * N);
  out.copy_to_host(out_h.data(), out_h.size() * 2);

  double dot = 0.0, norm_got = 0.0, norm_ref = 0.0;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float ref = 0.0f;
      for (int k = 0; k < K; ++k) {
        ref += __bfloat162float(x_h[m * K + k]) * w_deq_ref[n * K + k];
      }
      float got = __bfloat162float(out_h[m * N + n]);
      dot += static_cast<double>(got) * static_cast<double>(ref);
      norm_got += static_cast<double>(got) * static_cast<double>(got);
      norm_ref += static_cast<double>(ref) * static_cast<double>(ref);
    }
  }
  double cos_sim = dot / (std::sqrt(norm_got) * std::sqrt(norm_ref));
  EXPECT_TRUE(cos_sim > 0.999);
}

int main(int argc, char** argv) {
  std::string filter = (argc > 1) ? argv[1] : "";
  return infersys::test::run_all_tests(filter);
}
