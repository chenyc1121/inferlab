#include "kernels/ple_kernels.h"

#include <cuda_bf16.h>

#include "core/cuda_check.h"
#include "core/status.h"

namespace infersys {

// ============================================================================
// TODO(Lab8.2): Implement Qwen4 PLE Signed-Sqrt Sigmoid Gating Kernel
// ============================================================================

void qwen4_ple_gate_values_bf16(const Tensor& key_normed,
                                const Tensor& query_normed,
                                const Tensor& value,
                                int64_t hc_count,
                                Tensor& gated_out,
                                cudaStream_t stream) {
  // Hints:
  //   - Grid `(hc_count, num_tokens)`: 1 thread block (e.g. 256 threads) per `(stream_c, token_t)`:
  //       1. Block-reduce `dot = sum_{d=0..H-1} float(key_normed[t, c*H+d]) * float(query_normed[t, c*H+d])`.
  //       2. `dot *= rsqrtf(static_cast<float>(H))`.
  //       3. `float sign = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);`
  //          `float g = sqrtf(fmaxf(fabsf(dot), 1e-6f)) * sign;`
  //          `float sig = 1.0f / (1.0f + expf(-g));`
  //       4. Write `gated_out[t, c*H + d] = __float2bfloat16(sig * float(value[t, d]))`.
  (void)key_normed;
  (void)query_normed;
  (void)value;
  (void)hc_count;
  (void)gated_out;
  (void)stream;
  INFERSYS_TODO("Lab8.2", "Implement qwen4_ple_gate_values_bf16()");
}

}  // namespace infersys
