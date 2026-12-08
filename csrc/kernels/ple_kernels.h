#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "core/tensor.h"

namespace infersys {

// --- TODO(Lab8.2): Qwen4 PLE Gated Hyper-Stream Feature Injection Kernel ---
//
// Implements `Qwen4MoeTextPLELayer` gating formula:
//   For each token `t` and hyper-stream `c` in `[0, hc_count)`:
//     1. `dot = sum_{d=0..H-1} key_normed[t, c*H + d] * query_normed[t, c*H + d] / sqrt(H)`
//     2. `signed_sqrt = sqrt(max(|dot|, 1e-6)) * sign(dot)`
//     3. `gated_value[t, c*H + d] = sigmoid(signed_sqrt) * value[t, d]`
//
//   key_normed   : [num_tokens, hc_count * hidden_size] (BF16, CUDA)
//   query_normed : [num_tokens, hc_count * hidden_size] (BF16, CUDA)
//   value        : [num_tokens, hidden_size]            (BF16, CUDA)
//   hc_count     : number of hyper-connection streams (4 in Qwen4-35B-A3B)
//   gated_out    : [num_tokens, hc_count * hidden_size] (BF16, CUDA)
void qwen4_ple_gate_values_bf16(const Tensor& key_normed,
                                const Tensor& query_normed,
                                const Tensor& value,
                                int64_t hc_count,
                                Tensor& gated_out,
                                cudaStream_t stream = nullptr);

}  // namespace infersys
