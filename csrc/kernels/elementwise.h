#pragma once

#include <cuda_runtime.h>

#include "core/tensor.h"

namespace infersys {

// --- TODO(Lab1.1): Implement in csrc/kernels/elementwise.cu ---

// Embedding table lookup:
//   token_ids : [num_tokens] (INT32, CUDA)
//   weight    : [vocab_size, hidden_size] (BF16, CUDA)
//   out       : [num_tokens, hidden_size] (BF16, CUDA)
void embedding_lookup_bf16(const Tensor& token_ids,
                           const Tensor& weight,
                           Tensor& out,
                           cudaStream_t stream = nullptr);

// Root Mean Square Layer Normalization (computed in FP32 accumulation):
//   x      : [num_rows, dim] (BF16, CUDA)
//   weight : [dim] (BF16, CUDA)
//   out    : [num_rows, dim] (BF16, CUDA; may alias x!)
//
// Note: Used BOTH for decoder layer RMSNorm (dim = hidden_size) AND for Qwen3's
// per-head QK-Norm by viewing Q/K as [num_tokens * num_heads, head_dim]!
void rmsnorm_bf16(const Tensor& x,
                  const Tensor& weight,
                  Tensor& out,
                  float eps,
                  cudaStream_t stream = nullptr);

// In-place Rotary Position Embedding (HuggingFace / Qwen split-half NeoX style!):
//   For i in [0, head_dim / 2):
//     freq = pos * pow(rope_theta, -2.0f * i / head_dim)
//     x_out[i]               = x[i] * cos(freq) - x[i + head_dim/2] * sin(freq)
//     x_out[i + head_dim/2]  = x[i + head_dim/2] * cos(freq) + x[i] * sin(freq)
//
//   q         : [num_tokens, num_q_heads, head_dim] (BF16, CUDA)
//   k         : [num_tokens, num_kv_heads, head_dim] (BF16, CUDA)
//   positions : [num_tokens] (INT32, CUDA)
void rope_inplace_bf16(Tensor& q,
                       Tensor& k,
                       const Tensor& positions,
                       float rope_theta,
                       cudaStream_t stream = nullptr);

// SwiGLU activation (computed in FP32):
//   out[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i]
//   gate, up, out : [num_tokens, intermediate_size] (BF16, CUDA)
void swiglu_bf16(const Tensor& gate,
                 const Tensor& up,
                 Tensor& out,
                 cudaStream_t stream = nullptr);

// In-place residual addition: x[i] += residual[i]
//   x, residual : matching BF16 CUDA tensors
void residual_add_inplace_bf16(Tensor& x,
                               const Tensor& residual,
                               cudaStream_t stream = nullptr);

}  // namespace infersys
