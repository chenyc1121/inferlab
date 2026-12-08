#pragma once

#include <cuda_runtime.h>

#include "core/tensor.h"

namespace infersys {

// --- TODO(Lab1.3): Implement in csrc/kernels/sampling.cu ---
//
// Greedy argmax token selection per batch row:
//   logits        : [batch_size, vocab_size] (BF16, CUDA)
//   out_token_ids : [batch_size] (INT32, CUDA)
// Tie-breaking: prefer the smallest token index when values are equal.
void argmax_sample_bf16(const Tensor& logits,
                        Tensor& out_token_ids,
                        cudaStream_t stream = nullptr);

}  // namespace infersys
