#include "kernels/sampling.h"

#include <cuda_bf16.h>

#include "core/cuda_check.h"
#include "core/status.h"

namespace infersys {

// ============================================================================
// TODO(Lab1.3): Implement batched greedy argmax sampling kernel
// ============================================================================

void argmax_sample_bf16(const Tensor& logits,
                        Tensor& out_token_ids,
                        cudaStream_t stream) {
  // Hints:
  //   - Validate logits is 2D [batch_size, vocab_size] BF16 CUDA,
  //     out_token_ids is 1D [batch_size] INT32 CUDA.
  //   - Launch 1 thread block (e.g. 256 threads) per batch row:
  //       Each thread scans strided vocab indices maintaining `(best_val, best_idx)`,
  //       then perform block-wide `(val, idx)` reduction in shared memory
  //       (on ties, keep smaller index), and thread 0 writes `out_token_ids[row]`.
  (void)logits;
  (void)out_token_ids;
  (void)stream;
  INFERSYS_TODO("Lab1.3", "Implement argmax_sample_bf16()");
}

}  // namespace infersys
