#pragma once

#include <cstdint>

#include "core/tensor.h"

namespace infersys {

// Unified step-level execution descriptor consumed by Model::forward_batch().
// Supports:
//   1. Single or multi-request Prefill
//   2. Pure Batched Decode (CUDA Graph compatible when backed by static buffers)
//   3. Mixed Chunked-Prefill + Decode in the same forward pass (Lab 3)
//   4. Stage-2 Hybrid Recurrent Slots & Async Engram Features (Labs 6-9)
struct ForwardBatch {
  int64_t num_seqs = 0;
  int64_t total_tokens = 0;
  int64_t max_blocks_per_seq = 0;
  bool is_decode_only = false;

  // Core device metadata tensors (all INT32 on CUDA):
  Tensor token_ids;     // [total_tokens]
  Tensor positions;     // [total_tokens]
  Tensor slot_mapping;  // [total_tokens] -> physical_block_id * block_size + block_offset
  Tensor cu_seqlens_q;  // [num_seqs + 1] -> cumulative query token offsets
  Tensor seq_lens;      // [num_seqs]     -> total context len (cached + current query tokens)
  Tensor block_tables;  // [num_seqs, max_blocks_per_seq]

  // Stage-2 forward-compatibility slots (Qwen4-35B-A3B):
  Tensor recurrent_slots;  // [num_seqs] INT32 (Gated DeltaNet state pool slots)
  Tensor engram_features;  // [total_tokens, hidden_size] BF16 (async H2D prefetched)
};

}  // namespace infersys
