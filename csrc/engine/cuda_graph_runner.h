#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "core/allocator.h"
#include "engine/forward_batch.h"
#include "models/qwen3.h"
#include "state/paged_kv_pool.h"

namespace infersys {

// Bucketed CUDA Graph Capture & Replay Engine for Decode-only batches (Lab 4).
//
// Why static buffers are mandatory for CUDA Graphs:
//   A captured `cudaGraphExec_t` bakes the exact device virtual addresses of every
//   kernel argument at capture time. Therefore all metadata tensors (`token_ids`,
//   `positions`, `slot_mapping`, `seq_lens`, `block_tables`, `logits_out`) and
//   model scratchpad activations MUST reside at fixed GPU addresses!
class CudaGraphRunner {
 public:
  CudaGraphRunner(std::shared_ptr<Qwen3Model> model,
                  std::shared_ptr<PagedKVPool> kv_pool,
                  int64_t max_batch_size = 32,
                  int64_t max_blocks_per_seq = 256,
                  size_t graph_scratch_bytes = 128ULL * 1024 * 1024);
  ~CudaGraphRunner();

  CudaGraphRunner(const CudaGraphRunner&) = delete;
  CudaGraphRunner& operator=(const CudaGraphRunner&) = delete;

  // --- TODO(Lab4.2): Implement capture & padded replay in cuda_graph_runner.cc ---

  // Capture `cudaGraphExec_t` instances for each batch-size bucket (e.g. {1, 2, 4, 8, 16, 32}).
  // NOTE: CUDA forbids stream capture on the legacy default (nullptr) stream!
  //       Use the dedicated non-blocking `capture_stream_`.
  void capture(const std::vector<int64_t>& batch_buckets = {1, 2, 4, 8, 16, 32});

  bool can_replay(int64_t num_seqs) const {
    return !graphs_.empty() && num_seqs > 0 && num_seqs <= max_captured_bs_ &&
           max_blocks_per_seq_ > 0;
  }

  // Smallest captured bucket >= `num_seqs` (throws if `!can_replay(num_seqs)`).
  int64_t select_bucket(int64_t num_seqs) const;

  // Copy `batch` metadata into static buffers, pad trailing `[num_seqs .. bucket)`
  // entries safely (`slot_mapping = -1`, `seq_lens = 0`), launch captured graph on
  // `stream`, and copy `[0 .. num_seqs)` rows of static logits into `logits_out`.
  void replay(const ForwardBatch& batch,
              Tensor& logits_out,
              cudaStream_t stream = nullptr);

  size_t num_captured_graphs() const { return graphs_.size(); }

 private:
  struct CapturedBucket {
    int64_t bucket_bs = 0;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
  };

  ForwardBatch make_static_batch_view(int64_t bucket_bs) const;

  std::shared_ptr<Qwen3Model> model_;
  std::shared_ptr<PagedKVPool> kv_pool_;
  int64_t max_batch_size_ = 0;
  int64_t max_blocks_per_seq_ = 0;
  int64_t max_captured_bs_ = 0;

  cudaStream_t capture_stream_ = nullptr;
  CudaArenaAllocator static_meta_arena_;
  CudaArenaAllocator graph_scratch_arena_;

  // Pre-allocated fixed-address GPU buffers sized to `max_batch_size_`:
  Tensor static_token_ids_;     // [max_batch_size_] INT32
  Tensor static_positions_;     // [max_batch_size_] INT32
  Tensor static_slot_mapping_;  // [max_batch_size_] INT32
  Tensor static_cu_seqlens_q_;  // [max_batch_size_ + 1] INT32
  Tensor static_seq_lens_;      // [max_batch_size_] INT32
  Tensor static_block_tables_;  // [max_batch_size_, max_blocks_per_seq_] INT32
  Tensor static_logits_;        // [max_batch_size_, vocab_size] BF16

  std::map<int64_t, CapturedBucket> graphs_;
};

}  // namespace infersys
