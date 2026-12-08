#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "core/allocator.h"
#include "core/safetensors.h"
#include "core/tensor.h"
#include "models/qwen4_config.h"

namespace infersys {

// Host-RAM `mmap` + Dual-CUDA-Stream Asynchronous Prefetcher for Qwen4's ~20.5B
// (~41 GiB BF16) Per-Layer N-gram Embedding (PLE / Engram) Lookup Table (Lab 8).
//
// Key Heterogeneous Systems Principle:
//   - Keeping 41 GiB on GPU for a table where each token only reads 16 rows (4 KiB!)
//     wastes >50% of an A100 80GB's precious HBM.
//   - Because N-gram hash indices depend ONLY on input `token_ids` (known BEFORE
//     Layer 0 starts!), CPU hashing + mmap gather into `PinnedHostAllocator` +
//     `cudaMemcpyAsync` on `transfer_stream_` overlaps 100% with `embed_tokens` +
//     Layer 0 (Gated DeltaNet + 256-expert MoE) on `compute_stream`!
class EngramPrefetcher {
 public:
  EngramPrefetcher(const Qwen4Config& config,
                   std::shared_ptr<SafetensorsArchive> archive,
                   int64_t ple_layer_idx,
                   int64_t max_tokens_per_step,
                   CudaArenaAllocator& device_arena);
  ~EngramPrefetcher();

  EngramPrefetcher(const EngramPrefetcher&) = delete;
  EngramPrefetcher& operator=(const EngramPrefetcher&) = delete;

  // --- Sequence N-gram history management (with snapshot/rollback for Lab 9 MTP!) ---
  void init_sequence(int64_t seq_id);
  void free_sequence(int64_t seq_id);
  std::vector<int32_t> snapshot_history(int64_t seq_id) const;
  void rollback_history(int64_t seq_id, const std::vector<int32_t>& saved_ctx);

  // --- TODO(Lab8.1): Exact Qwen4 N-gram Hashing & Host mmap -> Pinned Gather ---

  // Compute `[token_ids.size() * ngram_heads_]` flattened row indices into the
  // concatenated N-gram table using `Qwen4MoeTextNGramEmbedding`'s exact
  // XOR-multiply modulo-prime formula (resetting across `eos_token_id_`), and
  // update `seq_id`'s trailing `(ngram_size - 1)` token context!
  std::vector<int64_t> compute_ngram_ids_and_advance(
      int64_t seq_id,
      const std::vector<int32_t>& token_ids);

  // Gather `num_tokens * ngram_heads_` rows (each `head_dim_per_ngram_` BF16 values)
  // directly from zero-copy `mmap` shards into `pinned_staging_`!
  void gather_mmap_rows_to_pinned(const std::vector<int64_t>& flat_ngram_ids,
                                  int64_t num_tokens);

  // --- TODO(Lab8.2): Dual-Stream Async H2D Pipeline & GPU Event Sync ---

  // Called BEFORE Layer 0 begins:
  //   1. Runs `compute_ngram_ids_and_advance` + `gather_mmap_rows_to_pinned` across batch
  //   2. Issues `cudaMemcpyAsync` (`pinned_staging_ -> device_staging_`) on `transfer_stream_`
  //   3. Records `h2d_done_event_` on `transfer_stream_` (returns immediately without blocking GPU!)
  void enqueue_async_prefetch(
      const std::vector<int64_t>& seq_ids,
      const std::vector<std::vector<int32_t>>& seq_tokens);

  // Called right BEFORE Layer `ple_layer_idx_` executes on `compute_stream`:
  //   Issues `cudaStreamWaitEvent(compute_stream, h2d_done_event_, 0)` (pure GPU-side
  //   stream dependency, zero CPU thread stall!) and returns `[batch_tokens, ple_embed_dim]`
  //   device tensor view!
  Tensor wait_on_compute_stream(cudaStream_t compute_stream = nullptr) const;

  // --- Observability ---
  size_t host_mmap_table_bytes() const { return total_table_bytes_; }
  size_t gpu_staging_bytes() const { return device_staging_.nbytes(); }
  int64_t total_table_rows() const { return total_rows_; }
  int64_t num_shards() const { return static_cast<int64_t>(shards_.size()); }
  int64_t ple_layer_idx() const { return ple_layer_idx_; }

 private:
  struct MmapShardView {
    const uint16_t* bf16_ptr = nullptr;
    int64_t row_begin = 0;
    int64_t row_end = 0;
  };

  const uint16_t* lookup_row_ptr(int64_t global_row) const;

  std::shared_ptr<SafetensorsArchive> archive_;
  int64_t ple_layer_idx_ = 1;
  int64_t ngram_size_ = 3;
  int64_t heads_per_ngram_ = 8;
  int64_t ngram_heads_ = 16;
  int64_t ple_embed_dim_ = 2048;
  int64_t head_dim_per_ngram_ = 128;
  int64_t max_tokens_per_step_ = 0;
  int32_t eos_token_id_ = 248044;

  std::vector<int64_t> layer_multipliers_;      // [ngram_size_]
  std::vector<int64_t> head_vocab_sizes_;       // [ngram_heads_]
  std::vector<int64_t> head_offsets_;           // [ngram_heads_]
  std::vector<MmapShardView> shards_;
  int64_t total_rows_ = 0;
  size_t total_table_bytes_ = 0;

  PinnedHostAllocator pinned_alloc_;
  Tensor pinned_staging_;  // [max_tokens_per_step_, ple_embed_dim_] BF16 (Pinned Host RAM!)
  Tensor device_staging_;  // [max_tokens_per_step_, ple_embed_dim_] BF16 (Tiny GPU buffer!)
  int64_t inflight_tokens_ = 0;

  cudaStream_t transfer_stream_ = nullptr;
  cudaEvent_t h2d_done_event_ = nullptr;

  // Per-sequence trailing `(ngram_size_ - 1)` token IDs (initialized to eos_token_id_)
  std::unordered_map<int64_t, std::vector<int32_t>> seq_histories_;
};

}  // namespace infersys
