#include "engine/cuda_graph_runner.h"

#include <algorithm>
#include <vector>

#include "core/cuda_check.h"
#include "core/status.h"

namespace infersys {

CudaGraphRunner::CudaGraphRunner(std::shared_ptr<Qwen3Model> model,
                                 std::shared_ptr<PagedKVPool> kv_pool,
                                 int64_t max_batch_size,
                                 int64_t max_blocks_per_seq,
                                 size_t graph_scratch_bytes)
    : model_(std::move(model)),
      kv_pool_(std::move(kv_pool)),
      max_batch_size_(max_batch_size),
      max_blocks_per_seq_(max_blocks_per_seq),
      static_meta_arena_(64ULL * 1024 * 1024, 0),
      graph_scratch_arena_(graph_scratch_bytes, 0) {
  INFERSYS_CHECK(model_ != nullptr && kv_pool_ != nullptr,
                 "CudaGraphRunner requires non-null model and kv_pool");
  CUDA_CHECK(cudaStreamCreateWithFlags(&capture_stream_, cudaStreamNonBlocking));
}

CudaGraphRunner::~CudaGraphRunner() {
  for (auto& [_, entry] : graphs_) {
    if (entry.exec != nullptr) cudaGraphExecDestroy(entry.exec);
    if (entry.graph != nullptr) cudaGraphDestroy(entry.graph);
  }
  graphs_.clear();
  if (capture_stream_ != nullptr) {
    cudaStreamDestroy(capture_stream_);
    capture_stream_ = nullptr;
  }
}

ForwardBatch CudaGraphRunner::make_static_batch_view(int64_t bucket_bs) const {
  ForwardBatch b;
  b.num_seqs = bucket_bs;
  b.total_tokens = bucket_bs;
  b.max_blocks_per_seq = max_blocks_per_seq_;
  b.is_decode_only = true;
  b.token_ids = static_token_ids_.slice(0, bucket_bs);
  b.positions = static_positions_.slice(0, bucket_bs);
  b.slot_mapping = static_slot_mapping_.slice(0, bucket_bs);
  b.cu_seqlens_q = static_cu_seqlens_q_.slice(0, bucket_bs + 1);
  b.seq_lens = static_seq_lens_.slice(0, bucket_bs);
  b.block_tables = static_block_tables_.slice(0, bucket_bs);
  return b;
}

// ============================================================================
// TODO(Lab4.2): Implement Bucketed CUDA Graph Capture & Safe Padded Replay
// ============================================================================

int64_t CudaGraphRunner::select_bucket(int64_t num_seqs) const {
  // Hint: `graphs_.lower_bound(num_seqs)` finds the smallest captured bucket >= `num_seqs`!
  (void)num_seqs;
  INFERSYS_TODO("Lab4.2", "Implement CudaGraphRunner::select_bucket()");
}

void CudaGraphRunner::capture(const std::vector<int64_t>& batch_buckets) {
  // Hints:
  //   1. Allocate `static_token_ids_`, `static_positions_`, `static_slot_mapping_`,
  //      `static_cu_seqlens_q_`, `static_seq_lens_`, `static_block_tables_`, and
  //      `static_logits_` `[max_batch_size_, model_->config().vocab_size]` from `static_meta_arena_`.
  //   2. Pre-fill safe dummy defaults (`token_ids = 0`, `positions = 0`,
  //      `slot_mapping = -1`, `seq_lens = 0`, `cu_seqlens_q = [0, 1, 2, ...]`,
  //      `block_tables = 0`) so warmup & capture never write to real KV slots!
  //   3. For each sorted `bs` in `batch_buckets` (`1 <= bs <= max_batch_size_`):
  //        - `ForwardBatch view = make_static_batch_view(bs);`
  //        - `Tensor logits_view = static_logits_.slice(0, bs);`
  //        - Run 1 warmup call on `capture_stream_` (initializes cuBLASLt lazy workspace/heuristics!)
  //          and `cudaStreamSynchronize(capture_stream_)`.
  //        - Begin capture: `CUDA_CHECK(cudaStreamBeginCapture(capture_stream_, cudaStreamCaptureModeGlobal));`
  //        - Call `model_->forward_batch(view, *kv_pool_, graph_scratch_arena_, logits_view, capture_stream_);`
  //        - End capture & instantiate: `cudaStreamEndCapture`, `cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0)`.
  //        - Store in `graphs_[bs]` and update `max_captured_bs_`.
  (void)batch_buckets;
  INFERSYS_TODO("Lab4.2", "Implement CudaGraphRunner::capture()");
}

void CudaGraphRunner::replay(const ForwardBatch& batch,
                             Tensor& logits_out,
                             cudaStream_t stream) {
  // Hints:
  //   1. Validate `batch.is_decode_only`, `batch.max_blocks_per_seq <= max_blocks_per_seq_`,
  //      and `can_replay(batch.num_seqs)`.
  //   2. Pick `int64_t bucket_bs = select_bucket(batch.num_seqs);`.
  //   3. Copy `[0 .. batch.num_seqs)` metadata into `static_*` buffers on `stream`
  //      (note: if `batch.max_blocks_per_seq < max_blocks_per_seq_`, use `cudaMemcpy2DAsync`
  //       or pad rows on host/device so stride matches `max_blocks_per_seq_`!), AND reset
  //      padded tail `[batch.num_seqs .. bucket_bs)` to `slot_mapping = -1, seq_lens = 0`!
  //   4. Launch `CUDA_CHECK(cudaGraphLaunch(graphs_.at(bucket_bs).exec, stream));`.
  //   5. Copy `static_logits_.slice(0, batch.num_seqs)` into `logits_out` on `stream`.
  (void)batch;
  (void)logits_out;
  (void)stream;
  INFERSYS_TODO("Lab4.2", "Implement CudaGraphRunner::replay()");
}

}  // namespace infersys
