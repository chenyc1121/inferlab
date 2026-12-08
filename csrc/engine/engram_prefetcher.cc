#include "engine/engram_prefetcher.h"

#include <algorithm>
#include <cstring>
#include <string>

#include "core/cuda_check.h"
#include "core/status.h"

namespace infersys {

EngramPrefetcher::EngramPrefetcher(const Qwen4Config& config,
                                   std::shared_ptr<SafetensorsArchive> archive,
                                   int64_t ple_layer_idx,
                                   int64_t max_tokens_per_step,
                                   CudaArenaAllocator& device_arena)
    : archive_(std::move(archive)),
      ple_layer_idx_(ple_layer_idx),
      ngram_size_(config.ngram_size),
      heads_per_ngram_(config.heads_per_ngram),
      ngram_heads_(config.ngram_heads()),
      ple_embed_dim_(config.ple_embed_dim),
      head_dim_per_ngram_(config.ple_embed_dim / config.ngram_heads()),
      max_tokens_per_step_(max_tokens_per_step),
      eos_token_id_(config.eos_token_id) {
  INFERSYS_CHECK(archive_ != nullptr, "EngramPrefetcher requires non-null SafetensorsArchive");
  std::string root = archive_->has_tensor("model.language_model.embed_tokens.weight")
                         ? "model.language_model"
                         : "model";
  std::string base =
      root + ".layers." + std::to_string(ple_layer_idx_) + ".ple.ple_embedding";

  auto read_i64_vec = [&](const std::string& name) {
    const auto& m = archive_->meta(name);
    INFERSYS_CHECK(m.dtype == DType::INT64 && m.shape.size() == 1,
                   "Expected 1D INT64 tensor for " << name);
    const int64_t* p = static_cast<const int64_t*>(archive_->tensor_host_ptr(name));
    return std::vector<int64_t>(p, p + m.shape[0]);
  };

  layer_multipliers_ = read_i64_vec(base + ".layer_multipliers");
  head_vocab_sizes_ = read_i64_vec(base + ".ngram_heads_vocab_sizes");
  head_offsets_ = read_i64_vec(base + ".ngram_heads_offsets");

  // Discover either unsharded `.ngram_embedding.weight` or 128 `.shard_X.weight` mmap views!
  std::string single_key = base + ".ngram_embedding.weight";
  if (archive_->has_tensor(single_key)) {
    const auto& m = archive_->meta(single_key);
    int64_t rows = m.shape.at(0);
    shards_.push_back(MmapShardView{
        static_cast<const uint16_t*>(archive_->tensor_host_ptr(single_key)), 0, rows});
    total_rows_ = rows;
    total_table_bytes_ = m.nbytes();
  } else {
    int64_t cursor = 0;
    for (int64_t s = 0; s < config.split_ngram_parts; ++s) {
      std::string skey =
          base + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
      INFERSYS_CHECK(archive_->has_tensor(skey), "Missing PLE shard: " << skey);
      const auto& m = archive_->meta(skey);
      int64_t rows = m.shape.at(0);
      shards_.push_back(MmapShardView{
          static_cast<const uint16_t*>(archive_->tensor_host_ptr(skey)),
          cursor,
          cursor + rows});
      cursor += rows;
      total_table_bytes_ += m.nbytes();
    }
    total_rows_ = cursor;
  }

  pinned_staging_ =
      pinned_alloc_.allocate_tensor({max_tokens_per_step_, ple_embed_dim_}, DType::BF16);
  device_staging_ =
      device_arena.allocate_tensor({max_tokens_per_step_, ple_embed_dim_}, DType::BF16);

  CUDA_CHECK(cudaStreamCreateWithFlags(&transfer_stream_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&h2d_done_event_, cudaEventDisableTiming));
}

EngramPrefetcher::~EngramPrefetcher() {
  if (h2d_done_event_ != nullptr) cudaEventDestroy(h2d_done_event_);
  if (transfer_stream_ != nullptr) cudaStreamDestroy(transfer_stream_);
}

const uint16_t* EngramPrefetcher::lookup_row_ptr(int64_t global_row) const {
  INFERSYS_CHECK(global_row >= 0 && global_row < total_rows_,
                 "PLE global_row out of range: " << global_row);
  // Binary search over shard row boundaries (O(log 128) = 7 comparisons!)
  auto it = std::upper_bound(
      shards_.begin(),
      shards_.end(),
      global_row,
      [](int64_t r, const MmapShardView& s) { return r < s.row_end; });
  INFERSYS_CHECK(it != shards_.end() && global_row >= it->row_begin,
                 "Failed to locate shard for global_row=" << global_row);
  return it->bf16_ptr + (global_row - it->row_begin) * head_dim_per_ngram_;
}

void EngramPrefetcher::init_sequence(int64_t seq_id) {
  seq_histories_[seq_id] =
      std::vector<int32_t>(static_cast<size_t>(ngram_size_ - 1), eos_token_id_);
}

void EngramPrefetcher::free_sequence(int64_t seq_id) {
  seq_histories_.erase(seq_id);
}

std::vector<int32_t> EngramPrefetcher::snapshot_history(int64_t seq_id) const {
  return seq_histories_.at(seq_id);
}

void EngramPrefetcher::rollback_history(int64_t seq_id,
                                        const std::vector<int32_t>& saved_ctx) {
  seq_histories_[seq_id] = saved_ctx;
}

// ============================================================================
// TODO(Lab8.1): Implement Exact Qwen4 N-gram Hashing & Host mmap Gather
// ============================================================================

std::vector<int64_t> EngramPrefetcher::compute_ngram_ids_and_advance(
    int64_t seq_id,
    const std::vector<int32_t>& token_ids) {
  // Hints (exact match with `Qwen4MoeTextNGramEmbedding.forward`!):
  //   1. If `!seq_histories_.count(seq_id)`, call `init_sequence(seq_id)`.
  //      Concatenate `history = seq_histories_[seq_id] + token_ids` (length `ctx_len + T`,
  //      where `ctx_len = ngram_size_ - 1`).
  //   2. Segment-aware right shift (`_shift_right_ignore_eos`):
  //        At index `p` in `history`, if any token strictly before `p` (or within the
  //        shift window `p - shift .. p - 1`) is `eos_token_id_`, a new segment started
  //        after that `eos_token_id_`; any shifted lookback before `segment_start`
  //        substitutes `eos_token_id_`!
  //   3. For each query token `t` (`p = ctx_len + t`):
  //        For `ngram` in `2 .. ngram_size_`:
  //          `int64_t mixed = shifted[0][p] * layer_multipliers_[0];`
  //          For `pos` in `1 .. ngram - 1`:
  //            `mixed ^= (shifted[pos][p] * layer_multipliers_[pos]);`
  //          For `h` in `(ngram - 2) * heads_per_ngram_ .. (ngram - 1) * heads_per_ngram_ - 1`:
  //            // Note Python's `%` on negative int64 vs C++ `%`: ensure non-negative modulo!
  //            `int64_t mod = ((mixed % vocab_sz) + vocab_sz) % vocab_sz;`
  //            `out_ids[t * ngram_heads_ + h] = mod + head_offsets_[h];`
  //   4. Update `seq_histories_[seq_id]` to the last `ctx_len` tokens of `history`!
  (void)seq_id;
  (void)token_ids;
  INFERSYS_TODO("Lab8.1", "Implement EngramPrefetcher::compute_ngram_ids_and_advance()");
}

void EngramPrefetcher::gather_mmap_rows_to_pinned(
    const std::vector<int64_t>& flat_ngram_ids,
    int64_t num_tokens) {
  // Hints:
  //   - Validate `num_tokens <= max_tokens_per_step_` and
  //     `flat_ngram_ids.size() == static_cast<size_t>(num_tokens * ngram_heads_)`.
  //   - Destination row `t` in `pinned_staging_.data_ptr<uint16_t>()` concatenates
  //     `ngram_heads_` sub-vectors of `head_dim_per_ngram_` uint16s (`ple_embed_dim_` total):
  //     use `lookup_row_ptr(flat_ngram_ids[t * ngram_heads_ + h])` + `std::memcpy`!
  (void)flat_ngram_ids;
  (void)num_tokens;
  INFERSYS_TODO("Lab8.1", "Implement EngramPrefetcher::gather_mmap_rows_to_pinned()");
}

// ============================================================================
// TODO(Lab8.2): Implement Dual-Stream Async H2D Transfer & GPU Event Barrier
// ============================================================================

void EngramPrefetcher::enqueue_async_prefetch(
    const std::vector<int64_t>& seq_ids,
    const std::vector<std::vector<int32_t>>& seq_tokens) {
  // Hints:
  //   1. Accumulate `all_ngram_ids` across `seq_ids[i]` / `seq_tokens[i]`, tracking
  //      `inflight_tokens_`.
  //   2. Call `gather_mmap_rows_to_pinned(all_ngram_ids, inflight_tokens_)`.
  //   3. Launch `cudaMemcpyAsync(device_staging_.data_ptr(), pinned_staging_.data_ptr(),`
  //      `bytes, cudaMemcpyHostToDevice, transfer_stream_)`!
  //   4. Record completion event: `CUDA_CHECK(cudaEventRecord(h2d_done_event_, transfer_stream_))`!
  //      (Do NOT call cudaStreamSynchronize here — let Layer 0 run concurrently on GPU!).
  (void)seq_ids;
  (void)seq_tokens;
  INFERSYS_TODO("Lab8.2", "Implement EngramPrefetcher::enqueue_async_prefetch()");
}

Tensor EngramPrefetcher::wait_on_compute_stream(cudaStream_t compute_stream) const {
  // Hints:
  //   1. `CUDA_CHECK(cudaStreamWaitEvent(compute_stream, h2d_done_event_, 0));`
  //   2. Return `device_staging_.slice(0, inflight_tokens_)`.
  (void)compute_stream;
  INFERSYS_TODO("Lab8.2", "Implement EngramPrefetcher::wait_on_compute_stream()");
}

}  // namespace infersys
