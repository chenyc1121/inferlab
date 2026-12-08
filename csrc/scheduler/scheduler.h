#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

#include "state/paged_kv_pool.h"
#include "state/radix_cache.h"
#include "state/state_manager.h"

namespace infersys {

struct SamplingParams {
  int64_t max_new_tokens = 64;
  int32_t eos_token_id = -1;
  bool ignore_eos = false;
};

enum class SequenceStatus : uint8_t {
  WAITING = 0,
  RUNNING = 1,
  FINISHED = 2,
};

struct SequenceRequest {
  int64_t seq_id = 0;
  std::vector<int32_t> prompt_tokens;
  std::vector<int32_t> output_tokens;
  SamplingParams sampling;
  SequenceStatus status = SequenceStatus::WAITING;

  // Number of tokens whose KV states are already computed in PagedKVPool.
  int64_t num_computed_tokens = 0;

  std::vector<int32_t> all_tokens() const {
    std::vector<int32_t> all = prompt_tokens;
    all.insert(all.end(), output_tokens.begin(), output_tokens.end());
    return all;
  }

  int64_t total_tokens() const {
    return static_cast<int64_t>(prompt_tokens.size() + output_tokens.size());
  }

  bool is_prefill_stage() const {
    return num_computed_tokens < static_cast<int64_t>(prompt_tokens.size());
  }
};

struct SchedulerConfig {
  int64_t max_num_seqs = 64;
  int64_t max_num_batched_tokens = 512;  // Iteration-level Token Budget!
  bool enable_chunked_prefill = true;
  bool enable_prefix_caching = true;
};

struct ScheduleStepOutput {
  std::vector<SequenceStepInput> scheduled_seqs;
  // True iff this step reaches the end of all known tokens for `scheduled_seqs[i]`,
  // meaning the model's output logits produce a brand-new generated token!
  // False when `scheduled_seqs[i]` is an intermediate Chunked-Prefill chunk.
  std::vector<bool> emit_token;
  std::vector<int64_t> preempted_seq_ids;

  bool empty() const { return scheduled_seqs.empty(); }
};

// Iteration-level Continuous Batching + Chunked Prefill Scheduler.
class Scheduler {
 public:
  Scheduler(SchedulerConfig config,
            std::shared_ptr<PagedKVPool> kv_pool,
            std::shared_ptr<RadixPrefixCache> prefix_cache = nullptr);

  Scheduler(const Scheduler&) = delete;
  Scheduler& operator=(const Scheduler&) = delete;

  int64_t add_request(std::vector<int32_t> prompt_tokens,
                      SamplingParams sampling = {});

  bool has_unfinished_requests() const {
    return !waiting_queue_.empty() || !running_queue_.empty();
  }

  size_t num_waiting() const { return waiting_queue_.size(); }
  size_t num_running() const { return running_queue_.size(); }
  const SequenceRequest& get_request(int64_t seq_id) const;

  // --- TODO(Lab3.2): Implement in csrc/scheduler/scheduler.cc ---

  // Select sequences and token chunks for the upcoming forward iteration within
  // `config_.max_num_seqs` and `config_.max_num_batched_tokens`, allocating
  // KV blocks (evicting from RadixPrefixCache or preempting newest running seq on OOM).
  ScheduleStepOutput schedule_next_step();

  // Advance sequence states after model forward + token sampling.
  // `sampled_token_ids` has length `sched_out.scheduled_seqs.size()`.
  // Returns `{seq_id, new_token_id}` for every sequence that emitted a new token.
  std::vector<std::pair<int64_t, int32_t>> update_after_step(
      const ScheduleStepOutput& sched_out,
      const std::vector<int32_t>& sampled_token_ids);

 private:
  bool ensure_free_blocks(int64_t blocks_needed);

  SchedulerConfig config_;
  std::shared_ptr<PagedKVPool> kv_pool_;
  std::shared_ptr<RadixPrefixCache> prefix_cache_;

  int64_t next_seq_id_ = 1;
  std::unordered_map<int64_t, SequenceRequest> requests_;
  std::deque<int64_t> waiting_queue_;
  std::deque<int64_t> running_queue_;
};

}  // namespace infersys
