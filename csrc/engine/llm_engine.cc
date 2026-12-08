#include "engine/llm_engine.h"

#include "core/cuda_check.h"
#include "core/status.h"
#include "engine/cuda_graph_runner.h"
#include "kernels/sampling.h"

namespace infersys {

LLMEngine::LLMEngine(std::shared_ptr<Qwen3Model> model,
                     std::shared_ptr<PagedKVPool> kv_pool,
                     SchedulerConfig sched_config,
                     size_t scratch_capacity_bytes)
    : model_(std::move(model)),
      kv_pool_(std::move(kv_pool)),
      scratch_arena_(scratch_capacity_bytes, 0) {
  INFERSYS_CHECK(model_ != nullptr && kv_pool_ != nullptr,
                 "LLMEngine requires non-null model and kv_pool");
  if (sched_config.enable_prefix_caching) {
    prefix_cache_ = std::make_shared<RadixPrefixCache>(kv_pool_);
  }
  state_mgr_ = std::make_unique<HybridStateManager>(kv_pool_);
  scheduler_ = std::make_unique<Scheduler>(sched_config, kv_pool_, prefix_cache_);
}

LLMEngine::~LLMEngine() {
  stop_background_loop();
}

int64_t LLMEngine::submit_request(std::vector<int32_t> prompt_tokens,
                                  SamplingParams sampling) {
  std::lock_guard<std::mutex> lock(mu_);
  int64_t seq_id = scheduler_->add_request(std::move(prompt_tokens), sampling);
  stream_states_[seq_id] = RequestStreamState{};
  cv_work_.notify_one();
  return seq_id;
}

// ============================================================================
// TODO(Lab3.3): Implement LLMEngine::step(), background loop & streaming queues
// ============================================================================

int64_t LLMEngine::step() {
  // Hints:
  //   1. Under `mu_`, check `if (!scheduler_->has_unfinished_requests()) return 0;`
  //      and call `ScheduleStepOutput sched = scheduler_->schedule_next_step();`.
  //      (Release `mu_` during GPU forward pass so `submit_request` & `poll_request`
  //       don't block on GPU compute, OR hold a step lock while allowing stream polling!).
  //   2. Save `size_t mark = scratch_arena_.mark();` (rewind at end of step!).
  //   3. Build `ForwardBatch batch = state_mgr_->build_forward_batch(sched.scheduled_seqs, scratch_arena_);`.
  //   4. Allocate `logits` `[batch.num_seqs, vocab_size]` BF16 & `sampled_ids` `[batch.num_seqs]` INT32.
  //   5. Run model forward:
  //        If `graph_runner_ != nullptr && batch.is_decode_only && graph_runner_->can_replay(batch.num_seqs)`:
  //          `graph_runner_->replay(batch, logits);`
  //        Else:
  //          `model_->forward_batch(batch, *kv_pool_, scratch_arena_, logits);`
  //   6. Call `argmax_sample_bf16(logits, sampled_ids)` and copy `sampled_ids` back to host `std::vector<int32_t>`.
  //   7. Re-acquire `mu_`, call `auto emitted = scheduler_->update_after_step(sched, host_sampled);`,
  //      push new tokens into `stream_states_[seq_id].unread_tokens`, mark `finished = true`
  //      when `scheduler_->get_request(seq_id).status == SequenceStatus::FINISHED`,
  //      and `cv_output_.notify_all()`!
  INFERSYS_TODO("Lab3.3", "Implement LLMEngine::step()");
}

void LLMEngine::start_background_loop() {
  bool expected = false;
  if (!loop_running_.compare_exchange_strong(expected, true)) {
    return;
  }
  stop_requested_.store(false);
  worker_thread_ = std::thread(&LLMEngine::worker_loop, this);
}

void LLMEngine::stop_background_loop() {
  if (!loop_running_.load()) return;
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_requested_.store(true);
  }
  cv_work_.notify_all();
  cv_output_.notify_all();
  if (worker_thread_.joinable()) {
    worker_thread_.join();
  }
  loop_running_.store(false);
}

void LLMEngine::worker_loop() {
  // Hints:
  //   Loop until `stop_requested_`:
  //     1. Wait on `cv_work_` under `mu_` until `stop_requested_ || scheduler_->has_unfinished_requests()`.
  //     2. If `stop_requested_`, break.
  //     3. Call `step()`.
  INFERSYS_TODO("Lab3.3", "Implement LLMEngine::worker_loop()");
}

TokenStreamChunk LLMEngine::poll_request(int64_t seq_id) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = stream_states_.find(seq_id);
  INFERSYS_CHECK(it != stream_states_.end(), "Unknown seq_id: " << seq_id);
  TokenStreamChunk chunk;
  chunk.token_ids = std::move(it->second.unread_tokens);
  it->second.unread_tokens.clear();
  chunk.finished = it->second.finished;
  return chunk;
}

TokenStreamChunk LLMEngine::wait_request_next(int64_t seq_id) {
  // Hint: Wait on `cv_output_` under `unique_lock<mutex>` until
  // `!state.unread_tokens.empty() || state.finished || stop_requested_`,
  // then drain and return `TokenStreamChunk`.
  (void)seq_id;
  INFERSYS_TODO("Lab3.3", "Implement LLMEngine::wait_request_next()");
}

}  // namespace infersys
