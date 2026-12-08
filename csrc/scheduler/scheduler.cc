#include "scheduler/scheduler.h"

#include "core/status.h"

namespace infersys {

Scheduler::Scheduler(SchedulerConfig config,
                     std::shared_ptr<PagedKVPool> kv_pool,
                     std::shared_ptr<RadixPrefixCache> prefix_cache)
    : config_(config),
      kv_pool_(std::move(kv_pool)),
      prefix_cache_(std::move(prefix_cache)) {
  INFERSYS_CHECK(kv_pool_ != nullptr, "Scheduler requires non-null PagedKVPool");
  INFERSYS_CHECK(config_.max_num_seqs > 0 && config_.max_num_batched_tokens > 0,
                 "Scheduler budget limits must be positive");
}

int64_t Scheduler::add_request(std::vector<int32_t> prompt_tokens,
                               SamplingParams sampling) {
  INFERSYS_CHECK(!prompt_tokens.empty(), "Prompt tokens cannot be empty");
  int64_t id = next_seq_id_++;
  SequenceRequest req;
  req.seq_id = id;
  req.prompt_tokens = std::move(prompt_tokens);
  req.sampling = sampling;
  req.status = SequenceStatus::WAITING;
  req.num_computed_tokens = 0;
  requests_.emplace(id, std::move(req));
  waiting_queue_.push_back(id);
  return id;
}

const SequenceRequest& Scheduler::get_request(int64_t seq_id) const {
  auto it = requests_.find(seq_id);
  INFERSYS_CHECK(it != requests_.end(), "Unknown request seq_id: " << seq_id);
  return it->second;
}

bool Scheduler::ensure_free_blocks(int64_t blocks_needed) {
  if (kv_pool_->num_free_blocks() >= blocks_needed) return true;
  if (config_.enable_prefix_caching && prefix_cache_ != nullptr) {
    int64_t deficit = blocks_needed - kv_pool_->num_free_blocks();
    prefix_cache_->evict(deficit);
  }
  return kv_pool_->num_free_blocks() >= blocks_needed;
}

// ============================================================================
// TODO(Lab3.2): Implement Continuous Batching + Chunked Prefill Scheduler
// ============================================================================

ScheduleStepOutput Scheduler::schedule_next_step() {
  // Hints:
  //   Maintain `int64_t token_budget = config_.max_num_batched_tokens;`.
  //
  //   Phase 1 — Schedule already-RUNNING sequences:
  //     Iterate through `running_queue_`:
  //       - Compute `uncomputed = req.total_tokens() - req.num_computed_tokens` (>= 1).
  //       - For Decode (`uncomputed == 1`): needs 1 token from `token_budget`.
  //       - For in-progress Chunked Prefill (`uncomputed > 1`):
  //           `step_tokens = config_.enable_chunked_prefill ? std::min(uncomputed, token_budget) : uncomputed`.
  //       - If `token_budget == 0`, keep remaining running seqs in `running_queue_` for next step.
  //       - Check `needed_blocks = kv_pool_->blocks_needed_for(seq_id, step_tokens)`.
  //         Call `ensure_free_blocks(needed_blocks)`.
  //         If STILL insufficient blocks: preempt the newest sequence from the back of
  //         `running_queue_` (`kv_pool_->free_sequence(victim)`, reset `victim.num_computed_tokens = 0`,
  //         `victim.status = WAITING`, `waiting_queue_.push_front(victim)`, record in `preempted_seq_ids`).
  //       - Once blocks are available: `kv_pool_->append_tokens(seq_id, step_tokens)`,
  //         push `SequenceStepInput{seq_id, req.num_computed_tokens, slice_of_tokens}`,
  //         push `emit_token = (req.num_computed_tokens + step_tokens == req.total_tokens())`,
  //         subtract `step_tokens` from `token_budget`.
  //
  //   Phase 2 — Admit WAITING sequences while `running_queue_.size() < config_.max_num_seqs`
  //             and `token_budget > 0`:
  //       - Peek `seq_id = waiting_queue_.front()`.
  //       - Query `PrefixMatchResult match` from `prefix_cache_` if `enable_prefix_caching`
  //         (remember: if we end up NOT admitting `seq_id` due to OOM/budget, release any
  //          `matched_blocks` refs via `dec_block_ref` so we don't leak refcounts!).
  //       - `uncached_total = req.total_tokens() - match.matched_tokens`.
  //       - If `!enable_chunked_prefill && uncached_total > token_budget`, stop admitting
  //         (unless `running_queue_.empty()`, in which case allow full prompt or check config).
  //       - `step_tokens = enable_chunked_prefill ? std::min(uncached_total, token_budget) : uncached_total`.
  //       - Check blocks needed (`ceil((match.matched_tokens + step_tokens)/bs) - match.matched_blocks.size()`),
  //         call `ensure_free_blocks(...)`. If insufficient, release `match.matched_blocks` refs and stop admitting!
  //       - Pop from `waiting_queue_`, set `req.status = RUNNING`, `req.num_computed_tokens = match.matched_tokens`,
  //         `kv_pool_->allocate_sequence(seq_id, step_tokens, match.matched_blocks, match.matched_tokens)`,
  //         push to `running_queue_` and `scheduled_seqs`, update `token_budget`.
  INFERSYS_TODO("Lab3.2", "Implement Scheduler::schedule_next_step()");
}

std::vector<std::pair<int64_t, int32_t>> Scheduler::update_after_step(
    const ScheduleStepOutput& sched_out,
    const std::vector<int32_t>& sampled_token_ids) {
  // Hints:
  //   - Validate `sampled_token_ids.size() == sched_out.scheduled_seqs.size()`.
  //   - For each `i`:
  //       1. `req.num_computed_tokens += sched_out.scheduled_seqs[i].token_ids.size()`.
  //       2. If `config_.enable_prefix_caching && prefix_cache_ != nullptr`:
  //            Insert newly completed full blocks of `req` into `prefix_cache_`.
  //       3. If `sched_out.emit_token[i]` is true:
  //            `int32_t tok = sampled_token_ids[i];`
  //            `req.output_tokens.push_back(tok);`
  //            `emitted.emplace_back(req.seq_id, tok);`
  //            Check termination:
  //              `bool hit_eos = (!req.sampling.ignore_eos && req.sampling.eos_token_id >= 0 && tok == req.sampling.eos_token_id);`
  //              `bool hit_max = (static_cast<int64_t>(req.output_tokens.size()) >= req.sampling.max_new_tokens);`
  //              If `hit_eos || hit_max`:
  //                `req.status = SequenceStatus::FINISHED;`
  //                Remove `req.seq_id` from `running_queue_` and call `kv_pool_->free_sequence(req.seq_id)`.
  (void)sched_out;
  (void)sampled_token_ids;
  INFERSYS_TODO("Lab3.2", "Implement Scheduler::update_after_step()");
}

}  // namespace infersys
