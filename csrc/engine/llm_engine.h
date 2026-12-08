#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "core/allocator.h"
#include "models/qwen3.h"
#include "scheduler/scheduler.h"
#include "state/paged_kv_pool.h"
#include "state/radix_cache.h"
#include "state/state_manager.h"

namespace infersys {

class CudaGraphRunner;  // Forward-declared for Lab 4 optional decode graph integration

struct TokenStreamChunk {
  std::vector<int32_t> token_ids;
  bool finished = false;
};

// End-to-end C++20 Serving Engine with dedicated GIL-free background loop.
class LLMEngine {
 public:
  LLMEngine(std::shared_ptr<Qwen3Model> model,
            std::shared_ptr<PagedKVPool> kv_pool,
            SchedulerConfig sched_config,
            size_t scratch_capacity_bytes = 256ULL * 1024 * 1024);
  ~LLMEngine();

  LLMEngine(const LLMEngine&) = delete;
  LLMEngine& operator=(const LLMEngine&) = delete;

  // Attach a Lab 4 CudaGraphRunner to accelerate decode-only batches.
  void attach_cuda_graph_runner(std::shared_ptr<CudaGraphRunner> runner) {
    graph_runner_ = std::move(runner);
  }

  // Thread-safe request submission (safe to call while background loop is running).
  int64_t submit_request(std::vector<int32_t> prompt_tokens,
                         SamplingParams sampling = {});

  // --- TODO(Lab3.3): Implement step(), background thread & streaming queues ---

  // Execute one synchronous engine iteration (schedule -> forward -> sample -> update).
  // Returns number of sequences scheduled in this step (0 if idle).
  int64_t step();

  // Start / stop dedicated C++ background worker thread (bypasses Python GIL).
  void start_background_loop();
  void stop_background_loop();
  bool is_loop_running() const { return loop_running_.load(std::memory_order_relaxed); }

  // Non-blocking poll of newly generated tokens for `seq_id`.
  TokenStreamChunk poll_request(int64_t seq_id);

  // Blocking wait until >= 1 new token arrives OR `seq_id` finishes (releases GIL in Python!).
  TokenStreamChunk wait_request_next(int64_t seq_id);

  RadixPrefixCache* prefix_cache() { return prefix_cache_.get(); }
  PagedKVPool& kv_pool() { return *kv_pool_; }

 private:
  struct RequestStreamState {
    std::vector<int32_t> unread_tokens;
    bool finished = false;
  };

  void worker_loop();

  std::shared_ptr<Qwen3Model> model_;
  std::shared_ptr<PagedKVPool> kv_pool_;
  std::shared_ptr<RadixPrefixCache> prefix_cache_;
  std::unique_ptr<HybridStateManager> state_mgr_;
  std::unique_ptr<Scheduler> scheduler_;
  std::shared_ptr<CudaGraphRunner> graph_runner_;
  CudaArenaAllocator scratch_arena_;

  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_output_;
  std::unordered_map<int64_t, RequestStreamState> stream_states_;

  std::atomic<bool> loop_running_{false};
  std::atomic<bool> stop_requested_{false};
  std::thread worker_thread_;
};

}  // namespace infersys
