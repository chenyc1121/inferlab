# Lab 3: 迭代级调度器、Chunked Prefill 与 Radix 前缀缓存

> **目标**：构建现代高吞吐 LLM Serving 框架的“大脑”——实现块级 **Radix Tree Prefix Cache**、支持 **Token Budget 驱动的 Chunked Prefill** 与 **Continuous Batching** 的迭代级调度器，以及完全绕开 Python GIL 的 C++ 后台执行循环 `LLMEngine`。

---

## 1. 背景与三大核心机制

### 1.1 为什么需要 Chunked Prefill？
在没有 Chunked Prefill 的传统 Continuous Batching 中：一旦新到达一个 8192 tokens 的长请求，引擎会停下手头正在 Decode 的 32 个用户请求，花几百毫秒做完整条 Prefill——导致所有在线用户的输出突然卡顿（**TPOT P99 尖峰**）。
- **Chunked Prefill 的解法**：调度器每步设定统一的 **`max_num_batched_tokens`（Token Budget，如 512）**：
  1. **优先满足在跑的 Decode 请求**（32 个请求只扣掉 32 个 token 预算）；
  2. 剩余 `480` 个 token 预算切分给长 Prompt 的一段 **Prefill Chunk**，与 32 个 Decode 请求**打包在同一个 `ForwardBatch` 里一次跑完**！
  3. **关键细节**：只有当某请求在本步算到了其当前已知序列的**最后一个 token**（`emit_token[i] == true`）时，它的输出 logits 才会采样生成新 token；中间的 Prefill Chunk 只填充 KV Cache，不吐新词！

### 1.2 Radix Tree Prefix Cache 与引用计数契约
多轮对话和 Agent 场景中，大量请求共享相同的 System Prompt 和工具定义：
- 以 `block_size` 个连续 token ID 为一条树边构建 Radix Tree；
- **引用计数生命周期**：
  - 块在树中缓存时持有 `1` 个基准引用（`ref_count == 1`）；
  - 活跃请求命中该块时 `inc_block_ref`（`ref_count >= 2`，**被钉住不可驱逐**）；
  - 当 `PagedKVPool` 显存不足时，调度器调用 `RadixPrefixCache::evict(deficit)`，按 **LRU（最小 `last_access_tick`）** 顺序驱逐 `ref_count == 1` 的叶子节点！
- **特别注意**：`match_prefix(prompt)` 最多匹配 `(prompt.size() - 1) / block_size` 个块——**必须至少留 1 个 token 不跳过**，否则前向没有输入 query token 就算不出下一个词的 logits！

### 1.3 脱离 GIL 的 C++ `LLMEngine` 后台线程
Python 的 GIL 会严重限制高并发请求调度与流式回吐。`LLMEngine` 在 C++ 侧启动独立 `worker_thread_`，在无请求时通过 `std::condition_variable` 休眠（零 CPU 空转），Python 侧调用 `wait_request_next` 时释放 GIL，实现真正的零阻塞流式推理。

---

## 2. 实验任务（共 3 个 Task）

### Task 3.1：`RadixPrefixCache` 匹配、插入与 LRU 驱逐
- **文件**：[csrc/state/radix_cache.cc](../../csrc/state/radix_cache.cc)（头文件见 [radix_cache.h](../../csrc/state/radix_cache.h)）
- **需要实现**：`match_prefix`、`insert_prefix`、`evict`。

### Task 3.2：迭代级 `Scheduler`（Continuous Batching + Chunked Prefill + Preemption）
- **文件**：[csrc/scheduler/scheduler.cc](../../csrc/scheduler/scheduler.cc)（头文件见 [scheduler.h](../../csrc/scheduler/scheduler.h)）
- **需要实现**：`schedule_next_step` 与 `update_after_step`（含 KV 块不足时优先驱逐 Radix Cache、仍不足时抢占最新 Running 请求回退至 Waiting 队列）。

### Task 3.3：`LLMEngine` 执行步与后台流式循环
- **文件**：[csrc/engine/llm_engine.cc](../../csrc/engine/llm_engine.cc)（头文件见 [llm_engine.h](../../csrc/engine/llm_engine.h)）
- **需要实现**：`step`、`worker_loop`、`wait_request_next`。

---

## 3. 编译与验收（Grader）

```bash
bash scripts/build.sh
./build/test_lab3_cpp
PYTHONPATH=python pytest -v tests/lab3/test_lab3.py
```

---

## 4. 思考题

1. **Chunked Prefill 的双刃剑**：把 `max_num_batched_tokens` 调得很小（如 64）vs 调得很大（如 4096），对 **TTFT（首字延迟）**、**TPOT P99（解码尾延迟）** 以及 **Decode 步捎带（Piggyback）权重读取的算力利用率** 分别有什么影响？
2. **前瞻阶段二（Qwen4 混合架构）**：在纯 KV 模型里，Prefix Cache 可以按任意 `block_size` 边界复用前缀；但在阶段二 `Qwen4-35B-A3B` 中，有 30 层是 **Gated DeltaNet 循环状态**（只能从头递推，不能从中间切片）。为什么我们在 `PrefixMatchResult` 和 Radix `Node` 上提前预留了 `recurrent_ckpt_id`？到 Lab 6/9 时你会如何设计它的快照频率与显存上限？
