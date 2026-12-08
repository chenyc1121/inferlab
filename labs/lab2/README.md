# Lab 2: PagedAttention 与多态混合状态池

> **目标**：借鉴操作系统虚拟内存分页思想消除 KV Cache 显存碎片，设计面向阶段二（`Qwen4` 混合注意力）无缝扩展的 `HybridStateManager` 与 `ForwardBatch` 协议，并亲手编写基于 **Warp 级 Online Softmax** 的 Paged Attention CUDA Kernel。

---

## 1. 背景与架构核心

在 Lab 1 的思考题中你已经看到：为每个请求静态预分配 `[max_seq_len]` 连续显存，不仅产生严重内部/外部碎片，还无法在多请求间共享公共前缀（如 System Prompt）。

**PagedAttention 的虚拟→物理两级寻址**：
```text
Logical Sequence Tokens:  [Tok0..Tok15]   [Tok16..Tok31]   [Tok32..Tok34 (3/16 used)]
                                │               │                   │
Sequence Block Table:     [   blk 7   ,     blk 2      ,         blk 19            ]
                                │               │                   │
Physical PagedKVPool:     ... [Block 2] ... [Block 7] ........... [Block 19] ...
```

**面向阶段二的前瞻抽象（`LayerStatePoolBase` & `HybridStateManager`）**：
- 本 Lab 引入多态基类 [LayerStatePoolBase](../../csrc/state/paged_kv_pool.h) 和协调器 [HybridStateManager](../../csrc/state/state_manager.h)：
  - **阶段一（Qwen3-8B）**：仅挂载一个 `PagedKVPool` 管理全部 36 层；
  - **阶段二（Qwen4-35B-A3B，Lab 6）**：只需通过 `register_auxiliary_pool()` 额外挂载一个 `RecurrentStatePool`（管理 30 层 Gated DeltaNet 固定槽位状态）与 `SparseKVIndexerPool`（管理 10 层 QSA 块摘要索引），上层调度器无需重写！
- 同时引入统一批处理协议 **[ForwardBatch](../../csrc/engine/forward_batch.h)**：用扁平化的 `token_ids`、`positions`、`slot_mapping`、`cu_seqlens_q`、`seq_lens`、`block_tables` 同时表达 **Prefill、Batched Decode 以及 Lab 3 的混合 Chunked Prefill + Decode**！

---

## 2. 实验任务（共 3 个 Task）

### Task 2.1：`PagedKVPool` 物理块分配与引用计数
- **文件**：[csrc/state/paged_kv_pool.cc](../../csrc/state/paged_kv_pool.cc)（头文件见 [paged_kv_pool.h](../../csrc/state/paged_kv_pool.h)）
- **需要实现**：
  - `blocks_needed_for(seq_id, num_new_tokens)`：优先利用当前序列尾块的剩余槽位（slack），只有跨过 `block_size_` 边界时才申请新物理块！
  - `allocate_sequence` / `append_tokens` / `free_sequence`
  - `get_slot_mapping(seq_id, start_pos, num_tokens)`：计算每个逻辑位置的物理槽位 `phys_block * block_size + offset`。
  - `inc_block_ref` / `dec_block_ref`：维护每个物理块的引用计数，当且仅当 `ref_count == 0` 时归还至 `free_blocks_`（为 Lab 3 的 `RadixPrefixCache` 共享前缀打好基础）。

### Task 2.2：`HybridStateManager::build_forward_batch`
- **文件**：[csrc/state/state_manager.cc](../../csrc/state/state_manager.cc)
- **需要实现**：
  - 将一批活跃请求的 `SequenceStepInput` 打包成扁平化 GPU 张量写入 `ForwardBatch`（`block_tables` 不足最大块数的列填 `-1`；若所有请求本步都只有 1 个 token，则标记 `is_decode_only = true`）。

### Task 2.3：Paged KV Scatter、Paged Attention CUDA Kernels 与 `Qwen3Model::forward_batch`
- **文件**：[csrc/kernels/paged_attention.cu](../../csrc/kernels/paged_attention.cu) 与 [csrc/models/qwen3.cc](../../csrc/models/qwen3.cc)
- **需要实现**：
  - `reshape_and_cache_kv_bf16`：按 `slot_mapping` 将新算出的 K/V 直接散列写入物理块池（**注意**：若 `slot_mapping[t] < 0` 必须跳过不写，这是 Lab 4 CUDA Graph Padding 安全性的关键保护！）。
  - `paged_decode_attention_bf16`：推荐每个 `(q_head, seq_idx)` 分配 1 个 Warp（32 线程），当 `head_dim = 128` 时每个线程寄存器仅持有 4 个维度，通过 `__shfl_xor_sync` 蝶形归约点积并在寄存器内完成 **Online Softmax**（同样对 `seq_lens[b] == 0` 输出全 0）。
  - `paged_prefill_attention_bf16` + `gather_last_tokens_bf16`：支持变长 Ragged Batch（含混合 Prefill + Decode）。
  - `Qwen3Model::forward_batch`：用 `ForwardBatch` 跑通完整多序列批处理推理！

---

## 3. 编译与验收（Grader）

```bash
bash scripts/build.sh
./build/test_lab2_cpp
PYTHONPATH=python pytest -v tests/lab2/test_lab2.py
```

---

## 4. 思考题

1. **`block_size`（例如 16 vs 64 vs 256）如何权衡？** 增大 `block_size` 对内部显存碎片、GPU 访存连续性（Coalescing），以及 Lab 3 中 Prefix Cache 的命中粒度分别有什么影响？
2. 在你的 `paged_decode_attention_bf16` 实现中，当单个请求的上下文拉长到 `32768` tokens 而 `batch_size = 1` 时，总共只启动了 `32`（`num_q_heads`）个线程块，而 A100 有 **108 个 SM**！此时 GPU 利用率会发生什么问题？业界常用的 **FlashDecoding / Split-K（Partition-KV）** 是如何解决这个问题的？
