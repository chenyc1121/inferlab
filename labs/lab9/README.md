# Lab 9: MTP 原生投机解码与混合循环态回滚（全课程收官战）

> **目标**：把我们在整个两阶段 10 个 Lab 里埋下的所有架构伏笔全部合龙——点亮 `Qwen4-35B-A3B` 权重中自带的 **`mtp.*` 多词预测投机头**，实现“轻量单层 MTP 连续猜词 $K$ 步 + 40 层主模型单次并行验证 $K+1$ 词”，并攻克混合线性注意力架构最硬核的系统难题：**Draft 被拒时的异构状态协同回滚（Paged KV 截断 + QSA Indexer 截断 + Gated DeltaNet 循环态 Snapshot/Rollback + PLE N-gram 历史回滚）**！

---

## 1. 背景：为什么 MTP 在 `Qwen4-35B-A3B` 上能白捡 2~3× 单用户解码提速？

回顾 Lab 7 的思考题：在单请求（`batch_size = 1`）Decode 时，主模型每跑一步要跨越 40 层读取数 GB 的 MoE 权重，只吐出 `1` 个 token，Tensor Core 算力大量闲置。
- **真实 `Qwen4-35B-A3B` 自带的 `mtp.*` 模块结构**（直接来自 `model.safetensors.index.json`）：
  - 包含 `pre_fc_norm_embedding` + `fc_embedding`、`pre_fc_norm_hidden` + `fc_hidden`、**仅 1 层** `mtp.layers.0`（QSA + MoE）与 `mtp.hyper_connection_mixer`，并**零显存开销共享主模型的 `embed_tokens` 和 `lm_head`**！
  - 因为只有 1 层（开销约为 40 层主模型的 ~1/40），连猜 $K = 3$ 个候选词 $[\hat{t}_1, \hat{t}_2, \hat{t}_3]$ 几乎不花时间；
  - 接着把 $[t_0, \hat{t}_1, \hat{t}_2, \hat{t}_3]$ 共 `4` 个 token **打包成一次 `last_token_only = false` 的主模型前向**同时算出 4 个位置的真实预测 $[\tilde{t}_1, \tilde{t}_2, \tilde{t}_3, \tilde{t}_4]$：
    - 读取一次主模型权重的带宽成本几乎与 `1` 个 token 相同，但如果 3 个全猜中，一步直接白拿 **`3 + 1 = 4` 个无损 token**！即使第 1 个就猜错（`a = 0`），也至少保底拿到主模型算出的真实 $\tilde{t}_1$（绝不负优化 token 数，且输出与逐词贪婪解码 **100% 数学无损一致**）！

### 为什么混合架构（Gated DeltaNet + QSA + PLE）的投机回滚比普通 Transformer 难得多？
在阶段一纯 KV 模型（如 `Qwen3-8B`）里，假如猜了 3 个词只对 1 个（后 2 个被拒），KV Cache 只需要把 `seq_len -= 2`，下次直接覆盖那 2 个旧槽位就完事了。

但在 `Qwen4-35B-A3B` 中，当你把 `[t_0, \hat{t}_1, \hat{t}_2, \hat{t}_3]` 一次性送进主模型并行验证时，**四种截然不同的有状态组件都被那 2 个错误的候选词污染了**：

| 状态组件 | 被污染方式 | 回滚策略 |
| :--- | :--- | :--- |
| **10 层 QSA `PagedKVPool`** | 追加写入了尾部 KV 槽位 | `truncate_sequence(seq_id, start_pos + a + 1)` 截断并释放多余块引用 |
| **10 层 `QSAIndexerPool`** | 推进了 4-token 块计数/尾缓冲 | `truncate_sequence(seq_id, start_pos + a + 1)` |
| **30 层 `RecurrentStatePool`** | **`conv_state` 与 FP32 `ssm_state` 矩阵被原地覆盖更新（不可逆！）** | 验证前 `snapshot_sequence()`，被拒时 **`rollback_sequence()` 恢复快照并仅重放已接受前缀**（或保存验证步中间循环态直接回填！） |
| **第 1 层 `EngramPrefetcher`** | CPU 侧 2-token N-gram 滑动窗口被推进 | `snapshot_history()` / `rollback_history()` |

> **工程进阶优化提示**：你在实现 `verify_and_rollback` 时，可以先用最清晰的“验证前 `snapshot` → 被拒时 `rollback` + 对已接受的 `a + 1` 个词推进循环态”保证 100% 无损正确；更进一步，可以参考 HuggingFace `modeling_qwen4_moe.py` 的技巧——在验证这 $K+1$ 个词时直接顺手把每一步的中间循环态缓存在 `snap_pool` 的 $K+1$ 个临时槽位里，一旦确定接受长度 $a$，**连重放都不用，直接 `O(1)` 拷回第 $a$ 步的循环态快照**！

---

## 2. 实验任务（共 2 个 Task）

### Task 9.1：原生 MTP 多步候选词起草（`draft_tokens`）
- **文件**：[csrc/engine/mtp_speculative_runner.cc](../../csrc/engine/mtp_speculative_runner.cc)（头文件见 [mtp_speculative_runner.h](../../csrc/engine/mtp_speculative_runner.h)）
- **需要实现**：融合上一步目标模型隐藏态与当前词向量，驱动 `mtp.layers.0` 连续起草 $K$ 个候选词。

### Task 9.2：并行目标验证与四路异构状态无损回滚（`verify_and_rollback` + `PagedKVPool::truncate_sequence`）
- **文件**：[csrc/engine/mtp_speculative_runner.cc](../../csrc/engine/mtp_speculative_runner.cc) 与 [csrc/state/paged_kv_pool.cc](../../csrc/state/paged_kv_pool.cc)
- **需要实现**：`PagedKVPool::truncate_sequence` 与 `Qwen4MTPRunner::verify_and_rollback`。

---

## 3. 编译与验收（Grader）

```bash
bash scripts/build.sh
./build/test_lab9_cpp
PYTHONPATH=python pytest -v -s tests/lab9/test_lab9.py
```

---

## 4. 全课程终极思考题

1. 当并发请求数（`batch_size`）从 `1` 增加到 `64` 时，MTP 投机解码的加速比会上升还是下降？为什么高负载 Serving 引擎会根据当前 Running Queue 的 `batch_size` **动态开关或自适应调整投机步数 $K$**？
2. 回顾从 **Lab 0 到 Lab 9** 你的整套推理框架：如果要把它从单张 A100 80GB 扩展到你机器上的 **全部 4 张 A100 80GB PCIe**，对 `Qwen4-35B-A3B` 的 **Gated DeltaNet + QSA + 256-Expert MoE + 41GB Host Engram**，你会选择 **TP=4（张量并行）**、**EP=4（专家并行）** 还是混合并行？PCIe（无 NVLink）带宽会如何决定你的切分边界？
