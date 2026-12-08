# Lab 6: 混合注意力引擎（Gated DeltaNet + Qwen Sparse Attention）

> **目标**：进入阶段二 `Qwen4-35B-A3B`！基于已下载权重的真实 `Qwen4MoeTextModel` 架构，扩展 `HybridStateManager` 加入 **O(1) 恒定显存的 `RecurrentStatePool`** 与 **`QSAIndexerPool`**，亲手实现 **Gated DeltaNet 线性注意力** 与 **Qwen Sparse Attention (QSA) 动态块检索注意力**。

---

## 1. 真实 `Qwen4-35B-A3B` 混合主干架构解析

核对 `weights/Qwen4-35B-A3B/config.json` 与 HuggingFace `modeling_qwen4_moe.py` 后，`Qwen4-35B-A3B` 的 40 层主干采用 **10 组 `3 × linear_attention + 1 × indexed_attention`** 交替排布：

```text
Layer 0, 1, 2  : Gated DeltaNet (linear_attention)  ──► 固定 2 MiB FP32 循环矩阵 S [32, 128, 128] + Conv态!
Layer 3        : Qwen Sparse Attention (QSA)        ──► 4-token 压缩块 Indexer 选 Top-512 块 (~2048 tokens)!
... (重复 10 组，共 30 层 GDN + 10 层 QSA = 40 层)
```

### 与阶段一 `Qwen3-8B` 的 4 个关键算子细节差异（务必留心！）

1. **`(1 + weight)` Grouped RMSNorm（`Qwen4MoeTextRMSNorm`）**：
   - `Qwen4` 的归一化权重初始化为 `0`，计算公式为 `x_norm * (1.0 + weight)`（而 `Qwen3` 是 `x_norm * weight`）！并且对 4 流超连接（`hc_count = 4, hidden_size = 2048` → `8192` 维）支持按 `group_size = 2048` 分组归一化。
   - **例外**：Gated DeltaNet 出口处的 `Qwen4MoeTextRMSNormGated` 权重初始化为 `1`，公式为 `(weight * rmsnorm(x)) * sigmoid(z)`（**不加 1**！）。
2. **Gated DeltaNet 的数学精髓（Delta Rule 更新）**：
   - 传统线性注意力一直往状态矩阵 $S$ 里无脑累加 $k_t v_t^T$，上下文一长就会“记忆过载”；
   - **Gated DeltaNet** 先用当前 $k_t$ 去读旧记忆预测值 $\hat{v}_t = S_{t-1}^T k_t$，**只把预测残差（Delta） $(v_t - \hat{v}_t)$ 按门控速率 $\beta_t$ 写进衰减后的状态矩阵**：
     $$S_t = e^{g_t} S_{t-1} + k_t \big(\beta_t (v_t - S_{t-1}^T k_t)\big)^T, \qquad o_t = S_t^T q_t$$
   - 注意：`q_t` 和 `k_t` 在进核前先做 **FP32 L2Norm**，且 `num_v_heads = 32` 是 `num_k_heads = 16` 的 2 倍（Grouped Value Heads），`S` 固定以 **FP32** 存储保证百万上下文数值不发散！
3. **Partial RoPE（`partial_rotary_factor = 0.25`）**：
   - QSA 的 `head_dim = 256`（Indexer 的 `head_dim = 128`），但 RoPE 只旋转前 **64 维**（`256 * 0.25 = 64`，`rope_theta = 1e7`），后 192 维直接透传！
4. **QSA 块压缩索引器 + 输出 Sigmoid 门控**：
   - Indexer 把历史每 `4` 个连续 token 的 Indexer Key 取均值压缩成 1 个摘要向量，通过 `sum_h relu(q_h · k_group) / sqrt(128)` 打分，选出得分最高的 **512 个块（2048 tokens）+ 当前未满 4 个词的尾部**参与 Paged Attention，大幅砍掉百万长文本的 KV 带宽；最后 `q_proj` 切出的另一半 `gate` 做 `attn_out * sigmoid(gate)`。

---

## 2. 实验任务（共 3 个 Task）

### Task 6.1：`RecurrentStatePool` 恒定显存槽位与 Snapshot/Rollback
- **文件**：[csrc/state/recurrent_state_pool.cc](../../csrc/state/recurrent_state_pool.cc)（头文件见 [recurrent_state_pool.h](../../csrc/state/recurrent_state_pool.h)）
- **需要实现**：`allocate_sequence`（注意清零旧槽位！）、`free_sequence`、`snapshot_sequence`、`rollback_sequence`。

### Task 6.2：Qwen4 归一化、Partial RoPE 与 Gated DeltaNet Kernels
- **文件**：[csrc/kernels/qwen4_attention.cu](../../csrc/kernels/qwen4_attention.cu)
- **需要实现**：`qwen4_rmsnorm_plus1_bf16`、`qwen4_rmsnorm_gated_bf16`、`qwen4_partial_rope_inplace_bf16`、`gated_deltanet_causal_conv1d_silu_bf16`、`gated_deltanet_recurrent_bf16`。

### Task 6.3：QSA 稀疏块筛选与门控稀疏 Paged Decode Attention
- **文件**：[csrc/kernels/qwen4_attention.cu](../../csrc/kernels/qwen4_attention.cu)
- **需要实现**：`qsa_indexer_select_groups_bf16`、`qsa_sparse_decode_attention_bf16`。

---

## 3. 编译与验收（Grader）

```bash
bash scripts/build.sh
./build/test_lab6_cpp
PYTHONPATH=python pytest -v tests/lab6/test_lab6.py
```

---

## 4. 思考题

1. **算一笔 1M（100 万）上下文的显存对比账**：
   - 如果是纯注意力模型（40 层都是 GQA 2 KV heads, `head_dim=256`, BF16），单条 1,000,000 tokens 请求的 KV Cache 需要多少 GB？
   - 在 `Qwen4-35B-A3B`（30 层 Gated DeltaNet + 10 层 QSA）中，30 层 GDN 一共占多少 MB？10 层 QSA 的 KV Cache + Indexer 占多少 GB？Decode 单步实际从 HBM 读取的 KV 数据量又减少了多少倍？
2. 为什么 Gated DeltaNet 的循环状态矩阵 $S$ 必须使用 `FP32`（`mamba_ssm_dtype: "float32"`）而不是 `BF16`？
