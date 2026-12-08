# Lab 1: Qwen3-8B 单请求前向与数值对齐

> **目标**：基于 Lab 0 的 `Tensor`、`CudaArenaAllocator`、`SafetensorsArchive` 与 `cuBLASLt`，亲手实现 `Qwen3` 解码器主链路算子与单请求自回归推理，并与 HuggingFace `Qwen3ForCausalLM` 实现逐算子、逐步 logits 对齐。

---

## 1. 背景：Qwen3 与经典 Llama 的关键差异

`Qwen3-8B` 采用 36 层 Dense Decoder 架构（`hidden_size=4096`, `intermediate_size=12288`, `32 Q heads / 8 KV heads`, `head_dim=128`, `rope_theta=1e6`）。在动手写前向时，有两个**最容易导致与 HuggingFace 数值对不上的高频陷阱**：

1. **独立的每头 QK-Norm（`use_qk_norm = true`）**：
   - 在 `q_proj` 和 `k_proj` 线性投影**之后**、施加 RoPE **之前**，需要对每个注意力头在 `head_dim = 128` 维度上独立做一次 RMSNorm（权重 `q_norm.weight` 和 `k_norm.weight` 形状均为 `[128]`，所有头共享这 128 个缩放参数）。
   - **架构技巧**：无需专门为 QK-Norm 再写一个新 Kernel！只要用 Lab 0 的 `Tensor::view()` 把 `Q` 零拷贝重塑为 `[num_tokens * num_q_heads, head_dim]`，直接调用同一个 `rmsnorm_bf16` 即可！
2. **Split-Half（NeoX 风格）RoPE 旋转配对**：
   - 原始 RoPE 论文把相邻奇偶维 `(2i, 2i+1)` 配对旋转；但 HuggingFace 的 `Llama` / `Qwen2` / `Qwen3` 全部采用**前后对半配对 `(i, i + head_dim / 2)`**！如果写成相邻配对，单步输出就会彻底乱码。

```text
token_ids [T]
  │
  ▼  embedding_lookup_bf16
hidden [T, 4096]
  │
  ├──► (× 36 Layers)
  │      ├── rmsnorm_bf16 (input_layernorm)
  │      ├── LinearOp: q_proj [T, 4096], k_proj [T, 1024], v_proj [T, 1024]
  │      ├── rmsnorm_bf16 on Q [T*32, 128] & K [T*8, 128]  ◄── QK-Norm!
  │      ├── rope_inplace_bf16 (split-half, theta=1e6)
  │      ├── append_naive_kv_cache_bf16
  │      ├── causal_gqa_attention_naive_bf16 (32Q : 8KV, 4x GQA)
  │      ├── LinearOp: o_proj + residual_add_inplace_bf16
  │      ├── rmsnorm_bf16 (post_attention_layernorm)
  │      └── LinearOp: gate_proj & up_proj ──► swiglu_bf16 ──► down_proj + residual_add
  │
  ├──► slice last token [1, 4096] (当 last_token_only = true)
  ├──► rmsnorm_bf16 (final_norm)
  └──► LinearOp: lm_head ──► logits [1, 151936] ──► argmax_sample_bf16
```

> **前瞻设计提示**：注意 `Qwen3LayerWeights` 中所有的投影层都已是抽象接口 `std::shared_ptr<LinearOp>`（定义于 [csrc/quant/linear_op.h](../../csrc/quant/linear_op.h)）。本 Lab 默认挂载 `BF16LinearOp`，到 **Lab 5** 接入 `W8A8LinearOp` 时，你今天写的 `Qwen3Model` 前向代码**一行都不用改**即可跑在 A100 INT8 Tensor Core 上！

---

## 2. 实验任务（共 3 个 Task）

### Task 1.1：基础算子与归一化 CUDA Kernels
- **文件**：[csrc/kernels/elementwise.cu](../../csrc/kernels/elementwise.cu)（声明见 [elementwise.h](../../csrc/kernels/elementwise.h)）
- **需要实现**：
  - `embedding_lookup_bf16`：根据 `INT32` `token_ids` 查表写出 `[T, hidden_size]`。
  - `rmsnorm_bf16`：FP32 平方均值归约 + `rsqrtf(mean_sq + eps)`，支持 `out` 与 `x` 原地别名（in-place）。
  - `rope_inplace_bf16`：按 `(i, i + head_dim / 2)` 对 `Q` 和 `K` 原地施加旋转位置编码。
  - `swiglu_bf16`：`silu(gate) * up`（在 FP32 中计算激活再转回 BF16）。
  - `residual_add_inplace_bf16`：`x += residual`。

### Task 1.2：连续 Naive KV Cache 与 Causal GQA Attention
- **文件**：[csrc/kernels/attention_naive.cu](../../csrc/kernels/attention_naive.cu)（声明见 [attention_naive.h](../../csrc/kernels/attention_naive.h)）
- **需要实现**：
  - `append_naive_kv_cache_bf16`：将新步产生的 `k`、`v` 写入预分配缓存 `[start_pos : start_pos + T]`。
  - `causal_gqa_attention_naive_bf16`：同时支持 Prefill（`T > 1`，带因果掩码 `s <= start_pos + t`）和 Decode（`T == 1`），使用 GQA 映射 `kv_head = q_head / (num_q_heads / num_kv_heads)` 与 **FP32 Online Softmax**。

### Task 1.3：`Qwen3Model::forward_naive` 与贪婪采样
- **文件**：[csrc/models/qwen3.cc](../../csrc/models/qwen3.cc) 与 [csrc/kernels/sampling.cu](../../csrc/kernels/sampling.cu)
- **需要实现**：
  - `argmax_sample_bf16`：对 `[B, vocab_size]` logits 每行做并行归约求最大 token ID（值相同时取较小下标）。
  - `Qwen3Model::forward_naive`：串联完整 36 层前向；**必须使用 `scratch_arena.mark()` 与 `rewind()` 管理所有中间激活张量**，确保连续 Decode 1000 步后 `scratch_arena.used()` 零增长！当 `last_token_only == true` 时，只在最后一步 `final_norm` + `lm_head` 前切片最后 1 个 token，避免 Prefill 在 `151936` 大词表上浪费算力。

---

## 3. 编译与验收（Grader）

```bash
bash scripts/build.sh

# 1. C++ 算子级单测
./build/test_lab1_cpp

# 2. Python Grader：与 PyTorch 逐算子比对 + HuggingFace Qwen3ForCausalLM 迷你模型 Prefill & 多步自回归对齐
PYTHONPATH=python pytest -v tests/lab1/test_lab1.py
```

---

## 4. 思考题

1. **算一笔显存浪费账**：对于 `Qwen3-8B`（36 层，8 KV heads，`head_dim=128`，BF16），如果用本 Lab 的 `NaiveKVCache` 为 32 个并发请求静态预分配 `max_seq_len = 32768`，光 KV Cache 需要多少 GB 显存？单张 A100 80GB 装得下吗？如果实际平均长度只有 1024 tokens，显存有效利用率是多少？
2. **为什么 Prefill 阶段应该设置 `last_token_only = true` 再过 `lm_head`？** 假设输入 Prompt 长度为 `2048`，`hidden_size = 4096`，`vocab_size = 151936`，全量过 `lm_head` 相比只取最后 1 个 token 多出了多少 FLOPs 和临时显存？什么场景下反而需要 `last_token_only = false`（提示：想想阶段二的 MTP 投机解码 Verify 步或 PPL 评测）？
3. 观察你在 `forward_naive` 中写的单层 Decode：每过一层一共向 GPU 提交了多少次 Kernel Launch？这为 **Lab 4（算子融合 + CUDA Graph）** 埋下了什么优化空间？
