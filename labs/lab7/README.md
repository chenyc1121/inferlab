# Lab 7: 细粒度 W8A8 MoE、4 流超连接与单卡跑通 Qwen4-35B-A3B

> **目标**：攻克 `Qwen4-35B-A3B` 的 **256 选 8 细粒度 MoE + Gated Shared Expert** 与 **4 流 Hyper-Connections (`Qwen4MoeTextGatedResidual`)**，把 Lab 5 的 **SM80 W8A8 INT8 Tensor Core** 扩展到 3D 专家张量 Grouped GEMM，在**单张 A100 80GB** 上以 ~36 GB 显存完整点亮 `Qwen4TextModel`！

---

## 1. 背景与单卡 35B MoE 系统设计

### 1.1 为什么 256 专家绝对不能写成 `for e in 0..255` 无脑启动？
`Qwen4-35B-A3B` 每层拥有 **256 个路由专家**（`moe_intermediate_size = 512`），每个 token 激活 **Top-8 专家 + 1 个 Sigmoid 门控共享专家**（激活参数仅 ~3B）：
- 如果不过滤与重排（Token Permutation），每层直接发起 256 次矩阵乘，40 层就是 **10,240 次 Kernel Launch**，其中绝大多数专家在单步只有 0 或 1 个 token，GPU 完全瘫痪在 Launch Overhead 里！
- **标准 Grouped MoE 流水线**：
  1. **Router**（始终保持 BF16/FP32 精度！）：计算 `[T, 256]` Softmax，选出 Top-8 并归一化权重；
  2. **Token Permutation（按专家分桶重排）**：统计每个专家命中的 token 数，算出前缀和 `expert_offsets [257]`，把命中同一专家的 token 聚拢成连续行；
  3. **Active-Only Grouped W8A8 GEMM**：只对 `count > 0` 的活跃专家切片 3D 权重 `[E, 2*512, 2048]` 调用 `cuBLASLt` INT8 Tensor Core，随后按权重加权散列归约回 `[T, 2048]`，并与 `sigmoid(shared_expert_gate(x)) * shared_expert(x)` 相加。

### 1.2 4 流超连接（Hyper-Connections，`hc_count = 4, hc_lowrank = 256`）
真实 `Qwen4-35B-A3B` 并没有使用传统的单路 `x = x + sublayer(norm(x))` 残差，而是维护了 **4 条并行的残差流 `[T, 4 × 2048]`**：
- 每个子层（Attention 或 MoE）前，先经过低秩瓶颈门控混合器（`hc_norm` → `down(8192→256)` → `SiLU(/4)` → `up(256→8192)` → `Sigmoid`）将 4 条流动态加权浓缩成单流 `[T, 2048]` 送入子层；
- 子层算完输出 `[T, 2048]` 后，再乘以动态注入门控 `2 * sigmoid(block_inject(normed) / 4)` 广播回写到 4 条并行残差流中；直到第 40 层结束后由 `hyper_connection_mixer` 合并回 `[T, 2048]` 送给 `lm_head`。

### 1.3 单卡 A100 80GB 显存账本（`Qwen/Qwen4-35B-A3B` 真权重）
- 原始磁盘总大小：**105.9 GiB**（含 ~41 GiB 的 128 分片 PLE N-gram 表 + ~2 GiB Vision Tower + ~3 GiB MTP 头 + ~60 GiB 文本主干）；
- 经本 Lab 的 [quantize_qwen4_w8a8.py](../../python/infersys/quantize_qwen4_w8a8.py) 流式转换（自动软链复用 41 GiB PLE 分片，不额外占磁盘！）：
  - **GPU 常驻主干权重**：从 ~60+ GiB 降至 **~32–35 GiB**；
  - **41 GiB PLE 大表**：**0 GiB GPU 显存**（留在 2TB 主机内存 `mmap`，Lab 8 异步预取）；
  - **单张 A100 80GB 剩余显存**：**> 44 GiB**，足够容纳长上下文 QSA KV Cache + 30 层恒定 60 MiB 的 Gated DeltaNet 状态！

---

## 2. 实验任务（共 3 个 Task）

### Task 7.1：MoE Top-K Softmax Router 与 Token 分桶重排
- **文件**：[csrc/kernels/moe_kernels.cu](../../csrc/kernels/moe_kernels.cu)
- **需要实现**：`moe_topk_softmax_router_bf16`、`moe_build_expert_dispatch`。

### Task 7.2：Grouped MoE（BF16 & W8A8 INT8）与 4 流超连接算子
- **文件**：[csrc/kernels/moe_kernels.cu](../../csrc/kernels/moe_kernels.cu)
- **需要实现**：`moe_grouped_experts_bf16`、`moe_grouped_experts_w8a8`、`qwen4_hyper_mix_streams_bf16`、`qwen4_hyper_inject_inplace_bf16`。

### Task 7.3：`Qwen4TextModel::forward_batch` 与 3D 专家 W8A8 流式打包
- **文件**：[csrc/models/qwen4.cc](../../csrc/models/qwen4.cc) 与 [python/infersys/quantize_qwen4_w8a8.py](../../python/infersys/quantize_qwen4_w8a8.py)
- **需要实现**：`Qwen4TextModel::forward_batch`、`should_quantize_qwen4_tensor`、`quantize_3d_experts_per_channel_int8`。

---

## 3. 编译与验收（Grader）

```bash
bash scripts/build.sh
./build/test_lab7_cpp
PYTHONPATH=python pytest -v -s tests/lab7/test_lab7.py
```

---

## 4. 思考题

1. 在 `Qwen4-35B-A3B` 中，`batch_size = 1` Decode 单步只有 1 个 token，激活 8 个专家（总激活参数 ~3B）；而当 `batch_size = 64` 时，64 个 token 几乎会把全部 256 个专家都摸一遍（总读取权重飙升到 ~35B！）。**画出 MoE 模型从 `bs = 1` 到 `bs = 128` 的算术强度（Arithmetic Intensity）与延迟变化曲线，它和阶段一 Dense `Qwen3-8B` 有什么本质不同？**
2. 为什么 MoE 的 `mlp.gate.weight`（Router）和 `block_inject_weight` 必须排除在 INT8 量化之外？如果 Router logits 产生微小量化扰动导致第 8 名与第 9 名专家翻转，输出会发生什么？
