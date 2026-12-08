# InferSys: 从零构建现代 LLM 推理框架（完整 10-Lab 实践版）

一个以 **系统与架构** 为核心、采用 **C++20 / CUDA 核心 + Python (`nanobind`) 封装**、面向 **单卡 A100 80GB + W8A8 量化** 的两阶段 LLM 推理框架实验项目。

- **阶段一（Lab 0 ~ Lab 5，已就绪）**：`Qwen3-8B`（Dense Transformer，36 层，GQA 32/8，QK-Norm，SwiGLU）
  - 打通现代 LLM 推理引擎完整主链路：显存池与 Safetensors 零拷贝加载、单请求逐层数值对齐、PagedAttention、Continuous Batching + Chunked Prefill、Radix Tree Prefix Cache、分桶 CUDA Graph 与融合算子、A100 SM80 原生 INT8 Tensor Core W8A8 量化。
- **阶段二（Lab 6 ~ Lab 9，已就绪）**：`Qwen4-35B-A3B` 纯文本主干（真实权重位于 `weights/Qwen4-35B-A3B/`，40 层 `3×Gated DeltaNet + 1×QSA` 混合注意力、4 流 Hyper-Connections、256 选 8 细粒度 MoE + Gated Shared Expert、~41 GiB PLE/Engram 查表、原生 MTP 投机解码）
  - 攻克 2026 前沿混合架构单卡异构推理系统：O(1) 恒定显存循环状态池、线性注意力递推与回滚、QSA 4-token 压缩块稀疏检索、3D 专家 W8A8 Grouped MoE、2TB Host RAM `mmap` 双 CUDA Stream 异步预取、MTP 投机解码与混合循环态回滚。

详细架构设计见 [docs/architecture.md](docs/architecture.md)。

---

## 实验路线图（全 10 个 Lab）

### 阶段一：`Qwen3-8B`（Dense 推理引擎基石）

- [ ] **[Lab 0: 运行时底座与零拷贝权重加载](labs/lab0/README.md)** — `Tensor` 零拷贝视图、`CudaArenaAllocator`、`PinnedHostAllocator`、`Safetensors mmap` 加载、`cuBLASLt` BF16 GEMM、`nanobind` 桥接
- [ ] **[Lab 1: Qwen3-8B 单请求前向与数值对齐](labs/lab1/README.md)** — Embedding / RMSNorm / QK-Norm / Split-Half RoPE / GQA / SwiGLU / Naive KV Cache / Argmax，对齐 HuggingFace `Qwen3ForCausalLM`
- [ ] **[Lab 2: PagedAttention 与多态混合状态池](labs/lab2/README.md)** — `HybridStateManager`、`PagedKVPool`、`ForwardBatch` 协议、Warp 级 Online Softmax Paged Attention
- [ ] **[Lab 3: 迭代级调度器、Chunked Prefill 与前缀缓存](labs/lab3/README.md)** — `RadixPrefixCache`、Token Budget 驱动的 Continuous Batching + Chunked Prefill、脱离 GIL 的 C++ 后台 `LLMEngine`
- [ ] **[Lab 4: 极致延迟优化 — 算子融合与分桶 CUDA Graph](labs/lab4/README.md)** — `Fused Add+RMSNorm`、`5-in-1 Fused QKNorm+RoPE+KVScatter`、静态地址分桶 `CudaGraphRunner` 与 Dummy Padding 保护
- [ ] **[Lab 5: 单卡 W8A8 量化子系统（SM80 INT8 Tensor Core）](labs/lab5/README.md)** — `LinearOp` 插件架构、Per-Token 动态 INT8 激活量化、`cuBLASLt` `CUBLAS_COMPUTE_32I` INT8 GEMM、离线敏感层跳过与打包导出

### 阶段二：`Qwen4-35B-A3B` 纯文本主干（前沿混合异构推理）

- [ ] **[Lab 6: 混合注意力引擎（Gated DeltaNet + QSA）](labs/lab6/README.md)** — `RecurrentStatePool`（O(1) 恒定显存 + Snapshot/Rollback）与 `QSAIndexerPool`、`(1+w)` 分组 RMSNorm、Partial RoPE、GDN Delta Rule 与 QSA Top-K 块检索
- [ ] **[Lab 7: 细粒度 W8A8 MoE、4 流超连接与单卡 35B 推理](labs/lab7/README.md)** — 256 选 8 Top-K Router、Token 分桶重排、3D 专家 W8A8 Grouped GEMM、4 流 Hyper-Connections 与 `Qwen4TextModel`
- [ ] **[Lab 8: Engram / PLE 20.5B 大表异构异步预取流水线](labs/lab8/README.md)** — ~41 GiB N-gram 表常驻 2TB Host RAM `mmap`（0 GPU 显存）、XOR-Prime 素数哈希 + Pinned Memory + 双 CUDA Stream 与 Layer 0 计算重叠
- [ ] **[Lab 9: MTP 原生投机解码与混合循环态回滚](labs/lab9/README.md)** — 原生 `mtp.*` 候选词起草、主模型单次并行验证、四路异构状态（Paged KV + QSA Indexer + Gated DeltaNet 循环态 + PLE 历史）无损协同回滚

---

## 快速开始与验收命令

```bash
# 1. 激活专属 Conda 环境并编译全套 10 个 Lab
conda activate infersys
bash scripts/build.sh

# 2. 运行任意 Lab (0..9) 的 C++ 单测与 Python Grader
for i in 0 1 2 3 4 5 6 7 8 9; do
  ./build/test_lab${i}_cpp
  PYTHONPATH=python pytest -v tests/lab${i}/test_lab${i}.py
done

# 3. 检查/断点续传 Qwen/Qwen4-35B-A3B 权重 (存放于 weights/Qwen4-35B-A3B)
python scripts/download_qwen4.py
```
