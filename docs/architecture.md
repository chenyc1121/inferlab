# InferSys 架构设计文档

本文档定义 InferSys 从 **阶段一（Qwen3-8B）** 到 **阶段二（Qwen4-35B-A3B 纯文本主干）** 的统一架构设计原则，核心目标是：**阶段一写下的每一层抽象，在阶段二都能直接扩展而无需推倒重写。**

---

## 1. 总体分层架构

```text
+-----------------------------------------------------------------------+
|  Python 层 (python/infersys)                                          |
|  - Tokenizer / Chat Template (HF tokenizers)                          |
|  - Engine 异步流式 API / OpenAI Server                                 |
|  - 离线 W8A8 校准导出 / HF transformers 数值对齐 / Benchmark          |
+----------------------------------^------------------------------------+
                                   | nanobind (零 libtorch 依赖)
+----------------------------------v------------------------------------+
|  C++20 Serving & 控制面 (csrc/engine, csrc/scheduler, csrc/state)     |
|  - EngineLoop (独立后台线程, 完全绕开 Python GIL)                     |
|  - Scheduler (Continuous Batching + Chunked Prefill + MTP Draft/Ver)  |
|  - HybridStateManager (PagedKV + RecurrentState + SparseIndexer)      |
+----------------------------------^------------------------------------+
                                   | ForwardBatch (不可变执行描述)
+----------------------------------v------------------------------------+
|  C++/CUDA 执行与算子层 (csrc/models, csrc/quant, csrc/kernels)        |
|  - Qwen3Model (36L Dense) / Qwen4TextModel (40L Hybrid + MoE + MTP)   |
|  - LinearOp / MoEOp (BF16 cuBLASLt <-> W8A8 INT8 Tensor Core 插件)    |
|  - Multi-Stream (Compute Stream + H2D Prefetch Stream) + CUDA Graph   |
+----------------------------------^------------------------------------+
                                   |
+----------------------------------v------------------------------------+
|  运行时基础层 (csrc/core)                                              |
|  - Tensor (轻量视图, shared_ptr + byte_offset)                        |
|  - CudaArenaAllocator (256B 对齐预分配池 + mark/rewind)               |
|  - PinnedHostAllocator (锁页内存, 供异步 DMA / Engram 预取)            |
|  - SafetensorsArchive (POSIX mmap 零拷贝权重加载)                      |
+-----------------------------------------------------------------------+
```

---

## 2. 四大前瞻性核心抽象

### 2.1 `HybridStateManager`（多态混合状态池）

- **问题**：Qwen3-8B 全部 36 层都是标准 KV Cache；但 Qwen4-35B-A3B 有 30 层是 Gated DeltaNet（固定大小循环状态）+ 10 层是 QSA（带 4-token 索引器的稀疏 KV Cache）。
- **设计**：
  - 状态按层类型注册到不同 Pool：
    - `PagedKVPool`：以 16-token Block 为单位管理物理显存，配套 Radix Tree 做前缀复用。
    - `RecurrentStatePool`（Lab 6）：按请求槽位 `slot_id` 分配固定大小的 Conv State 与 Recurrent Hidden State，并暴露 `snapshot()` / `rollback()` 接口，供 **Hybrid Prefix Cache Checkpoint** 与 **MTP Reject 回滚** 共用。
    - `SparseKVIndexerPool`（Lab 6）：在 `PagedKVPool` 上挂接 4-token Block 级平均 Key 缓冲，用于 QSA Top-512 动态块筛选。

### 2.2 `ForwardBatch`（统一前向批处理协议）

- 调度器每一步都产出统一的 `ForwardBatch`，将 **Prefill Chunk** 与 **Decode Token** 打包进同一次前向调用（消除割裂的 `prefill()` / `decode()` 路径）。
- 配套固定地址的 **Device-side Metadata Buffer**，确保纯 Decode 步可直接命中按 Batch Size 分桶的 `cudaGraphExec_t`，无需重新录制。

### 2.3 `QuantMethod` / `LinearOp`（面向 A100 SM80 的 W8A8 插件化设计）

- **硬件约束**：单张 NVIDIA A100 80GB（SM80）具备原生 BF16 与 **INT8 Tensor Core**（无原生 FP8 Tensor Core）。
- **显存账本**：
  - `Qwen3-8B`：BF16 ~16.4 GB → W8A8 ~8.5 GB
  - `Qwen4-35B-A3B` 纯文本主干：BF16 ~70 GB（单卡过紧）→ **W8A8 ~36 GB**（单卡剩余 ~44 GB 显存，非常充裕）
  - `Qwen4` Engram（~20B）：BF16 ~40 GB / INT8 ~20 GB → **常驻 2TB Host RAM**，几乎不占 GPU 显存
- **W8A8 执行流水线（Lab 5 & Lab 7）**：
  1. 权重离线 per-channel（可选 SmoothQuant 迁移）量化为 `INT8` + `FP32/BF16` channel scale；
  2. 在线激活做 **Dynamic Per-Token INT8 量化**（单次轻量 CUDA kernel 算每 token `absmax` 并量化）；
  3. 调用 `cublasLtMatmul` 原生 **SM80 INT8 Tensor Core (`CUBLAS_COMPUTE_32I`)** 得到 `INT32` 累加结果；
  4. Fused Epilogue 反量化回 `BF16`（乘以 `act_scale[m] * weight_scale[n]`）；
  5. 敏感层（`embed_tokens`、`lm_head`、Norm、MoE Router）保持 BF16。

### 2.4 双 CUDA Stream 异构流水线（Lab 8）

- **Stream 0 (`compute_stream`)**：主干网络算子执行与 CUDA Graph 回放。
- **Stream 1 (`transfer_stream`)**：异步 H2D / D2H 数据搬运。
  - 在 Qwen4 中，20B Engram 表通过 `mmap` 常驻 Host RAM，每步由 CPU 线程池根据 token N-gram 索引 gather 到 `PinnedHostAllocator` 缓冲区，经 `transfer_stream` 异步 `cudaMemcpyAsync` 到 GPU，与 Layer 0~1 的 GPU 计算并行，在 Layer 2 前用 `cudaEvent` 同步，隐藏 PCIe 传输开销。

---

## 3. C++ 核心与第三方库的职责分工

为了把精力聚焦在**系统与架构**上，同时保持 C++ 核心纯净无 `libtorch` 依赖：

| 模块 | 策略 | 说明 |
| :--- | :--- | :--- |
| Dense BF16 / W8A8 INT8 GEMM | 复用 `cuBLASLt` | CUDA Toolkit 自带，直接压榨 SM80 Tensor Core |
| Prefill Attention | 复用 FlashInfer (C++ header-only) | 避免重复造 FlashAttention 底层微内核 |
| Paged Decode Attention | 自写轻量 CUDA Kernel (~150 行) | 亲手吃透 Block Table 寻址与 Online Softmax |
| Norm / RoPE / SwiGLU / Sampling / Quant / Router / GDN Decode | 自写轻量 CUDA Kernel | 每个算子逻辑清晰、便于做算子融合与性能剖析 |
| Tensor / Memory Pool / Safetensors / Scheduler / State / Engine | 全部亲手用 C++20 实现 | 本项目最核心的系统架构学习价值所在 |
