# Lab 4: 极致延迟优化 — 算子融合与分桶 CUDA Graph

> **目标**：剖析小 Batch Decode 阶段的 **CPU Kernel Launch Overhead** 与 **HBM 访存带宽瓶颈**，实现两个核心融合算子（`Fused Add+RMSNorm` 与 `5-in-1 Fused QKNorm+RoPE+KVScatter`），并构建工业界标准的**静态地址分桶 `CudaGraphRunner`**。

---

## 1. 背景：为什么小 Batch Decode 经常“GPU 没吃饱，CPU 先累死”？

在单张 A100 80GB（显存带宽 ~2039 GB/s）上跑 `Qwen3-8B`（16.4 GB BF16 权重），当 `batch_size = 1` 时：
- 读取一遍全部权重的**硬件理论物理极限时间**只有 $16.4\text{ GB} / 2039\text{ GB/s} \approx \mathbf{8.0\text{ ms}}$！
- 如果像 Lab 1/2 那样未做算子融合，36 层每步需要发射 **~400+ 个细碎 CUDA Kernels**。每次 `cudaLaunchKernel` + `cuBLASLt` 描述符创建在 CPU 侧耗时约 `5 ~ 15 μs`，仅 CPU 发射延迟就高达 **`3 ~ 6 ms`**，GPU 时间线上到处都是气泡（Bubbles）！

### 1.1 两大高收益算子融合
1. **`fused_add_rmsnorm_bf16`**：把每层两次 `Residual Add` 与紧随其后的 `RMSNorm` 合并为单次全局显存读写（全模型 71 处边界，省掉一半带宽往返）。
2. **`fused_qknorm_rope_cache_bf16`（五合一）**：把 `Q-Norm` + `K-Norm` + `Q-RoPE` + `K-RoPE` + `Paged KV Scatter` 融合成**每层 1 次 Kernel Launch**，中间态全部留在寄存器/Shared Memory 中，不落 HBM！

### 1.2 分桶 CUDA Graph 与 Dummy Padding 安全性
CUDA Graph 把整整 36 层的上百次 Kernel Launch 录制成一张静态图，`cudaGraphLaunch` 只需 **1 次驱动调用（< 15 μs）**！但实现它必须跨越三个真实工程大坑：
1. **所有张量地址必须静态固定**：录制时所有指针地址都被写死在图节点里，因此必须预分配 `static_*` 元数据缓冲，并在 `graph_scratch_arena_` 上满足 `mark()/rewind()` 确定性偏移！
2. **禁止在默认 NULL Stream 上录制**：必须使用独立的 `cudaStreamNonBlocking` 流，且录制前先跑 1 次 Warmup 让 `cuBLASLt` 完成懒初始化。
3. **非对齐 Batch 的 Dummy Padding 防污染**：按 `{1, 2, 4, 8, 16, 32}` 分桶录制后，当实际活跃请求数 `num_seqs = 3` 时，会命中 `bucket = 4` 的图。第 4 行（下标 3）是凑数用的 Dummy Token——**必须将其 `slot_mapping` 设为 `-1`、`seq_lens` 设为 `0`**，配合你在 Lab 2/4 Kernel 中写的 `if (slot < 0) return;` 保护，才能确保 Dummy 线程绝不踩坏真实的物理 KV 块！

---

## 2. 实验任务（共 2 个 Task）

### Task 4.1：融合算子实现与 `Qwen3Model` 接入
- **文件**：[csrc/kernels/fused_ops.cu](../../csrc/kernels/fused_ops.cu) 与 [csrc/models/qwen3.cc](../../csrc/models/qwen3.cc)
- **需要实现**：
  - `fused_add_rmsnorm_bf16`
  - `fused_qknorm_rope_cache_bf16`
  - 在 `Qwen3Model::forward_batch` 中当 `use_fused_kernels_ == true` 时切换到融合路径。

### Task 4.2：分桶 `CudaGraphRunner` 录制与安全 Padding 回放
- **文件**：[csrc/engine/cuda_graph_runner.cc](../../csrc/engine/cuda_graph_runner.cc)（头文件见 [cuda_graph_runner.h](../../csrc/engine/cuda_graph_runner.h)）
- **需要实现**：`select_bucket`、`capture`、`replay`。

---

## 3. 编译与验收（Grader）

```bash
bash scripts/build.sh
./build/test_lab4_cpp
PYTHONPATH=python pytest -v -s tests/lab4/test_lab4.py
```

---

## 4. 思考题

1. **为什么业界推理引擎通常只对 Decode 步开启 CUDA Graph，而对 Prefill / Chunked Prefill 保持 Eager 执行？** 如果强行对混合 Chunked Prefill 录制 CUDA Graph 会遇到什么组合爆炸问题？
2. 在 `fused_add_rmsnorm_bf16` 中，把 `r + h` 写回 `residual` 时，为什么应该**先转成 BF16 再参与平方和归约**，而不是直接拿未截断的 FP32 `r + h` 去做 RMSNorm？
