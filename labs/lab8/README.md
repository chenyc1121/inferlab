# Lab 8: Engram / PLE 20.5B 大表异构异步预取流水线

> **目标**：利用你机器的 **2TB 主机内存 + Lab 0 的 POSIX `mmap` & `PinnedHostAllocator` + 双 CUDA Stream**，实现 `Qwen4-35B-A3B` 第 2 层（`layers.1.ple`）**~20.5B（~41 GiB BF16）N-gram 大表的 GPU 零显存驻留**，并将 PCIe H2D 传输延迟完全隐藏在 Layer 0 的 GPU 计算背后！

---

## 1. 背景：真实 `Qwen4-35B-A3B` 的 41 GiB PLE 大表长什么样？

打开我们刚下载的 [model.safetensors.index.json](../../weights/Qwen4-35B-A3B/model.safetensors.index.json) 可以看到一个惊人的事实：
- 整个模型 33 个分片文件（105.9 GiB）中，**前 11 个分片（`model-00001` ~ `model-00011`，整整 ~41 GiB）几乎全部是 `layers.1.ple.ple_embedding.ngram_embedding.shard_0..127.weight`**！
- 它包含 `16` 个素数大小的哈希子表（8 个 Bigram 头 + 8 个 Trigram 头，每头维度 `128`，总计约 **1.6 亿行 × 128 BF16 ≈ 20.48B 参数**）。
- **如果傻傻把它加载进 GPU**：单这一张静态查表就要吃掉 **41 GiB 显存**，单张 A100 80GB 当场爆显存！
- **但每个 token 实际读多少数据？**
  仅仅根据最近 3 个 `input_ids` 算出 16 个哈希行号，读取 **`16 × 128 × 2B = 4 KiB` / token**！哪怕 `batch_size = 128`，一步总共也只需要传 **512 KiB**（走 PCIe Gen4 耗时 **< 0.05 ms**）！

### 异构双流重叠流水线（Dual-Stream Overlap）
更绝的是：**PLE 的查表索引只依赖输入的 `token_ids`，完全不依赖 Layer 0 的隐藏态输出！**
```text
CPU 线程      : [1. N-gram XOR-Prime 哈希 + mmap 零拷贝 Gather 到 Pinned Buffer]
TransferStream:                                                                 [2. cudaMemcpyAsync H2D]──(Event)
ComputeStream : [embed_tokens] ──► [Layer 0: Gated DeltaNet + 256-Expert MoE (~0.4ms)] ──► (WaitEvent) ──► [Layer 1 PLE + Attn + MoE]
```
如上图所示，当 GPU 正在忙着算 `embed_tokens` 和第 0 层（`layers.0`）的矩阵乘时，CPU 早已从 2TB 内存的 `mmap` Page Cache 里抓出这 4 KiB 塞进锁页内存并通过 `transfer_stream_` 传完上卡。等到第 1 层（`layers.1.ple`）执行 `cudaStreamWaitEvent` 时，数据已经在 GPU 缓冲区里静候多时——**41 GiB 显存省下了，延迟几乎是 0！**

---

## 2. 实验任务（共 2 个 Task）

### Task 8.1：精确 N-gram 素数哈希（含 EOS 边界重置）与 `mmap` 跨分片 Gather
- **文件**：[csrc/engine/engram_prefetcher.cc](../../csrc/engine/engram_prefetcher.cc)（头文件见 [engram_prefetcher.h](../../csrc/engine/engram_prefetcher.h)）
- **需要实现**：
  - `compute_ngram_ids_and_advance`：严格对齐 `Qwen4MoeTextNGramEmbedding` 的 XOR-Multiply + 素数取模哈希（注意 C++ 负数取模与 Python `torch.remainder` 的符号差异，以及遇到 `eos_token_id` 时的片段起点重置！）。
  - `gather_mmap_rows_to_pinned`：通过已提供的二分查找 `lookup_row_ptr(global_row)` 在 128 个 `mmap` 分片间定位物理行，拷入 `pinned_staging_`。

### Task 8.2：双 CUDA Stream 异步预取、`cudaEvent` 同步与 PLE 门控注入 Kernel
- **文件**：[csrc/engine/engram_prefetcher.cc](../../csrc/engine/engram_prefetcher.cc) 与 [csrc/kernels/ple_kernels.cu](../../csrc/kernels/ple_kernels.cu)
- **需要实现**：
  - `enqueue_async_prefetch` 与 `wait_on_compute_stream`（使用 `cudaEventRecord` + `cudaStreamWaitEvent`，严禁在主路径调 `cudaDeviceSynchronize` 阻塞 CPU！）。
  - `qwen4_ple_gate_values_bf16`：实现 PLE 特有的带符号开方门控 `sigmoid(sqrt(max(|dot|, 1e-6)) * sign(dot)) * value`。

---

## 3. 编译与验收（Grader）

```bash
bash scripts/build.sh
./build/test_lab8_cpp
PYTHONPATH=python pytest -v -s tests/lab8/test_lab8.py

# 可选进阶：用 Nsight Systems 抓取时间线，亲眼观察 H2D 与 Compute Stream 重叠！
nsys profile -o lab8_overlap PYTHONPATH=python pytest tests/lab8/test_lab8.py
```

---

## 4. 思考题

1. 为什么 `wait_on_compute_stream` 里使用的是 **`cudaStreamWaitEvent(compute_stream, h2d_done_event_, 0)`** 而不是 **`cudaEventSynchronize(h2d_done_event_)`**？这两者在 CPU 线程发射 Layer 1~39 后续算子时的行为有什么天壤之别？
2. 如果你的机器没有 2TB 内存（比如只有 32GB 内存，连 41 GiB 的 OS Page Cache 都装不下，只能走 NVMe SSD 缺页中断读盘），每个 token 随机读 16 个 4KB SSD 页大约需要多少微秒？此时该如何优化存储布局或量化格式？
