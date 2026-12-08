# Lab 0: 推理引擎底座与零拷贝权重加载

> **目标**：在不依赖 `libtorch` 的前提下，搭建 InferSys 的 C++20/CUDA 核心底座，打通 **Tensor 视图 → 显存池与锁页内存 → Safetensors 零拷贝 mmap 加载 → cuBLASLt BF16 矩阵乘 → Python 绑定** 的完整数据通路。

---

## 1. 背景与系统直觉

在真正写 Transformer 前向传播之前，生产级推理框架（`vLLM` / `TensorRT-LLM` / `SGLang`）必须先解决四个底层系统问题：

1. **轻量无求导 `Tensor`**：推理不需要 Autograd 计算图，但频繁需要零拷贝 `view()`（如将 `[B, S, 4096]` 切分成多头 `[B, S, 32, 128]`）和 `slice()`（从 KV 显存池或连续批处理缓冲切出一片）。用 `shared_ptr<void> + byte_offset` 既零拷贝又防内存泄漏。
2. **预分配显存池（Arena）与锁页内存（Pinned Host）**：
   - 运行时反复调用 `cudaMalloc`/`cudaFree` 会触发隐式 GPU 同步与显存碎片化，直接毁掉 Decode 延迟；
   - 通过 `CudaArenaAllocator` 启动时一次申请大块显存，按 **256 字节对齐** 分配（契合 GPU Cacheline 与向量化访存），并用 `mark()/rewind()` 零开销回收每步的临时激活缓冲；
   - `PinnedHostAllocator`（`cudaHostAlloc`）为后续异步 DMA 传输以及**阶段二 Qwen4 的 20B Engram 大表异构预取**打好地基。
3. **Safetensors 零拷贝 `mmap` 加载**：
   - `Qwen3-8B` 权重约 16.4 GB，`Qwen4-35B-A3B` 权重 + Engram 表超过 100 GB。如果先 `fread` 到 CPU `std::vector` 再拷到 GPU，会造成主机内存双倍峰值与多余拷贝；
   - 用 POSIX `mmap(..., PROT_READ, MAP_PRIVATE, ...)` 直接将权重文件映射进进程虚拟地址空间，按需由 OS Page Cache 直供 `cudaMemcpyAsync`。
4. **Row-Major 与 Column-Major 的 `cuBLASLt` 约定**：
   - C++ / PyTorch 都是 **Row-Major（行主序）**，而 `cuBLASLt` 默认 **Column-Major（列主序）**。理解 $C^T = B^T A^T$ 转置恒等式后，今天写完 BF16 Linear，到 **Lab 5 的 W8A8 INT8 Tensor Core GEMM** 可以直接举一反三！

---

## 2. 实验任务（共 4 个 Task）

所有外围基础设施（`CMakeLists.txt`、`mini_json`、`SafetensorsArchive` 多分片索引、`CublasLtHandle`、`nanobind` 绑定与测试脚本）均已为你搭好。你需要依次完成下面 4 处标有 `TODO(Lab0.X)` 的核心实现：

### Task 0.1：`Tensor` 零拷贝视图与切片
- **文件**：[csrc/core/tensor.cc](../../csrc/core/tensor.cc)（头文件见 [tensor.h](../../csrc/core/tensor.h)）
- **需要实现**：
  - `Tensor::numel()`（注意 0-D 标量 `{}` 返回 `1`，含 `0` 维度返回 `0`）
  - `Tensor::nbytes()`
  - `Tensor::is_contiguous()`（注意：大小为 `1` 的维度步长可以是任意值，不破坏连续性）
  - `Tensor::view(new_shape)`（校验连续性，支持至多一个 `-1` 自动推导，校验元素总数一致）
  - `Tensor::slice(start, end)`（沿第 0 维零拷贝切片，累加 `byte_offset_`）

### Task 0.2：`CudaArenaAllocator` 与 `PinnedHostAllocator`
- **文件**：[csrc/core/allocator.cc](../../csrc/core/allocator.cc)（头文件见 [allocator.h](../../csrc/core/allocator.h)）
- **需要实现**：
  - `CudaArenaAllocator::allocate(nbytes, alignment)`（按 `align_up` 256B 对齐、防整数溢出 OOM 校验、更新 `offset_` 与 `peak_used_`）
  - `CudaArenaAllocator::mark()` / `rewind(saved_offset)` / `reset()`（`reset` 不清零 `peak_used_`）
  - `CudaArenaAllocator::allocate_tensor(shape, dtype, alignment)`
  - `PinnedHostAllocator::allocate_tensor(shape, dtype)`（`cudaHostAlloc` + 自定义 `shared_ptr` deleter 自动调用 `cudaFreeHost` 并扣减 `active_bytes_`）

### Task 0.3：`SafetensorsFile` 零拷贝 `mmap` 解析与显存加载
- **文件**：[csrc/core/safetensors.cc](../../csrc/core/safetensors.cc)（头文件见 [safetensors.h](../../csrc/core/safetensors.h)）
- **Safetensors 二进制布局**：
  ```text
  | 8 bytes (uint64 LE) | header_len bytes (UTF-8 JSON) | raw tensor bytes ... |
  |     header_len      |  {"w": {"dtype":..,"shape":..,"data_offsets":[a,b]}} |
  ```
- **需要实现**：
  - `SafetensorsFile::SafetensorsFile(path)`：`open` → `fstat` → `mmap` → 读 8 字节 `header_len` → 调用已提供的 `parse_safetensors_header_json()` → 校验每个张量偏移不越界且字节数与 `shape * dtype_size` 一致。**注意异常安全**：构造函数内抛异常不会自动调用析构函数，记得清理已打开的 `fd_` / `mapped_ptr_`！
  - `SafetensorsFile::tensor_host_ptr(name)`：返回指向 `mmap` 区域的零拷贝只读指针。
  - `SafetensorsFile::load_tensor_to_cuda(name, arena, stream)`：从 `arena` 分配显存并 `cudaMemcpyAsync` H2D。

### Task 0.4：`cuBLASLt` Row-Major BF16 GEMM
- **文件**：[csrc/kernels/gemm.cu](../../csrc/kernels/gemm.cu)（头文件见 [gemm.h](../../csrc/kernels/gemm.h)）
- **需要实现**：
  - `cublaslt_bf16_gemm(handle, A, B, C, trans_b, stream)`：
    - `trans_b == false`：计算 $C_{[M,N]} = A_{[M,K]} \cdot B_{[K,N]}$
    - `trans_b == true`：计算 $C_{[M,N]} = A_{[M,K]} \cdot B_{[N,K]}^T$（PyTorch/LLM Linear 层标准权重布局！）
  - **关键推导**：行主序矩阵 $X_{[R,C]}$ 在内存上等价于列主序矩阵 $X^T_{[C,R]}$（`ld = C`）。因此用列主序算 $C^T_{[N,M]} = \text{op}(B)^T \cdot A^T_{[K,M]}$ 时，把 `B` 放在 `cublasLtMatmul` 第一操作数、`A` 放在第二操作数即可零转置完成！使用 `CUBLAS_COMPUTE_32F` 累加，避免 BF16 累加溢出。

---

## 3. 编译与验收（Grader）

```bash
conda activate infersys

# 1. 编译 C++/CUDA 核心、nanobind 扩展与 C++ 单测
bash scripts/build.sh

# 2. 运行 C++ 单测（可按 Task 过滤，例如只跑 Task01）
./build/test_lab0_cpp Task01
./build/test_lab0_cpp

# 3. 运行 Python 端到端 Grader（合成多分片 + cuBLASLt vs PyTorch）
PYTHONPATH=python pytest -v tests/lab0/test_lab0.py

# 4. (可选) 若已下载 Qwen3-8B 本地权重，实测整模型 ~16.4 GB 加载带宽与 bit-exact 对齐：
QWEN3_8B_PATH=/path/to/Qwen3-8B PYTHONPATH=python pytest -v -s tests/lab0/test_lab0.py -k real_qwen3
```

---

## 4. 思考题（完成后一起复盘）

1. **为什么 `CudaArenaAllocator` 默认采用 256 字节对齐，而不是 4 字节或 16 字节？** 如果一个 BF16 权重矩阵地址没有对齐到 16/256 字节，对 `cuBLASLt` Tensor Core 访存会发生什么？
2. **`SafetensorsFile` 使用 `mmap` + `cudaMemcpyAsync` 时，Linux 内核与 CUDA 驱动在后台 actually 做了几次数据拷贝？** 它与“先读进 `PinnedHostAllocator` 再 `cudaMemcpyAsync`”在首次冷加载 vs 热加载（Page Cache 命中）时各有什么优劣？这对阶段二 `Qwen4` 20B Engram 表的常驻策略有什么启发？
3. 在 `cublaslt_bf16_gemm` 中，每次调用都创建/销毁 `cublasLtMatmulDesc` 并调用 `cublasLtMatmulAlgoGetHeuristic` 会有不小的 CPU 开销——**到了 Lab 1/Lab 4（Decode 阶段单步只要几毫秒）你会怎么优化这部分开销？**
