# Lab 5: 单卡 W8A8 量化子系统（A100 SM80 INT8 Tensor Core）

> **目标**：打造插件化的 `W8A8LinearOp` 量化执行链路，打通 **离线 Per-Channel INT8 权重打包 → 在线 Per-Token 动态 INT8 激活量化 → `cuBLASLt` SM80 原生 INT8 Tensor Core (`CUBLAS_COMPUTE_32I`) → 融合反量化 Epilogue**，将 `Qwen3-8B` 线性层显存压缩 **50%**，并为**阶段二在单张 A100 80GB 上跑通 `Qwen4-35B-A3B`（~36 GB）** 奠定核心基石！

---

## 1. 背景与硬件-软件协同精妙之处

你当前使用的 **NVIDIA A100 80GB（Ampere SM80）** 峰值算力如下：
- **BF16 Tensor Core**：`312 TFLOPS`
- **INT8 Tensor Core (IMMA)**：**`624 TOPS`（翻倍算力 + 减半权重带宽！）**
- （注：SM80 没有 Hopper H100 的原生 FP8 Tensor Core，因此 **W8A8 INT8** 是 A100 上同时加速 Prefill 算力与 Decode 带宽的黄金甜点！）

### 为什么 PyTorch 的 `[N, K]` 权重布局恰好完美契合 SM80 INT8 Tensor Core？
这是一个非常值得细品的底层细节：
- Ampere SM80 的 `cuBLASLt` `CUBLAS_COMPUTE_32I` Tensor Core 硬件指令对输入布局极为挑剔——它原生要求列主序下的 **`"TN"` 布局**（即第一操作数 `OP_T`、第二操作数 `OP_N`），使得两个操作数的**收缩维（Contraction Dimension `K`）在物理内存中都是连续的**（`ld = K`，且 `K % 16 == 0`、地址 16B 对齐，咱们的 `CudaArenaAllocator` 256B 对齐天然满足！）。
- 回顾我们在 Lab 0 推导的行主序转列主序公式：
  - 权重 `qweight` 在 Safetensors 中是行主序 `[N, K]` → 等价于列主序 `[K, N]`（`ld = K`），需要转置 **`CUBLAS_OP_T`**；
  - 激活 `x_int8` 是行主序 `[M, K]` → 等价于列主序 `[K, M]`（`ld = K`），无需转置 **`CUBLAS_OP_N`**！
- **结论**：**零权重重排、零运行时转置**，直接喂给 `cublasLtMatmul` 就能跑满 A100 原生 INT8 Tensor Core！

### W8A8 数据流与插件化无缝集成
```text
x [M, K] (BF16)
  │
  ▼  dynamic_per_token_quant_bf16_to_int8 (Task 5.1)
x_int8 [M, K] (INT8) + act_scale [M] (FP32)      qweight [N, K] (INT8) + weight_scale [N] (FP32)
  │                                                │
  └──────────────────┬─────────────────────────────┘
                     ▼  cublaslt_int8_gemm (CUBLAS_COMPUTE_32I, Task 5.2)
               acc_int32 [M, N] (INT32)
                     │
                     ▼  dequant_int32_to_bf16 (act_scale[m] * weight_scale[n])
                out [M, N] (BF16)
```
得益于我们在 Lab 1 设计的 `LinearOp` 多态接口（[csrc/quant/linear_op.h](../../csrc/quant/linear_op.h)）与 `Qwen3Weights::load_from_archive` 的自动探测，当你完成本 Lab 后，**Lab 1~4 所有的 `Qwen3Model`、`PagedAttention`、`LLMEngine` 乃至 `CudaGraphRunner` 全部自动获得 W8A8 推理能力！**

---

## 2. 实验任务（共 3 个 Task）

### Task 5.1：Per-Token 动态 INT8 激活量化 CUDA Kernel
- **文件**：[csrc/kernels/w8a8_kernels.cu](../../csrc/kernels/w8a8_kernels.cu)
- **需要实现**：`dynamic_per_token_quant_bf16_to_int8`（每行独立归约 `absmax`，写出 `act_scale[m] = max(absmax, 1e-8) / 127.0` 与量化后的 `INT8` 张量）。

### Task 5.2：SM80 `cuBLASLt` INT8 Tensor Core GEMM、反量化与 `W8A8LinearOp`
- **文件**：[csrc/kernels/w8a8_kernels.cu](../../csrc/kernels/w8a8_kernels.cu) 与 [csrc/quant/w8a8_linear.cc](../../csrc/quant/w8a8_linear.cc)
- **需要实现**：
  - `cublaslt_int8_gemm`（`CUBLAS_COMPUTE_32I`, `CUDA_R_32I`, `OP_T` × `OP_N`）
  - `dequant_int32_to_bf16`
  - `W8A8LinearOp::forward`（务必使用 `scratch.mark()` / `scratch.rewind()`，保证确定性地址以兼容 Lab 4 CUDA Graph！）。

### Task 5.3：离线敏感层跳过与 W8A8 Safetensors 导出工具
- **文件**：[python/infersys/quantize_w8a8.py](../../python/infersys/quantize_w8a8.py)
- **需要实现**：`should_quantize_tensor` 与 `quantize_weight_per_channel_int8`。

---

## 3. 编译与验收（Grader）

```bash
bash scripts/build.sh
./build/test_lab5_cpp
PYTHONPATH=python pytest -v -s tests/lab5/test_lab5.py
```

---

## 4. 思考题（阶段一总复盘 & 迈向阶段二 `Qwen4-35B-A3B`）

1. **为什么激活要用 Per-Token 动态量化，而权重用 Per-Channel 静态量化？** 如果反过来：权重用 Per-Tensor 单个 scale，或者激活也用 Per-Channel（跨不同 token 共享每个隐藏维的 scale），在 `C_int32 = A_int8 @ B_int8^T` 矩阵乘法数学上还能不能在 Epilogue 用外积 `act_scale[m] * weight_scale[n]` 还原？当某几个激活通道出现巨大离群值（Outliers，例如绝对值 > 100）时，**SmoothQuant** 是如何利用数学等价变换把量化难度从激活迁移给权重的？
2. **为什么 `lm_head`、归一化层以及阶段二 `Qwen4` 的 MoE `router` 绝对不建议随手量化成 INT8？**
3. **迈向阶段二（Lab 6 ~ Lab 9）**：在阶段二的 `Qwen4-35B-A3B` 中，每层有 **256 个路由专家（Top-8 激活）**。如果在 `batch_size = 1` 时直接对被选中的 8 个专家串行调用 8 次你今天写的 `W8A8LinearOp`，性能瓶颈会出在哪里？这引出了阶段二 **Grouped GEMM / Fused MoE** 的核心设计动机！
