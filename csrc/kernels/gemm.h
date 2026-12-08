#pragma once

#include <cublasLt.h>
#include <cuda_runtime.h>

#include <cstddef>

#include "core/tensor.h"

namespace infersys {

// RAII wrapper around cublasLtHandle_t + reusable GPU workspace for heuristic search.
// Shared across Lab 0/1 (BF16 Linear) and Lab 5/7 (W8A8 INT8 Tensor Core GEMM).
class CublasLtHandle {
 public:
  static constexpr size_t kDefaultWorkspaceBytes = 32ULL * 1024 * 1024;  // 32 MiB

  explicit CublasLtHandle(size_t workspace_bytes = kDefaultWorkspaceBytes,
                          int device_id = 0);
  ~CublasLtHandle();

  CublasLtHandle(const CublasLtHandle&) = delete;
  CublasLtHandle& operator=(const CublasLtHandle&) = delete;

  cublasLtHandle_t handle() const { return handle_; }
  void* workspace() const { return workspace_; }
  size_t workspace_bytes() const { return workspace_bytes_; }

 private:
  cublasLtHandle_t handle_ = nullptr;
  void* workspace_ = nullptr;
  size_t workspace_bytes_ = 0;
  int device_id_ = 0;
};

// --- TODO(Lab0.4): Implement in csrc/kernels/gemm.cu ---
//
// Computes Row-Major BF16 Matrix Multiplication using cuBLASLt (FP32 accumulation):
//   - If trans_b == false: C[M, N] = A[M, K] @ B[K, N]
//   - If trans_b == true:  C[M, N] = A[M, K] @ B[N, K]^T   (standard LLM Linear layer!)
//
// Requirements:
//   - A, B, C must be 2D, contiguous, CUDA tensors with DType::BF16.
//   - Shapes must match (M, K), (K, N) or (N, K), and (M, N).
void cublaslt_bf16_gemm(const CublasLtHandle& handle,
                        const Tensor& A,
                        const Tensor& B,
                        Tensor& C,
                        bool trans_b = false,
                        cudaStream_t stream = nullptr);

}  // namespace infersys
