#include "kernels/gemm.h"

#include "core/cuda_check.h"

namespace infersys {

CublasLtHandle::CublasLtHandle(size_t workspace_bytes, int device_id)
    : workspace_bytes_(workspace_bytes), device_id_(device_id) {
  CUDA_CHECK(cudaSetDevice(device_id_));
  CUBLAS_CHECK(cublasLtCreate(&handle_));
  if (workspace_bytes_ > 0) {
    CUDA_CHECK(cudaMalloc(&workspace_, workspace_bytes_));
  }
}

CublasLtHandle::~CublasLtHandle() {
  if (workspace_ != nullptr) {
    cudaSetDevice(device_id_);
    cudaFree(workspace_);
    workspace_ = nullptr;
  }
  if (handle_ != nullptr) {
    cublasLtDestroy(handle_);
    handle_ = nullptr;
  }
}

// ============================================================================
// TODO(Lab0.4): Implement Row-Major BF16 GEMM via cuBLASLt
// ============================================================================

void cublaslt_bf16_gemm(const CublasLtHandle& handle,
                        const Tensor& A,
                        const Tensor& B,
                        Tensor& C,
                        bool trans_b,
                        cudaStream_t stream) {
  // Hints (Row-Major -> Column-Major transpose identity):
  //   A row-major matrix X of shape [R, C] is identical in memory to a column-major
  //   matrix X^T of shape [C, R] with leading dimension ld = C.
  //
  //   We want row-major C[M, N] = A[M, K] @ op(B), so in column-major:
  //     C^T[N, M] = op(B)^T @ A^T[K, M]
  //
  //   Therefore pass B as the FIRST operand and A as the SECOND operand to cublasLtMatmul:
  //     - First operand (B):
  //         * trans_b == false: B is row-major [K, N] -> col-major B^T is [N, K], ld = N.
  //           We want B^T directly => op_b = CUBLAS_OP_N, layout(CUDA_R_16BF, N, K, N).
  //         * trans_b == true:  B is row-major [N, K] -> col-major B^T is [K, N], ld = K.
  //           We want (B^T)^T = B[N, K] => op_b = CUBLAS_OP_T, layout(CUDA_R_16BF, K, N, K).
  //     - Second operand (A):
  //         * A is row-major [M, K] -> col-major A^T is [K, M], ld = K.
  //           We want A^T directly => op_a = CUBLAS_OP_N, layout(CUDA_R_16BF, K, M, K).
  //     - Output operand (C):
  //         * C is row-major [M, N] -> col-major C^T is [N, M], ld = N.
  //           layout(CUDA_R_16BF, N, M, N).
  //
  //   cuBLASLt steps:
  //     1. Validate 2D, CUDA, BF16, contiguous, and dimension compatibility (M, K, N).
  //        If M == 0 || N == 0 || K == 0, return early.
  //     2. Create descriptors:
  //        - cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F)
  //        - Set CUBLASLT_MATMUL_DESC_TRANSA = op_b, CUBLASLT_MATMUL_DESC_TRANSB = op_a
  //        - cublasLtMatrixLayoutCreate for B_desc, A_desc, C_desc
  //        - cublasLtMatmulPreferenceCreate + set CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
  //     3. cublasLtMatmulAlgoGetHeuristic(...) -> check returned_results > 0
  //     4. cublasLtMatmul(handle.handle(), op_desc, &alpha, B.data_ptr(), B_desc,
  //                       A.data_ptr(), A_desc, &beta, C.data_ptr(), C_desc,
  //                       C.data_ptr(), C_desc, &heuristic.algo,
  //                       handle.workspace(), handle.workspace_bytes(), stream)
  //     5. Destroy all descriptors (even on exception, or via simple RAII guards!).
  (void)handle;
  (void)A;
  (void)B;
  (void)C;
  (void)trans_b;
  (void)stream;
  INFERSYS_TODO("Lab0.4", "Implement cublaslt_bf16_gemm()");
}

}  // namespace infersys
