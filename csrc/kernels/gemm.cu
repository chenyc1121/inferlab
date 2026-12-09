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
  INFERSYS_CHECK(A.ndim() == 2 && B.ndim() == 2 && C.ndim() == 2,"cublaslt_bf16_gemm requires 2D tensors");
  INFERSYS_CHECK(A.is_cuda() && B.is_cuda() && C.is_cuda(),"cublaslt_bf16_gemm requires CUDA tensors");
  INFERSYS_CHECK(A.dtype() == DType::BF16 && B.dtype() == DType::BF16 && C.dtype() == DType::BF16,"cublaslt_bf16_gemm requires BF16 tensors");
  INFERSYS_CHECK(A.is_contiguous() && B.is_contiguous() && C.is_contiguous(),"cublaslt_bf16_gemm requires contiguous tensors");

  const int64_t M=A.dim(0);
  const int64_t K=A.dim(1);
  const int64_t N=C.dim(1);

  INFERSYS_CHECK(C.dim(0)==M,"C rows must equal A rows");
  if(trans_b){
    INFERSYS_CHECK(B.dim(0)==N&&B.dim(1)==K,"B must be [n,k] if trans_b is true");
  }else{
    INFERSYS_CHECK(B.dim(0)==K&&B.dim(1)==N,"B must be [k,n] if trans_b is false");
  }
  if(M==0||K==0||N==0)return;

  struct LtDescs {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t a = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    ~LtDescs() {
      if (pref) cublasLtMatmulPreferenceDestroy(pref);
      if (c) cublasLtMatrixLayoutDestroy(c);
      if (a) cublasLtMatrixLayoutDestroy(a);
      if (b) cublasLtMatrixLayoutDestroy(b);
      if (op) cublasLtMatmulDescDestroy(op);
    }
  } d;
  
  CUBLAS_CHECK(cublasLtMatmulDescCreate(&d.op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
  cublasOperation_t op_b=trans_b? CUBLAS_OP_T:CUBLAS_OP_N;
  cublasOperation_t op_a=CUBLAS_OP_N;
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(d.op,CUBLASLT_MATMUL_DESC_TRANSA,&op_b,sizeof(op_b)));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(d.op,CUBLASLT_MATMUL_DESC_TRANSB,&op_a,sizeof(op_a)));

  if(trans_b){
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&d.b,CUDA_R_16BF,K,N,K));
  }else{
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&d.b,CUDA_R_16BF,N,K,N));
  }
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&d.a,CUDA_R_16BF,K,M,K));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&d.c,CUDA_R_16BF,N,M,N));

  CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&d.pref));
  size_t ws_bytes=handle.workspace_bytes();
  CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(d.pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws_bytes,sizeof(ws_bytes)));

  cublasLtMatmulHeuristicResult_t heuristic{};
  int returned_results=0;
  CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
    handle.handle(),d.op,d.b,d.a,d.c,d.c,d.pref,1,&heuristic,&returned_results
  ));
  INFERSYS_CHECK(returned_results>0,"cuBLASLt found no valid BF16 GEMM heuristic for M="<<M<<",N="<<N<<"<K="<<K);

  const float alpha=1.0f;
  const float beta=0.0f;
  CUBLAS_CHECK(cublasLtMatmul(
    handle.handle(),
    d.op,
    &alpha,
    B.data_ptr(), d.b,  
    A.data_ptr(), d.a,
    &beta,
    C.data_ptr(), d.c,   
    C.data_ptr(), d.c,   
    &heuristic.algo,
    handle.workspace(),
    handle.workspace_bytes(),
    stream)
  );
}

}  // namespace infersys
