#include "quant/linear_op.h"

#include "core/status.h"

namespace infersys {

BF16LinearOp::BF16LinearOp(const CublasLtHandle* handle, Tensor weight_nk)
    : handle_(handle), weight_(std::move(weight_nk)) {
  INFERSYS_CHECK(handle_ != nullptr, "BF16LinearOp requires non-null CublasLtHandle");
  INFERSYS_CHECK(weight_.ndim() == 2 && weight_.dtype() == DType::BF16 && weight_.is_cuda(),
                 "BF16LinearOp weight must be a 2D CUDA BF16 tensor [N, K]");
}

void BF16LinearOp::forward(const Tensor& x,
                           Tensor& out,
                           CudaArenaAllocator& /*scratch*/,
                           cudaStream_t stream) const {
  INFERSYS_CHECK(x.ndim() == 2 && out.ndim() == 2,
                 "BF16LinearOp expects 2D [M, K] input and [M, N] output");
  cublaslt_bf16_gemm(*handle_, x, weight_, out, /*trans_b=*/true, stream);
}

}  // namespace infersys
