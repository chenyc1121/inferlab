#include "quant/w8a8_linear.h"

#include "core/status.h"
#include "kernels/w8a8_kernels.h"

namespace infersys {

W8A8LinearOp::W8A8LinearOp(const CublasLtHandle* handle,
                           Tensor qweight_nk,
                           Tensor weight_scale_n)
    : handle_(handle),
      qweight_(std::move(qweight_nk)),
      weight_scale_(std::move(weight_scale_n)) {
  INFERSYS_CHECK(handle_ != nullptr, "W8A8LinearOp requires non-null CublasLtHandle");
  INFERSYS_CHECK(qweight_.ndim() == 2 && qweight_.dtype() == DType::INT8 && qweight_.is_cuda(),
                 "W8A8LinearOp qweight must be 2D INT8 CUDA tensor [N, K]");
  INFERSYS_CHECK(weight_scale_.ndim() == 1 && weight_scale_.dtype() == DType::FP32 &&
                     weight_scale_.is_cuda() && weight_scale_.dim(0) == qweight_.dim(0),
                 "W8A8LinearOp weight_scale must be 1D FP32 CUDA tensor [N]");
}

// ============================================================================
// TODO(Lab5.2): Implement W8A8LinearOp::forward (CUDA-Graph compatible!)
// ============================================================================

void W8A8LinearOp::forward(const Tensor& x,
                           Tensor& out,
                           CudaArenaAllocator& scratch,
                           cudaStream_t stream) const {
  // Hints:
  //   1. Validate `x` is `[M, K]` BF16 CUDA and `out` is `[M, N]` BF16 CUDA.
  //   2. Save `size_t mark = scratch.mark();` (use RAII or rewind before returning
  //      so deterministic scratch addresses preserve Lab 4 CUDA Graph compatibility!).
  //   3. Allocate temporary tensors from `scratch`:
  //        - `x_int8`    : `[M, K]`, `DType::INT8`
  //        - `act_scale` : `[M]`,    `DType::FP32`
  //        - `acc_int32` : `[M, N]`, `DType::INT32`
  //   4. Pipeline on `stream`:
  //        - `dynamic_per_token_quant_bf16_to_int8(x, x_int8, act_scale, stream)`
  //        - `cublaslt_int8_gemm(*handle_, x_int8, qweight_, acc_int32, stream)`
  //        - `dequant_int32_to_bf16(acc_int32, act_scale, weight_scale_, out, stream)`
  //   5. `scratch.rewind(mark);`
  (void)x;
  (void)out;
  (void)scratch;
  (void)stream;
  INFERSYS_TODO("Lab5.2", "Implement W8A8LinearOp::forward()");
}

}  // namespace infersys
