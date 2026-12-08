#pragma once

#include <cuda_runtime.h>

#include <memory>
#include <vector>

#include "core/allocator.h"
#include "core/safetensors.h"
#include "core/tensor.h"
#include "engine/forward_batch.h"
#include "kernels/attention_naive.h"
#include "kernels/gemm.h"
#include "models/qwen3_config.h"
#include "quant/linear_op.h"
#include "state/paged_kv_pool.h"

namespace infersys {

struct Qwen3LayerWeights {
  Tensor input_layernorm;           // [hidden_size] BF16
  std::shared_ptr<LinearOp> q_proj; // [q_dim, hidden_size] (BF16 or W8A8)
  std::shared_ptr<LinearOp> k_proj; // [kv_dim, hidden_size] (BF16 or W8A8)
  std::shared_ptr<LinearOp> v_proj; // [kv_dim, hidden_size] (BF16 or W8A8)
  Tensor q_norm;                    // [head_dim] BF16 (when config.use_qk_norm == true)
  Tensor k_norm;                    // [head_dim] BF16 (when config.use_qk_norm == true)
  std::shared_ptr<LinearOp> o_proj; // [hidden_size, q_dim] (BF16 or W8A8)

  Tensor post_attention_layernorm;     // [hidden_size] BF16
  std::shared_ptr<LinearOp> gate_proj; // [intermediate_size, hidden_size]
  std::shared_ptr<LinearOp> up_proj;   // [intermediate_size, hidden_size]
  std::shared_ptr<LinearOp> down_proj; // [hidden_size, intermediate_size]
};

struct Qwen3Weights {
  Tensor embed_tokens;                // [vocab_size, hidden_size] BF16
  std::vector<Qwen3LayerWeights> layers;
  Tensor final_norm;                  // [hidden_size] BF16
  std::shared_ptr<LinearOp> lm_head;  // [vocab_size, hidden_size] BF16

  // Provided loader: seamlessly loads either pure BF16 HuggingFace weights OR
  // Lab 5 W8A8 quantized checkpoints (.qweight + .weight_scale).
  static Qwen3Weights load_from_archive(const Qwen3Config& config,
                                        const SafetensorsArchive& archive,
                                        const CublasLtHandle& cublas,
                                        CudaArenaAllocator& weight_arena,
                                        cudaStream_t stream = nullptr);

  size_t total_linear_weight_bytes() const;
};

class Qwen3Model {
 public:
  Qwen3Model(Qwen3Config config,
             Qwen3Weights weights,
             const CublasLtHandle* cublas);

  const Qwen3Config& config() const { return config_; }
  const Qwen3Weights& weights() const { return weights_; }

  void set_use_fused_kernels(bool enabled) { use_fused_kernels_ = enabled; }
  bool use_fused_kernels() const { return use_fused_kernels_; }

  // --- TODO(Lab1.3): Single-sequence forward pass with NaiveKVCache ---
  //
  // token_ids       : [num_tokens] INT32 on CUDA
  // start_pos       : starting sequence position (usually kv_cache.current_len)
  // kv_cache        : updated with new K/V states (increments current_len by num_tokens)
  // scratch_arena   : temporary workspace (MUST be restored via mark()/rewind() before return!)
  // logits_out      : pre-allocated output tensor:
  //                     - [1, vocab_size] BF16 if last_token_only == true
  //                     - [num_tokens, vocab_size] BF16 if last_token_only == false
  void forward_naive(const Tensor& token_ids,
                     int64_t start_pos,
                     NaiveKVCache& kv_cache,
                     CudaArenaAllocator& scratch_arena,
                     Tensor& logits_out,
                     bool last_token_only = true,
                     cudaStream_t stream = nullptr) const;

  // --- TODO(Lab2.3 & Lab4.1): Batched forward pass over PagedKVPool ---
  //
  // Consumes `ForwardBatch` (supporting pure Prefill, pure Decode, or mixed
  // Chunked-Prefill + Decode!) and writes `[batch.num_seqs, vocab_size]` BF16
  // next-token logits into `logits_out`.
  // When `use_fused_kernels_ == true` (Lab 4), dispatches fused RMSNorm+Residual
  // and fused QK-Norm+RoPE+KV-Cache kernels!
  void forward_batch(const ForwardBatch& batch,
                     PagedKVPool& kv_pool,
                     CudaArenaAllocator& scratch_arena,
                     Tensor& logits_out,
                     cudaStream_t stream = nullptr) const;

 private:
  Qwen3Config config_;
  Qwen3Weights weights_;
  const CublasLtHandle* cublas_ = nullptr;
  bool use_fused_kernels_ = false;
};

}  // namespace infersys
