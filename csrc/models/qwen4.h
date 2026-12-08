#pragma once

#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

#include "core/allocator.h"
#include "core/safetensors.h"
#include "core/tensor.h"
#include "engine/forward_batch.h"
#include "kernels/gemm.h"
#include "models/qwen4_config.h"
#include "quant/linear_op.h"
#include "state/paged_kv_pool.h"
#include "state/recurrent_state_pool.h"

namespace infersys {

class EngramPrefetcher;  // Forward-declared for Lab 8 async Host RAM -> GPU PLE prefetch

struct Qwen4HyperConnectionWeights {
  Tensor hc_norm;                              // [hc_count * hidden_size] BF16
  std::shared_ptr<LinearOp> input_mix_down;    // [hc_lowrank, hc_count * hidden_size]
  std::shared_ptr<LinearOp> input_mix_up;      // [hc_count * hidden_size, hc_lowrank]
  std::shared_ptr<LinearOp> block_inject;      // [hc_count, hc_count * hidden_size] (null on final mixer)
};

struct Qwen4LinearAttnWeights {
  std::shared_ptr<LinearOp> in_proj_qkv;  // [2*key_dim + value_dim, hidden_size]
  std::shared_ptr<LinearOp> in_proj_z;    // [value_dim, hidden_size]
  std::shared_ptr<LinearOp> in_proj_b;    // [num_v_heads, hidden_size]
  std::shared_ptr<LinearOp> in_proj_a;    // [num_v_heads, hidden_size]
  Tensor conv1d_weight;                   // [conv_dim, kernel_size] BF16 (squeezed from [C, 1, K])
  Tensor A_log;                           // [num_v_heads] FP32 or BF16
  Tensor dt_bias;                         // [num_v_heads] FP32 or BF16
  Tensor norm_weight;                     // [head_v_dim] BF16 (RMSNormGated)
  std::shared_ptr<LinearOp> out_proj;     // [hidden_size, value_dim]
};

struct Qwen4SparseAttnWeights {
  std::shared_ptr<LinearOp> q_proj;  // [num_q_heads * head_dim * 2, hidden_size] (Q + Gate!)
  std::shared_ptr<LinearOp> k_proj;  // [num_kv_heads * head_dim, hidden_size]
  std::shared_ptr<LinearOp> v_proj;  // [num_kv_heads * head_dim, hidden_size]
  std::shared_ptr<LinearOp> o_proj;  // [hidden_size, num_q_heads * head_dim]
  Tensor q_norm;                     // [head_dim] BF16
  Tensor k_norm;                     // [head_dim] BF16

  // QSA Block Indexer weights
  std::shared_ptr<LinearOp> index_qk_proj;  // [(idx_n_heads + idx_kv_heads) * idx_dim, hidden_size]
  Tensor index_q_layernorm;                 // [idx_dim] BF16
  Tensor index_k_layernorm;                 // [idx_dim] BF16
};

struct Qwen4MoEWeights {
  Tensor router_gate_weight;  // [num_experts, hidden_size] BF16 (ALWAYS kept in BF16!)

  // Routed 3D packed experts: either BF16 OR W8A8 INT8!
  bool is_w8a8_experts = false;
  Tensor experts_gate_up_bf16;   // [E, 2 * moe_inter, H] BF16
  Tensor experts_down_bf16;      // [E, H, moe_inter]     BF16
  Tensor experts_gate_up_int8;   // [E, 2 * moe_inter, H] INT8
  Tensor experts_gate_up_scale;  // [E, 2 * moe_inter]    FP32
  Tensor experts_down_int8;      // [E, H, moe_inter]     INT8
  Tensor experts_down_scale;     // [E, H]                FP32

  // Shared Expert + Sigmoid Gate
  std::shared_ptr<LinearOp> shared_gate_proj;
  std::shared_ptr<LinearOp> shared_up_proj;
  std::shared_ptr<LinearOp> shared_down_proj;
  Tensor shared_expert_gate_weight;  // [1, hidden_size] BF16
};

// Device-side PLE projection weights (tiny ~35 MB!).
// The massive ~41 GB `ngram_embedding.shard_0..127.weight` stays in 2TB Host RAM via mmap!
struct Qwen4PLEDeviceWeights {
  bool present = false;
  std::shared_ptr<LinearOp> key_proj;    // [hc_count * hidden_size, ple_embed_dim]
  std::shared_ptr<LinearOp> value_proj;  // [hidden_size, ple_embed_dim]
  Tensor norm_key;                       // [hc_count * hidden_size] BF16
  Tensor norm_query;                     // [hc_count * hidden_size] BF16
  Tensor norm_conv;                      // [hc_count * hidden_size] BF16
  Tensor conv1d_weight;                  // [hc_count * hidden_size, ple_conv_kernel_size] BF16
};

struct Qwen4LayerWeights {
  bool is_linear = true;
  Qwen4HyperConnectionWeights attn_hc;
  Qwen4HyperConnectionWeights mlp_hc;
  Qwen4LinearAttnWeights linear_attn;
  Qwen4SparseAttnWeights sparse_attn;
  Qwen4MoEWeights moe;
  Qwen4PLEDeviceWeights ple;
};

struct Qwen4Weights {
  Tensor embed_tokens;  // [vocab_size, hidden_size] BF16
  std::vector<Qwen4LayerWeights> layers;
  Qwen4HyperConnectionWeights final_hc_mixer;
  std::shared_ptr<LinearOp> lm_head;

  // Provided loader: auto-detects `model.language_model.*` vs `model.*`, supports
  // BF16 & W8A8 checkpoints, and skips loading the ~41 GB PLE N-gram table onto GPU!
  static Qwen4Weights load_from_archive(const Qwen4Config& config,
                                        const SafetensorsArchive& archive,
                                        const CublasLtHandle& cublas,
                                        CudaArenaAllocator& weight_arena,
                                        cudaStream_t stream = nullptr);

  static Qwen4LayerWeights load_single_decoder_layer(const std::string& layer_prefix,
                                                     bool is_linear,
                                                     bool has_ple,
                                                     const SafetensorsArchive& archive,
                                                     const CublasLtHandle& cublas,
                                                     CudaArenaAllocator& weight_arena,
                                                     cudaStream_t stream = nullptr);

  static Qwen4HyperConnectionWeights load_hc(const std::string& hc_prefix,
                                             bool has_inject,
                                             const SafetensorsArchive& archive,
                                             const CublasLtHandle& cublas,
                                             CudaArenaAllocator& weight_arena,
                                             cudaStream_t stream = nullptr);

  size_t total_gpu_weight_bytes() const;
};

class Qwen4TextModel {
 public:
  Qwen4TextModel(Qwen4Config config,
                 Qwen4Weights weights,
                 const CublasLtHandle* cublas);

  const Qwen4Config& config() const { return config_; }
  const Qwen4Weights& weights() const { return weights_; }

  void attach_engram_prefetcher(std::shared_ptr<EngramPrefetcher> prefetcher) {
    engram_prefetcher_ = std::move(prefetcher);
  }

  // --- TODO(Lab7.3): Implement Qwen4 Hybrid-MoE forward pass ---
  //
  // Runs full `Qwen4MoeTextModel` + `lm_head`:
  //   - If `engram_prefetcher_` is attached (Lab 8), kicks off async Host->GPU PLE
  //     N-gram prefetch on `transfer_stream` BEFORE Layer 0, and synchronizes via
  //     `cudaStreamWaitEvent` right before Layer 1 (`ple`)!
  //   - Updates `recurrent_pool` on the 30 linear layers, and `kv_pool` + `qsa_pool`
  //     on the 10 sparse attention layers.
  //   - Writes `[num_seqs, vocab_size]` (when `last_token_only == true`) or
  //     `[total_tokens, vocab_size]` (when `last_token_only == false`, used by
  //     Lab 9 MTP parallel target verification!) into `logits_out`.
  //   - Optionally writes pre-`lm_head` `[total_tokens, hidden_size]` hidden states
  //     into `last_hidden_out` (if `last_hidden_out != nullptr`, used by Lab 9 MTP!).
  void forward_batch(const ForwardBatch& batch,
                     PagedKVPool& kv_pool,
                     RecurrentStatePool& recurrent_pool,
                     QSAIndexerPool& qsa_pool,
                     CudaArenaAllocator& scratch_arena,
                     Tensor& logits_out,
                     bool last_token_only = true,
                     Tensor* last_hidden_out = nullptr,
                     cudaStream_t compute_stream = nullptr) const;

 private:
  Qwen4Config config_;
  Qwen4Weights weights_;
  const CublasLtHandle* cublas_ = nullptr;
  std::shared_ptr<EngramPrefetcher> engram_prefetcher_;
};

}  // namespace infersys
