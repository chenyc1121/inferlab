#include "models/qwen4.h"

#include "core/cuda_check.h"
#include "core/status.h"
#include "engine/engram_prefetcher.h"
#include "quant/w8a8_linear.h"

namespace infersys {

namespace {

std::shared_ptr<LinearOp> load_qwen4_linear(const std::string& prefix,
                                            const SafetensorsArchive& archive,
                                            const CublasLtHandle& cublas,
                                            CudaArenaAllocator& arena,
                                            cudaStream_t stream) {
  if (archive.has_tensor(prefix + ".qweight") &&
      archive.has_tensor(prefix + ".weight_scale")) {
    Tensor qw = archive.load_tensor_to_cuda(prefix + ".qweight", arena, stream);
    Tensor sc = archive.load_tensor_to_cuda(prefix + ".weight_scale", arena, stream);
    return std::make_shared<W8A8LinearOp>(&cublas, std::move(qw), std::move(sc));
  }
  Tensor w = archive.load_tensor_to_cuda(prefix + ".weight", arena, stream);
  return std::make_shared<BF16LinearOp>(&cublas, std::move(w));
}

Tensor squeeze_conv1d_weight(Tensor raw) {
  // Conv1d weight in HF is [channels, 1, kernel_size] -> view as [channels, kernel_size]
  if (raw.ndim() == 3 && raw.dim(1) == 1) {
    return raw.view({raw.dim(0), raw.dim(2)});
  }
  return raw;
}

}  // namespace

Qwen4HyperConnectionWeights Qwen4Weights::load_hc(const std::string& hc_prefix,
                                                  bool has_inject,
                                                  const SafetensorsArchive& archive,
                                                  const CublasLtHandle& cublas,
                                                  CudaArenaAllocator& weight_arena,
                                                  cudaStream_t stream) {
  Qwen4HyperConnectionWeights hc;
  hc.hc_norm = archive.load_tensor_to_cuda(hc_prefix + ".hc_norm.weight", weight_arena, stream);
  hc.input_mix_down = load_qwen4_linear(
      hc_prefix + ".input_mix_weight_down", archive, cublas, weight_arena, stream);
  hc.input_mix_up = load_qwen4_linear(
      hc_prefix + ".input_mix_weight_up", archive, cublas, weight_arena, stream);
  if (has_inject) {
    hc.block_inject = load_qwen4_linear(
        hc_prefix + ".block_inject_weight", archive, cublas, weight_arena, stream);
  }
  return hc;
}

Qwen4LayerWeights Qwen4Weights::load_single_decoder_layer(
    const std::string& base,
    bool is_linear,
    bool has_ple,
    const SafetensorsArchive& archive,
    const CublasLtHandle& cublas,
    CudaArenaAllocator& weight_arena,
    cudaStream_t stream) {
  Qwen4LayerWeights lw;
  lw.is_linear = is_linear;
  lw.attn_hc = load_hc(base + ".attn_hyper_connection", true, archive, cublas, weight_arena, stream);
  lw.mlp_hc = load_hc(base + ".mlp_hyper_connection", true, archive, cublas, weight_arena, stream);

  if (is_linear) {
    std::string la = base + ".linear_attn";
    lw.linear_attn.in_proj_qkv = load_qwen4_linear(la + ".in_proj_qkv", archive, cublas, weight_arena, stream);
    lw.linear_attn.in_proj_z = load_qwen4_linear(la + ".in_proj_z", archive, cublas, weight_arena, stream);
    lw.linear_attn.in_proj_b = load_qwen4_linear(la + ".in_proj_b", archive, cublas, weight_arena, stream);
    lw.linear_attn.in_proj_a = load_qwen4_linear(la + ".in_proj_a", archive, cublas, weight_arena, stream);
    lw.linear_attn.conv1d_weight = squeeze_conv1d_weight(
        archive.load_tensor_to_cuda(la + ".conv1d.weight", weight_arena, stream));
    lw.linear_attn.A_log = archive.load_tensor_to_cuda(la + ".A_log", weight_arena, stream);
    lw.linear_attn.dt_bias = archive.load_tensor_to_cuda(la + ".dt_bias", weight_arena, stream);
    lw.linear_attn.norm_weight = archive.load_tensor_to_cuda(la + ".norm.weight", weight_arena, stream);
    lw.linear_attn.out_proj = load_qwen4_linear(la + ".out_proj", archive, cublas, weight_arena, stream);
  } else {
    std::string sa = base + ".self_attn";
    lw.sparse_attn.q_proj = load_qwen4_linear(sa + ".q_proj", archive, cublas, weight_arena, stream);
    lw.sparse_attn.k_proj = load_qwen4_linear(sa + ".k_proj", archive, cublas, weight_arena, stream);
    lw.sparse_attn.v_proj = load_qwen4_linear(sa + ".v_proj", archive, cublas, weight_arena, stream);
    lw.sparse_attn.o_proj = load_qwen4_linear(sa + ".o_proj", archive, cublas, weight_arena, stream);
    lw.sparse_attn.q_norm = archive.load_tensor_to_cuda(sa + ".q_norm.weight", weight_arena, stream);
    lw.sparse_attn.k_norm = archive.load_tensor_to_cuda(sa + ".k_norm.weight", weight_arena, stream);
    lw.sparse_attn.index_qk_proj = load_qwen4_linear(
        sa + ".indexer.index_qk_proj", archive, cublas, weight_arena, stream);
    lw.sparse_attn.index_q_layernorm = archive.load_tensor_to_cuda(
        sa + ".indexer.q_layernorm.weight", weight_arena, stream);
    lw.sparse_attn.index_k_layernorm = archive.load_tensor_to_cuda(
        sa + ".indexer.k_layernorm.weight", weight_arena, stream);
  }

  std::string mp = base + ".mlp";
  lw.moe.router_gate_weight = archive.load_tensor_to_cuda(mp + ".gate.weight", weight_arena, stream);
  if (archive.has_tensor(mp + ".experts.gate_up_proj.qweight")) {
    lw.moe.is_w8a8_experts = true;
    lw.moe.experts_gate_up_int8 = archive.load_tensor_to_cuda(
        mp + ".experts.gate_up_proj.qweight", weight_arena, stream);
    lw.moe.experts_gate_up_scale = archive.load_tensor_to_cuda(
        mp + ".experts.gate_up_proj.weight_scale", weight_arena, stream);
    lw.moe.experts_down_int8 = archive.load_tensor_to_cuda(
        mp + ".experts.down_proj.qweight", weight_arena, stream);
    lw.moe.experts_down_scale = archive.load_tensor_to_cuda(
        mp + ".experts.down_proj.weight_scale", weight_arena, stream);
  } else {
    lw.moe.is_w8a8_experts = false;
    lw.moe.experts_gate_up_bf16 = archive.load_tensor_to_cuda(
        mp + ".experts.gate_up_proj", weight_arena, stream);
    lw.moe.experts_down_bf16 = archive.load_tensor_to_cuda(
        mp + ".experts.down_proj", weight_arena, stream);
  }
  lw.moe.shared_gate_proj = load_qwen4_linear(
      mp + ".shared_expert.gate_proj", archive, cublas, weight_arena, stream);
  lw.moe.shared_up_proj = load_qwen4_linear(
      mp + ".shared_expert.up_proj", archive, cublas, weight_arena, stream);
  lw.moe.shared_down_proj = load_qwen4_linear(
      mp + ".shared_expert.down_proj", archive, cublas, weight_arena, stream);
  lw.moe.shared_expert_gate_weight = archive.load_tensor_to_cuda(
      mp + ".shared_expert_gate.weight", weight_arena, stream);

  if (has_ple && archive.has_tensor(base + ".ple.key_proj.weight")) {
    std::string pp = base + ".ple";
    lw.ple.present = true;
    lw.ple.key_proj = load_qwen4_linear(pp + ".key_proj", archive, cublas, weight_arena, stream);
    lw.ple.value_proj = load_qwen4_linear(pp + ".value_proj", archive, cublas, weight_arena, stream);
    lw.ple.norm_key = archive.load_tensor_to_cuda(pp + ".norm_key.weight", weight_arena, stream);
    lw.ple.norm_query = archive.load_tensor_to_cuda(pp + ".norm_query.weight", weight_arena, stream);
    lw.ple.norm_conv = archive.load_tensor_to_cuda(pp + ".norm_conv.weight", weight_arena, stream);
    lw.ple.conv1d_weight = squeeze_conv1d_weight(
        archive.load_tensor_to_cuda(pp + ".conv1d.weight", weight_arena, stream));
  }
  return lw;
}

Qwen4Weights Qwen4Weights::load_from_archive(const Qwen4Config& config,
                                             const SafetensorsArchive& archive,
                                             const CublasLtHandle& cublas,
                                             CudaArenaAllocator& weight_arena,
                                             cudaStream_t stream) {
  std::string root = archive.has_tensor("model.language_model.embed_tokens.weight")
                         ? "model.language_model"
                         : "model";
  size_t before_used = weight_arena.used();

  Qwen4Weights w;
  w.embed_tokens = archive.load_tensor_to_cuda(root + ".embed_tokens.weight", weight_arena, stream);
  w.layers.reserve(static_cast<size_t>(config.num_hidden_layers));
  for (int64_t l = 0; l < config.num_hidden_layers; ++l) {
    std::string lprefix = root + ".layers." + std::to_string(l);
    w.layers.push_back(load_single_decoder_layer(lprefix,
                                                 config.is_linear_layer(l),
                                                 config.has_ple(l),
                                                 archive,
                                                 cublas,
                                                 weight_arena,
                                                 stream));
  }
  w.final_hc_mixer = load_hc(
      root + ".hyper_connection_mixer", false, archive, cublas, weight_arena, stream);

  if (config.tie_word_embeddings || !archive.has_tensor("lm_head.weight")) {
    w.lm_head = std::make_shared<BF16LinearOp>(&cublas, w.embed_tokens);
  } else {
    Tensor head_w = archive.load_tensor_to_cuda("lm_head.weight", weight_arena, stream);
    w.lm_head = std::make_shared<BF16LinearOp>(&cublas, std::move(head_w));
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  (void)before_used;
  return w;
}

size_t Qwen4Weights::total_gpu_weight_bytes() const {
  size_t total = embed_tokens.nbytes() + lm_head->weight_bytes();
  for (const auto& lw : layers) {
    if (lw.moe.is_w8a8_experts) {
      total += lw.moe.experts_gate_up_int8.nbytes() + lw.moe.experts_gate_up_scale.nbytes() +
               lw.moe.experts_down_int8.nbytes() + lw.moe.experts_down_scale.nbytes();
    } else {
      total += lw.moe.experts_gate_up_bf16.nbytes() + lw.moe.experts_down_bf16.nbytes();
    }
    total += lw.moe.shared_gate_proj->weight_bytes() +
             lw.moe.shared_up_proj->weight_bytes() +
             lw.moe.shared_down_proj->weight_bytes();
  }
  return total;
}

Qwen4TextModel::Qwen4TextModel(Qwen4Config config,
                               Qwen4Weights weights,
                               const CublasLtHandle* cublas)
    : config_(std::move(config)), weights_(std::move(weights)), cublas_(cublas) {
  INFERSYS_CHECK(cublas_ != nullptr, "Qwen4TextModel requires non-null CublasLtHandle");
}

// ============================================================================
// TODO(Lab7.3): Implement Full Qwen4 Hybrid-MoE Forward Pass
// ============================================================================

void Qwen4TextModel::forward_batch(const ForwardBatch& batch,
                                   PagedKVPool& kv_pool,
                                   RecurrentStatePool& recurrent_pool,
                                   QSAIndexerPool& qsa_pool,
                                   CudaArenaAllocator& scratch_arena,
                                   Tensor& logits_out,
                                   bool last_token_only,
                                   Tensor* last_hidden_out,
                                   cudaStream_t compute_stream) const {
  // Hints:
  //   1. Save `size_t mark = scratch_arena.mark();` (rewind on return!).
  //   2. If `engram_prefetcher_ != nullptr` (Lab 8): kick off asynchronous CPU mmap
  //      gather + `transfer_stream` H2D copy BEFORE `embed_tokens` & Layer 0!
  //   3. `embed_tokens` `[T, H]` -> tile `hc_count` times to `hyper [T, hc_count * H]`.
  //   4. Track `lin_idx = 0` and `qsa_idx = 0` across `l = 0 .. num_hidden_layers - 1`:
  //        a) If `lw.ple.present && engram_prefetcher_ != nullptr`:
  //             Wait on `engram_prefetcher_` event (`cudaStreamWaitEvent`), compute
  //             PLE gated dilated-conv injection, and add into `hyper`!
  //        b) `attn_hc`: `qwen4_rmsnorm_plus1_bf16(..., group_size=H)` -> `mix_down` -> SiLU(/hc)
  //           -> `mix_up` -> `qwen4_hyper_mix_streams_bf16` -> `attn_in [T, H]`;
  //           plus `block_inject` -> `inject_logits [T, hc_count]`.
  //        c) If `lw.is_linear`: run Gated DeltaNet (`in_proj_qkv/z/b/a` -> `causal_conv1d_silu`
  //           -> `gated_deltanet_recurrent_bf16` on `recurrent_pool` layer `lin_idx++`
  //           -> `qwen4_rmsnorm_gated_bf16` -> `out_proj`).
  //           Else: run QSA (`q/k/v_proj` -> `q_norm/k_norm (+1)` -> `partial_rope` ->
  //           `reshape_and_cache_kv` + `indexer` -> `qsa_sparse_decode_attention` -> `o_proj`
  //           on `kv_pool` / `qsa_pool` layer `qsa_idx++`).
  //        d) `qwen4_hyper_inject_inplace_bf16(hyper, attn_out, inject_logits, hc_count)`.
  //        e) `mlp_hc` -> `moe_topk_softmax_router_bf16` -> `moe_grouped_experts_{bf16|w8a8}`
  //           + `sigmoid(shared_expert_gate(x)) * shared_expert(x)` -> `hyper_inject`.
  //   5. Collapse `hyper [T, hc_count * H]` via `final_hc_mixer` (`use_combine = false`) -> `final_h [T, H]`.
  //   6. If `last_hidden_out != nullptr`, copy `final_h` into `*last_hidden_out` (for Lab 9 MTP!).
  //   7. Gather last token per seq (if `last_token_only`) and run `weights_.lm_head->forward(..., logits_out, ...)`.
  (void)batch;
  (void)kv_pool;
  (void)recurrent_pool;
  (void)qsa_pool;
  (void)scratch_arena;
  (void)logits_out;
  (void)last_token_only;
  (void)last_hidden_out;
  (void)compute_stream;
  INFERSYS_TODO("Lab7.3", "Implement Qwen4TextModel::forward_batch()");
}

}  // namespace infersys
