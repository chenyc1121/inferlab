#include "models/qwen3.h"

#include <string>

#include "core/cuda_check.h"
#include "core/status.h"
#include "kernels/attention_naive.h"
#include "kernels/elementwise.h"
#include "quant/w8a8_linear.h"

namespace infersys {

namespace {

std::shared_ptr<LinearOp> load_linear_or_quant(
    const std::string& prefix,
    const SafetensorsArchive& archive,
    const CublasLtHandle& cublas,
    CudaArenaAllocator& arena,
    cudaStream_t stream) {
  std::string qweight_name = prefix + ".qweight";
  std::string scale_name = prefix + ".weight_scale";
  if (archive.has_tensor(qweight_name) && archive.has_tensor(scale_name)) {
    Tensor qw = archive.load_tensor_to_cuda(qweight_name, arena, stream);
    Tensor sc = archive.load_tensor_to_cuda(scale_name, arena, stream);
    return std::make_shared<W8A8LinearOp>(&cublas, std::move(qw), std::move(sc));
  }
  Tensor w = archive.load_tensor_to_cuda(prefix + ".weight", arena, stream);
  return std::make_shared<BF16LinearOp>(&cublas, std::move(w));
}

}  // namespace

Qwen3Weights Qwen3Weights::load_from_archive(const Qwen3Config& config,
                                             const SafetensorsArchive& archive,
                                             const CublasLtHandle& cublas,
                                             CudaArenaAllocator& weight_arena,
                                             cudaStream_t stream) {
  Qwen3Weights w;
  w.embed_tokens = archive.load_tensor_to_cuda(
      "model.embed_tokens.weight", weight_arena, stream);

  w.layers.resize(static_cast<size_t>(config.num_hidden_layers));
  for (int64_t i = 0; i < config.num_hidden_layers; ++i) {
    auto& lw = w.layers[static_cast<size_t>(i)];
    std::string base = "model.layers." + std::to_string(i);

    lw.input_layernorm = archive.load_tensor_to_cuda(
        base + ".input_layernorm.weight", weight_arena, stream);
    lw.q_proj = load_linear_or_quant(
        base + ".self_attn.q_proj", archive, cublas, weight_arena, stream);
    lw.k_proj = load_linear_or_quant(
        base + ".self_attn.k_proj", archive, cublas, weight_arena, stream);
    lw.v_proj = load_linear_or_quant(
        base + ".self_attn.v_proj", archive, cublas, weight_arena, stream);

    if (config.use_qk_norm) {
      lw.q_norm = archive.load_tensor_to_cuda(
          base + ".self_attn.q_norm.weight", weight_arena, stream);
      lw.k_norm = archive.load_tensor_to_cuda(
          base + ".self_attn.k_norm.weight", weight_arena, stream);
    }
    lw.o_proj = load_linear_or_quant(
        base + ".self_attn.o_proj", archive, cublas, weight_arena, stream);

    lw.post_attention_layernorm = archive.load_tensor_to_cuda(
        base + ".post_attention_layernorm.weight", weight_arena, stream);
    lw.gate_proj = load_linear_or_quant(
        base + ".mlp.gate_proj", archive, cublas, weight_arena, stream);
    lw.up_proj = load_linear_or_quant(
        base + ".mlp.up_proj", archive, cublas, weight_arena, stream);
    lw.down_proj = load_linear_or_quant(
        base + ".mlp.down_proj", archive, cublas, weight_arena, stream);
  }

  w.final_norm = archive.load_tensor_to_cuda("model.norm.weight", weight_arena, stream);
  if (config.tie_word_embeddings || !archive.has_tensor("lm_head.weight")) {
    w.lm_head = std::make_shared<BF16LinearOp>(&cublas, w.embed_tokens);
  } else {
    Tensor head_w = archive.load_tensor_to_cuda("lm_head.weight", weight_arena, stream);
    w.lm_head = std::make_shared<BF16LinearOp>(&cublas, std::move(head_w));
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  return w;
}

size_t Qwen3Weights::total_linear_weight_bytes() const {
  size_t total = 0;
  for (const auto& l : layers) {
    total += l.q_proj->weight_bytes() + l.k_proj->weight_bytes() +
             l.v_proj->weight_bytes() + l.o_proj->weight_bytes() +
             l.gate_proj->weight_bytes() + l.up_proj->weight_bytes() +
             l.down_proj->weight_bytes();
  }
  return total;
}

Qwen3Model::Qwen3Model(Qwen3Config config,
                       Qwen3Weights weights,
                       const CublasLtHandle* cublas)
    : config_(config), weights_(std::move(weights)), cublas_(cublas) {
  INFERSYS_CHECK(cublas_ != nullptr, "Qwen3Model requires non-null CublasLtHandle");
}

// ============================================================================
// TODO(Lab1.3): Implement Qwen3 single-sequence forward pass with NaiveKVCache
// ============================================================================

void Qwen3Model::forward_naive(const Tensor& token_ids,
                               int64_t start_pos,
                               NaiveKVCache& kv_cache,
                               CudaArenaAllocator& scratch_arena,
                               Tensor& logits_out,
                               bool last_token_only,
                               cudaStream_t stream) const {
  // Hints:
  //   1. Save `size_t scratch_mark = scratch_arena.mark();` and rewind before returning
  //      (use a small RAII scope guard so scratch memory never leaks!).
  //   2. Build `[num_tokens]` INT32 `positions` `[start_pos, start_pos + 1, ...]` on GPU.
  //   3. `embedding_lookup_bf16(token_ids, weights_.embed_tokens, hidden, stream)`.
  //   4. For each layer `l` in `0 .. config_.num_hidden_layers - 1`:
  //        a) `rmsnorm_bf16(hidden, lw.input_layernorm, norm_buf, config_.rms_norm_eps, stream)`
  //        b) `lw.q_proj->forward(norm_buf, q_2d, scratch_arena, stream)` (and k_proj, v_proj)
  //        c) If `config_.use_qk_norm`:
  //             View `q_2d` as `[num_tokens * num_q_heads, head_dim]` and call `rmsnorm_bf16`
  //             with `lw.q_norm`; same for `k_2d` with `lw.k_norm`!
  //        d) View Q as `[num_tokens, num_q_heads, head_dim]`, K/V as `[num_tokens, num_kv_heads, head_dim]`,
  //           call `rope_inplace_bf16(q_3d, k_3d, positions, config_.rope_theta, stream)`.
  //        e) `append_naive_kv_cache_bf16(k_3d, v_3d, kv_cache.k_layers[l], kv_cache.v_layers[l], start_pos, stream)`.
  //        f) `causal_gqa_attention_naive_bf16(q_3d, kv_cache.k_layers[l], kv_cache.v_layers[l], attn_out_3d, start_pos, stream)`.
  //        g) `lw.o_proj->forward(attn_out_2d, proj_out, scratch_arena, stream)` + `residual_add_inplace_bf16(hidden, proj_out, stream)`.
  //        h) `rmsnorm_bf16(hidden, lw.post_attention_layernorm, norm_buf, ...)` -> `gate_proj` & `up_proj`
  //           -> `swiglu_bf16` -> `down_proj` -> `residual_add_inplace_bf16(hidden, mlp_out, stream)`.
  //   5. Update `kv_cache.current_len = start_pos + num_tokens`.
  //   6. If `last_token_only`, slice `hidden.slice(num_tokens - 1, num_tokens)` (`[1, hidden_size]`),
  //      apply `rmsnorm_bf16(..., weights_.final_norm, ...)`, and compute `weights_.lm_head->forward(..., logits_out, ...)`.
  (void)token_ids;
  (void)start_pos;
  (void)kv_cache;
  (void)scratch_arena;
  (void)logits_out;
  (void)last_token_only;
  (void)stream;
  INFERSYS_TODO("Lab1.3", "Implement Qwen3Model::forward_naive()");
}

// ============================================================================
// TODO(Lab2.3 & Lab4.1): Implement batched PagedAttention Qwen3 forward pass
// ============================================================================

void Qwen3Model::forward_batch(const ForwardBatch& batch,
                               PagedKVPool& kv_pool,
                               CudaArenaAllocator& scratch_arena,
                               Tensor& logits_out,
                               cudaStream_t stream) const {
  // Hints (Lab 2.3):
  //   - Same layer math as `forward_naive`, EXCEPT:
  //       * `batch.token_ids` and `batch.positions` are flattened `[batch.total_tokens]`.
  //       * Replace `append_naive_kv_cache_bf16` with `reshape_and_cache_kv_bf16(..., batch.slot_mapping, ...)`.
  //       * If `batch.is_decode_only`, call `paged_decode_attention_bf16(...)`;
  //         otherwise call `paged_prefill_attention_bf16(..., batch.cu_seqlens_q, ...)`.
  //       * Before `final_norm` + `lm_head`, gather the last query token row of each
  //         sequence (`cu_seqlens_q[b + 1] - 1` for `b` in `0 .. batch.num_seqs - 1`;
  //         note when `batch.is_decode_only`, `hidden` is already `[num_seqs, hidden_size]`!).
  //   - Upgrade in Lab 4.1:
  //       * When `use_fused_kernels_` is true, use `fused_add_rmsnorm_bf16` and
  //         `fused_qknorm_rope_cache_bf16` to slash global memory traffic & launch count!
  (void)batch;
  (void)kv_pool;
  (void)scratch_arena;
  (void)logits_out;
  (void)stream;
  INFERSYS_TODO("Lab2.3", "Implement Qwen3Model::forward_batch()");
}

}  // namespace infersys
