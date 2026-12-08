#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace infersys {

// Authentic configuration for Qwen4 Hybrid-MoE text backbone
// (defaults match Qwen/Qwen4-35B-A3B text_config).
struct Qwen4Config {
  int64_t vocab_size = 248320;
  int64_t hidden_size = 2048;
  int64_t num_hidden_layers = 40;
  float rms_norm_eps = 1e-6f;
  int32_t bos_token_id = 248044;
  int32_t eos_token_id = 248044;
  bool tie_word_embeddings = false;

  // Multi-stream Hyper-Connections (Qwen4MoeTextGatedResidual)
  int64_t hc_count = 4;
  int64_t hc_lowrank = 256;

  // Hybrid 3:1 layer schedule ("linear_attention" vs "indexed_attention" / "full_attention")
  std::vector<std::string> layer_types;

  // Gated DeltaNet (30 layers in Qwen4-35B-A3B)
  int64_t linear_num_key_heads = 16;
  int64_t linear_key_head_dim = 128;
  int64_t linear_num_value_heads = 32;
  int64_t linear_value_head_dim = 128;
  int64_t linear_conv_kernel_dim = 4;

  // Qwen Sparse Attention + Block Indexer (10 layers in Qwen4-35B-A3B)
  int64_t num_attention_heads = 16;
  int64_t num_key_value_heads = 2;
  int64_t head_dim = 256;
  float partial_rotary_factor = 0.25f;
  float rope_theta = 10000000.0f;
  std::string output_gate_type = "sigmoid";

  int64_t indexer_n_heads = 4;
  int64_t indexer_kv_heads = 1;
  int64_t indexer_head_dim = 128;
  int64_t indexer_compress_ratio = 4;
  int64_t indexer_budget = 2048;

  // Fine-Grained 256-Expert MoE + Gated Shared Expert
  int64_t num_experts = 256;
  int64_t num_experts_per_tok = 8;
  int64_t moe_intermediate_size = 512;
  int64_t shared_expert_intermediate_size = 512;
  bool norm_topk_prob = true;

  // Per-Layer N-gram Embedding (PLE / Engram Table, 1-indexed in config.json: [2] -> layer 1)
  std::vector<int64_t> ple_layer_ids = {2};
  int64_t ple_embed_dim = 2048;
  int64_t ple_conv_kernel_size = 4;
  int64_t ngram_size = 3;
  int64_t heads_per_ngram = 8;
  int64_t ngram_vocab_size_base = 10000000;
  int64_t make_ngram_vocab_size_divisible_by = 512;
  int64_t split_ngram_parts = 128;
  int64_t seed = 1234;

  // Multi-Token Prediction (MTP) Speculative Head
  int64_t mtp_num_hidden_layers = 1;

  // --- Derived dimensions ---
  int64_t hc_hidden_size() const { return hc_count * hidden_size; }
  int64_t linear_key_dim() const { return linear_num_key_heads * linear_key_head_dim; }
  int64_t linear_value_dim() const { return linear_num_value_heads * linear_value_head_dim; }
  int64_t linear_conv_dim() const { return 2 * linear_key_dim() + linear_value_dim(); }
  int64_t rotary_dim() const {
    return static_cast<int64_t>(static_cast<float>(head_dim) * partial_rotary_factor);
  }
  int64_t indexer_group_budget() const { return indexer_budget / indexer_compress_ratio; }
  int64_t ngram_heads() const { return (ngram_size - 1) * heads_per_ngram; }

  bool is_linear_layer(int64_t layer_idx) const;
  bool has_ple(int64_t layer_idx) const;
  int64_t num_linear_layers() const;
  int64_t num_sparse_attn_layers() const;

  // Parse from either multimodal Qwen4 config.json (reading `text_config`)
  // or standalone Qwen4MoeTextConfig JSON.
  static Qwen4Config from_json_file(const std::string& path);
};

}  // namespace infersys
