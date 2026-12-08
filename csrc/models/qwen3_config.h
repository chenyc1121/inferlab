#pragma once

#include <cstdint>
#include <string>

namespace infersys {

// Configuration for Qwen3 Dense models (default values match Qwen/Qwen3-8B).
struct Qwen3Config {
  int64_t vocab_size = 151936;
  int64_t hidden_size = 4096;
  int64_t intermediate_size = 12288;
  int64_t num_hidden_layers = 36;
  int64_t num_attention_heads = 32;
  int64_t num_key_value_heads = 8;
  int64_t head_dim = 128;
  int64_t max_position_embeddings = 32768;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 1000000.0f;
  bool use_qk_norm = true;
  bool tie_word_embeddings = false;
  int32_t eos_token_id = 151645;

  int64_t q_dim() const { return num_attention_heads * head_dim; }
  int64_t kv_dim() const { return num_key_value_heads * head_dim; }
  int64_t num_kv_groups() const { return num_attention_heads / num_key_value_heads; }

  // Parse from a HuggingFace config.json file or directory containing config.json.
  static Qwen3Config from_json_file(const std::string& path);
};

}  // namespace infersys
