#include "models/qwen3_config.h"

#include <filesystem>
#include <fstream>
#include <sstream>

#include "core/mini_json.h"
#include "core/status.h"

namespace infersys {

namespace fs = std::filesystem;

Qwen3Config Qwen3Config::from_json_file(const std::string& path_str) {
  fs::path p(path_str);
  if (fs::is_directory(p)) {
    p = p / "config.json";
  }
  std::ifstream ifs(p, std::ios::binary);
  INFERSYS_CHECK(ifs.is_open(), "Failed to open config.json: " << p.string());
  std::ostringstream oss;
  oss << ifs.rdbuf();

  JsonValue root = parse_json(oss.str());
  Qwen3Config cfg;

  if (root.contains("vocab_size")) cfg.vocab_size = root.at("vocab_size").as_int();
  if (root.contains("hidden_size")) cfg.hidden_size = root.at("hidden_size").as_int();
  if (root.contains("intermediate_size")) {
    cfg.intermediate_size = root.at("intermediate_size").as_int();
  }
  if (root.contains("num_hidden_layers")) {
    cfg.num_hidden_layers = root.at("num_hidden_layers").as_int();
  }
  if (root.contains("num_attention_heads")) {
    cfg.num_attention_heads = root.at("num_attention_heads").as_int();
  }
  if (root.contains("num_key_value_heads")) {
    cfg.num_key_value_heads = root.at("num_key_value_heads").as_int();
  }
  if (root.contains("head_dim")) {
    cfg.head_dim = root.at("head_dim").as_int();
  } else {
    cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
  }
  if (root.contains("max_position_embeddings")) {
    cfg.max_position_embeddings = root.at("max_position_embeddings").as_int();
  }
  if (root.contains("rms_norm_eps")) {
    cfg.rms_norm_eps = static_cast<float>(root.at("rms_norm_eps").as_double());
  }
  if (root.contains("rope_theta")) {
    cfg.rope_theta = static_cast<float>(root.at("rope_theta").as_double());
  }
  if (root.contains("use_qk_norm")) {
    cfg.use_qk_norm = root.at("use_qk_norm").as_bool();
  }
  if (root.contains("tie_word_embeddings")) {
    cfg.tie_word_embeddings = root.at("tie_word_embeddings").as_bool();
  }
  if (root.contains("eos_token_id")) {
    const auto& eos = root.at("eos_token_id");
    if (eos.is_int()) {
      cfg.eos_token_id = static_cast<int32_t>(eos.as_int());
    } else if (eos.is_array() && !eos.as_array().empty()) {
      cfg.eos_token_id = static_cast<int32_t>(eos.as_array()[0].as_int());
    }
  }
  return cfg;
}

}  // namespace infersys
