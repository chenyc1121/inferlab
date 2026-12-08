#include "models/qwen4_config.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "core/mini_json.h"
#include "core/status.h"

namespace infersys {

namespace fs = std::filesystem;

bool Qwen4Config::is_linear_layer(int64_t layer_idx) const {
  if (layer_idx >= 0 && static_cast<size_t>(layer_idx) < layer_types.size()) {
    return layer_types[static_cast<size_t>(layer_idx)] == "linear_attention";
  }
  return ((layer_idx + 1) % 4) != 0;
}

bool Qwen4Config::has_ple(int64_t layer_idx) const {
  return std::find(ple_layer_ids.begin(), ple_layer_ids.end(), layer_idx + 1) !=
         ple_layer_ids.end();
}

int64_t Qwen4Config::num_linear_layers() const {
  int64_t count = 0;
  for (int64_t l = 0; l < num_hidden_layers; ++l) {
    if (is_linear_layer(l)) ++count;
  }
  return count;
}

int64_t Qwen4Config::num_sparse_attn_layers() const {
  return num_hidden_layers - num_linear_layers();
}

Qwen4Config Qwen4Config::from_json_file(const std::string& path_str) {
  fs::path p(path_str);
  if (fs::is_directory(p)) {
    p = p / "config.json";
  }
  std::ifstream ifs(p, std::ios::binary);
  INFERSYS_CHECK(ifs.is_open(), "Failed to open Qwen4 config.json: " << p.string());
  std::ostringstream oss;
  oss << ifs.rdbuf();

  JsonValue doc = parse_json(oss.str());
  const JsonValue& tc = doc.contains("text_config") ? doc.at("text_config") : doc;

  Qwen4Config cfg;
  if (tc.contains("vocab_size")) cfg.vocab_size = tc.at("vocab_size").as_int();
  if (tc.contains("hidden_size")) cfg.hidden_size = tc.at("hidden_size").as_int();
  if (tc.contains("num_hidden_layers")) {
    cfg.num_hidden_layers = tc.at("num_hidden_layers").as_int();
  }
  if (tc.contains("rms_norm_eps")) {
    cfg.rms_norm_eps = static_cast<float>(tc.at("rms_norm_eps").as_double());
  }
  if (tc.contains("bos_token_id") && tc.at("bos_token_id").is_int()) {
    cfg.bos_token_id = static_cast<int32_t>(tc.at("bos_token_id").as_int());
  }
  if (tc.contains("eos_token_id")) {
    const auto& eos = tc.at("eos_token_id");
    if (eos.is_int()) {
      cfg.eos_token_id = static_cast<int32_t>(eos.as_int());
    } else if (eos.is_array() && !eos.as_array().empty()) {
      cfg.eos_token_id = static_cast<int32_t>(eos.as_array()[0].as_int());
    }
  }
  if (tc.contains("tie_word_embeddings")) {
    cfg.tie_word_embeddings = tc.at("tie_word_embeddings").as_bool();
  }
  if (tc.contains("hc_count")) cfg.hc_count = tc.at("hc_count").as_int();
  if (tc.contains("hc_lowrank")) cfg.hc_lowrank = tc.at("hc_lowrank").as_int();

  if (tc.contains("layer_types") && tc.at("layer_types").is_array()) {
    cfg.layer_types.clear();
    for (const auto& item : tc.at("layer_types").as_array()) {
      std::string lt = item.as_string();
      if (lt == "full_attention") lt = "indexed_attention";
      cfg.layer_types.push_back(std::move(lt));
    }
  } else {
    cfg.layer_types.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int64_t i = 0; i < cfg.num_hidden_layers; ++i) {
      cfg.layer_types[static_cast<size_t>(i)] =
          (((i + 1) % 4) == 0) ? "indexed_attention" : "linear_attention";
    }
  }

  if (tc.contains("linear_num_key_heads")) {
    cfg.linear_num_key_heads = tc.at("linear_num_key_heads").as_int();
  }
  if (tc.contains("linear_key_head_dim")) {
    cfg.linear_key_head_dim = tc.at("linear_key_head_dim").as_int();
  }
  if (tc.contains("linear_num_value_heads")) {
    cfg.linear_num_value_heads = tc.at("linear_num_value_heads").as_int();
  }
  if (tc.contains("linear_value_head_dim")) {
    cfg.linear_value_head_dim = tc.at("linear_value_head_dim").as_int();
  }
  if (tc.contains("linear_conv_kernel_dim")) {
    cfg.linear_conv_kernel_dim = tc.at("linear_conv_kernel_dim").as_int();
  }

  if (tc.contains("num_attention_heads")) {
    cfg.num_attention_heads = tc.at("num_attention_heads").as_int();
  }
  if (tc.contains("num_key_value_heads")) {
    cfg.num_key_value_heads = tc.at("num_key_value_heads").as_int();
  }
  if (tc.contains("head_dim")) cfg.head_dim = tc.at("head_dim").as_int();
  if (tc.contains("partial_rotary_factor")) {
    cfg.partial_rotary_factor =
        static_cast<float>(tc.at("partial_rotary_factor").as_double());
  }
  if (tc.contains("rope_parameters") && tc.at("rope_parameters").is_object()) {
    const auto& rp = tc.at("rope_parameters");
    if (rp.contains("rope_theta")) {
      cfg.rope_theta = static_cast<float>(rp.at("rope_theta").as_double());
    }
    if (rp.contains("partial_rotary_factor")) {
      cfg.partial_rotary_factor =
          static_cast<float>(rp.at("partial_rotary_factor").as_double());
    }
  } else if (tc.contains("rope_theta")) {
    cfg.rope_theta = static_cast<float>(tc.at("rope_theta").as_double());
  }
  if (tc.contains("output_gate_type") && tc.at("output_gate_type").is_string()) {
    cfg.output_gate_type = tc.at("output_gate_type").as_string();
  }

  if (tc.contains("indexer_n_heads")) cfg.indexer_n_heads = tc.at("indexer_n_heads").as_int();
  if (tc.contains("indexer_kv_heads")) cfg.indexer_kv_heads = tc.at("indexer_kv_heads").as_int();
  if (tc.contains("indexer_head_dim")) cfg.indexer_head_dim = tc.at("indexer_head_dim").as_int();
  if (tc.contains("indexer_compress_ratio")) {
    cfg.indexer_compress_ratio = tc.at("indexer_compress_ratio").as_int();
  }
  if (tc.contains("indexer_budget")) cfg.indexer_budget = tc.at("indexer_budget").as_int();

  if (tc.contains("num_experts")) cfg.num_experts = tc.at("num_experts").as_int();
  if (tc.contains("num_experts_per_tok")) {
    cfg.num_experts_per_tok = tc.at("num_experts_per_tok").as_int();
  }
  if (tc.contains("moe_intermediate_size")) {
    cfg.moe_intermediate_size = tc.at("moe_intermediate_size").as_int();
  }
  if (tc.contains("shared_expert_intermediate_size")) {
    cfg.shared_expert_intermediate_size = tc.at("shared_expert_intermediate_size").as_int();
  }
  if (tc.contains("norm_topk_prob")) cfg.norm_topk_prob = tc.at("norm_topk_prob").as_bool();

  if (tc.contains("ple_layer_ids")) {
    cfg.ple_layer_ids.clear();
    if (tc.at("ple_layer_ids").is_array()) {
      for (const auto& x : tc.at("ple_layer_ids").as_array()) {
        cfg.ple_layer_ids.push_back(x.as_int());
      }
    }
  }
  if (tc.contains("ple_embed_dim")) cfg.ple_embed_dim = tc.at("ple_embed_dim").as_int();
  if (tc.contains("ple_conv_kernel_size")) {
    cfg.ple_conv_kernel_size = tc.at("ple_conv_kernel_size").as_int();
  }
  if (tc.contains("ngram_size")) cfg.ngram_size = tc.at("ngram_size").as_int();
  if (tc.contains("heads_per_ngram")) cfg.heads_per_ngram = tc.at("heads_per_ngram").as_int();
  if (tc.contains("ngram_vocab_size_base")) {
    cfg.ngram_vocab_size_base = tc.at("ngram_vocab_size_base").as_int();
  }
  if (tc.contains("make_ngram_vocab_size_divisible_by")) {
    cfg.make_ngram_vocab_size_divisible_by =
        tc.at("make_ngram_vocab_size_divisible_by").as_int();
  }
  if (tc.contains("split_ngram_parts")) {
    cfg.split_ngram_parts = tc.at("split_ngram_parts").as_int();
  }
  if (tc.contains("seed")) cfg.seed = tc.at("seed").as_int();
  if (tc.contains("mtp_num_hidden_layers") && tc.at("mtp_num_hidden_layers").is_int()) {
    cfg.mtp_num_hidden_layers = tc.at("mtp_num_hidden_layers").as_int();
  }

  return cfg;
}

}  // namespace infersys
