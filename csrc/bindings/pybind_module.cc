#include <cuda_runtime.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <memory>
#include <vector>

#include "core/allocator.h"
#include "core/cuda_check.h"
#include "core/dtype.h"
#include "core/safetensors.h"
#include "core/status.h"
#include "core/tensor.h"
#include "engine/cuda_graph_runner.h"
#include "engine/engram_prefetcher.h"
#include "engine/forward_batch.h"
#include "engine/llm_engine.h"
#include "engine/mtp_speculative_runner.h"
#include "kernels/attention_naive.h"
#include "kernels/elementwise.h"
#include "kernels/fused_ops.h"
#include "kernels/gemm.h"
#include "kernels/moe_kernels.h"
#include "kernels/paged_attention.h"
#include "kernels/ple_kernels.h"
#include "kernels/qwen4_attention.h"
#include "kernels/sampling.h"
#include "kernels/w8a8_kernels.h"
#include "models/qwen3.h"
#include "models/qwen3_config.h"
#include "models/qwen4.h"
#include "models/qwen4_config.h"
#include "quant/linear_op.h"
#include "quant/w8a8_linear.h"
#include "scheduler/scheduler.h"
#include "state/paged_kv_pool.h"
#include "state/radix_cache.h"
#include "state/recurrent_state_pool.h"
#include "state/state_manager.h"

namespace nb = nanobind;
using namespace infersys;

NB_MODULE(_infersys, m) {
  m.doc() = "InferSys C++20/CUDA core bindings (Stage 1 Labs 0-5 & Stage 2 Labs 6-9)";

  nb::register_exception_translator([](const std::exception_ptr& p, void*) {
    try {
      std::rethrow_exception(p);
    } catch (const infersys::NotImplementedError& e) {
      PyErr_SetString(PyExc_NotImplementedError, e.what());
    }
  });

  // ==========================================================================
  // Lab 0: Core Types, Tensor, Allocators, Safetensors & cuBLASLt BF16 GEMM
  // ==========================================================================
  nb::enum_<DType>(m, "DType")
      .value("BF16", DType::BF16)
      .value("FP16", DType::FP16)
      .value("FP32", DType::FP32)
      .value("INT8", DType::INT8)
      .value("INT32", DType::INT32)
      .value("INT64", DType::INT64);

  nb::enum_<DeviceType>(m, "DeviceType")
      .value("CPU", DeviceType::CPU)
      .value("CUDA", DeviceType::CUDA);

  m.def("dtype_size", &dtype_size, nb::arg("dtype"));
  m.def("dtype_name", &dtype_name, nb::arg("dtype"));
  m.def("cuda_synchronize", []() { CUDA_CHECK(cudaDeviceSynchronize()); });

  nb::class_<Tensor>(m, "Tensor")
      .def(nb::init<>())
      .def_prop_ro("shape", &Tensor::shape)
      .def_prop_ro("strides", &Tensor::strides)
      .def_prop_ro("ndim", &Tensor::ndim)
      .def_prop_ro("dtype", &Tensor::dtype)
      .def_prop_ro("device", &Tensor::device)
      .def_prop_ro("is_cuda", &Tensor::is_cuda)
      .def_prop_ro("is_cpu", &Tensor::is_cpu)
      .def_prop_ro("byte_offset", &Tensor::byte_offset)
      .def_prop_ro("data_ptr",
                   [](const Tensor& self) {
                     return reinterpret_cast<uintptr_t>(self.data_ptr());
                   })
      .def("dim", &Tensor::dim, nb::arg("axis"))
      .def("numel", &Tensor::numel)
      .def("nbytes", &Tensor::nbytes)
      .def("is_contiguous", &Tensor::is_contiguous)
      .def("view", &Tensor::view, nb::arg("new_shape"))
      .def("slice", &Tensor::slice, nb::arg("start"), nb::arg("end"))
      .def(
          "copy_from_bytes",
          [](Tensor& self, nb::bytes data) {
            self.copy_from_host(data.c_str(), data.size(), nullptr);
          },
          nb::arg("data"))
      .def("to_bytes",
           [](const Tensor& self) {
             size_t n = self.nbytes();
             std::vector<char> buf(n);
             if (n > 0) {
               self.copy_to_host(buf.data(), n, nullptr);
             }
             return nb::bytes(buf.data(), buf.size());
           })
      .def(
          "copy_from_device_ptr",
          [](Tensor& self, uintptr_t src_ptr, size_t nbytes) {
            self.copy_from_device_ptr(
                reinterpret_cast<const void*>(src_ptr), nbytes, nullptr);
          },
          nb::arg("src_ptr"),
          nb::arg("nbytes"))
      .def("__repr__", &Tensor::debug_string);

  nb::class_<CudaArenaAllocator>(m, "CudaArenaAllocator")
      .def(nb::init<size_t, int>(),
           nb::arg("capacity_bytes"),
           nb::arg("device_id") = 0)
      .def("mark", &CudaArenaAllocator::mark)
      .def("rewind", &CudaArenaAllocator::rewind, nb::arg("saved_offset"))
      .def("reset", &CudaArenaAllocator::reset)
      .def("allocate_tensor",
           &CudaArenaAllocator::allocate_tensor,
           nb::arg("shape"),
           nb::arg("dtype"),
           nb::arg("alignment") = CudaArenaAllocator::kDefaultAlignment,
           nb::keep_alive<0, 1>())
      .def_prop_ro("capacity", &CudaArenaAllocator::capacity)
      .def_prop_ro("used", &CudaArenaAllocator::used)
      .def_prop_ro("remaining", &CudaArenaAllocator::remaining)
      .def_prop_ro("peak_used", &CudaArenaAllocator::peak_used)
      .def_prop_ro("device_id", &CudaArenaAllocator::device_id);

  nb::class_<PinnedHostAllocator>(m, "PinnedHostAllocator")
      .def(nb::init<>())
      .def("allocate_tensor",
           &PinnedHostAllocator::allocate_tensor,
           nb::arg("shape"),
           nb::arg("dtype"))
      .def_prop_ro("active_bytes", &PinnedHostAllocator::active_bytes);

  nb::class_<TensorMeta>(m, "TensorMeta")
      .def_ro("name", &TensorMeta::name)
      .def_ro("dtype", &TensorMeta::dtype)
      .def_ro("shape", &TensorMeta::shape)
      .def_ro("data_offset_begin", &TensorMeta::data_offset_begin)
      .def_ro("data_offset_end", &TensorMeta::data_offset_end)
      .def_prop_ro("nbytes", &TensorMeta::nbytes);

  nb::class_<SafetensorsArchive>(m, "SafetensorsArchive")
      .def(nb::init<const std::string&>(), nb::arg("path"))
      .def("has_tensor", &SafetensorsArchive::has_tensor, nb::arg("name"))
      .def("meta",
           &SafetensorsArchive::meta,
           nb::arg("name"),
           nb::rv_policy::reference_internal)
      .def("tensor_names", &SafetensorsArchive::tensor_names)
      .def_prop_ro("shard_count", &SafetensorsArchive::shard_count)
      .def_prop_ro("total_weight_bytes", &SafetensorsArchive::total_weight_bytes)
      .def(
          "load_tensor_to_cuda",
          [](const SafetensorsArchive& self,
             const std::string& name,
             CudaArenaAllocator& arena) {
            Tensor t = self.load_tensor_to_cuda(name, arena, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            return t;
          },
          nb::arg("name"),
          nb::arg("arena"),
          nb::keep_alive<0, 3>())
      .def(
          "load_all_to_cuda",
          [](const SafetensorsArchive& self, nb::handle arena_obj) {
            auto& arena = nb::cast<CudaArenaAllocator&>(arena_obj);
            auto loaded = self.load_all_to_cuda(arena, nullptr);
            nb::dict result;
            for (auto& [k, t] : loaded) {
              nb::object py_t = nb::cast(std::move(t));
              nb::keep_alive_obj(py_t, arena_obj);
              result[nb::cast(k)] = std::move(py_t);
            }
            return result;
          },
          nb::arg("arena"));

  nb::class_<CublasLtHandle>(m, "CublasLtHandle")
      .def(nb::init<size_t, int>(),
           nb::arg("workspace_bytes") = CublasLtHandle::kDefaultWorkspaceBytes,
           nb::arg("device_id") = 0);

  m.def(
      "cublaslt_bf16_gemm",
      [](const CublasLtHandle& handle,
         const Tensor& A,
         const Tensor& B,
         Tensor& C,
         bool trans_b) {
        cublaslt_bf16_gemm(handle, A, B, C, trans_b, nullptr);
      },
      nb::arg("handle"),
      nb::arg("A"),
      nb::arg("B"),
      nb::arg("C"),
      nb::arg("trans_b") = false);

  // ==========================================================================
  // Lab 1: Qwen3 Config, Baseline Ops, NaiveKVCache & Qwen3Model
  // ==========================================================================
  m.def(
      "embedding_lookup_bf16",
      [](const Tensor& ids, const Tensor& w, Tensor& out) {
        embedding_lookup_bf16(ids, w, out, nullptr);
      },
      nb::arg("token_ids"),
      nb::arg("weight"),
      nb::arg("out"));

  m.def(
      "rmsnorm_bf16",
      [](const Tensor& x, const Tensor& w, Tensor& out, float eps) {
        rmsnorm_bf16(x, w, out, eps, nullptr);
      },
      nb::arg("x"),
      nb::arg("weight"),
      nb::arg("out"),
      nb::arg("eps") = 1e-6f);

  m.def(
      "rope_inplace_bf16",
      [](Tensor& q, Tensor& k, const Tensor& pos, float rope_theta) {
        rope_inplace_bf16(q, k, pos, rope_theta, nullptr);
      },
      nb::arg("q"),
      nb::arg("k"),
      nb::arg("positions"),
      nb::arg("rope_theta") = 1000000.0f);

  m.def(
      "swiglu_bf16",
      [](const Tensor& gate, const Tensor& up, Tensor& out) {
        swiglu_bf16(gate, up, out, nullptr);
      },
      nb::arg("gate"),
      nb::arg("up"),
      nb::arg("out"));

  m.def(
      "residual_add_inplace_bf16",
      [](Tensor& x, const Tensor& res) {
        residual_add_inplace_bf16(x, res, nullptr);
      },
      nb::arg("x"),
      nb::arg("residual"));

  m.def(
      "argmax_sample_bf16",
      [](const Tensor& logits, Tensor& out_ids) {
        argmax_sample_bf16(logits, out_ids, nullptr);
      },
      nb::arg("logits"),
      nb::arg("out_token_ids"));

  nb::class_<NaiveKVCache>(m, "NaiveKVCache")
      .def_static("allocate",
                  &NaiveKVCache::allocate,
                  nb::arg("num_layers"),
                  nb::arg("max_seq_len"),
                  nb::arg("num_kv_heads"),
                  nb::arg("head_dim"),
                  nb::arg("arena"),
                  nb::keep_alive<0, 5>())
      .def("reset", &NaiveKVCache::reset)
      .def_rw("current_len", &NaiveKVCache::current_len);

  nb::class_<Qwen3Config>(m, "Qwen3Config")
      .def(nb::init<>())
      .def_static("from_json_file", &Qwen3Config::from_json_file, nb::arg("path"))
      .def_rw("vocab_size", &Qwen3Config::vocab_size)
      .def_rw("hidden_size", &Qwen3Config::hidden_size)
      .def_rw("intermediate_size", &Qwen3Config::intermediate_size)
      .def_rw("num_hidden_layers", &Qwen3Config::num_hidden_layers)
      .def_rw("num_attention_heads", &Qwen3Config::num_attention_heads)
      .def_rw("num_key_value_heads", &Qwen3Config::num_key_value_heads)
      .def_rw("head_dim", &Qwen3Config::head_dim)
      .def_rw("max_position_embeddings", &Qwen3Config::max_position_embeddings)
      .def_rw("rms_norm_eps", &Qwen3Config::rms_norm_eps)
      .def_rw("rope_theta", &Qwen3Config::rope_theta)
      .def_rw("use_qk_norm", &Qwen3Config::use_qk_norm)
      .def_rw("tie_word_embeddings", &Qwen3Config::tie_word_embeddings)
      .def_rw("eos_token_id", &Qwen3Config::eos_token_id);

  nb::class_<Qwen3Weights>(m, "Qwen3Weights")
      .def_static(
          "load_from_archive",
          [](const Qwen3Config& cfg,
             const SafetensorsArchive& archive,
             const CublasLtHandle& cublas,
             CudaArenaAllocator& weight_arena) {
            return Qwen3Weights::load_from_archive(
                cfg, archive, cublas, weight_arena, nullptr);
          },
          nb::arg("config"),
          nb::arg("archive"),
          nb::arg("cublas"),
          nb::arg("weight_arena"),
          nb::keep_alive<0, 3>(),
          nb::keep_alive<0, 4>())
      .def("total_linear_weight_bytes", &Qwen3Weights::total_linear_weight_bytes);

  nb::class_<Qwen3Model>(m, "Qwen3Model")
      .def(
          "__init__",
          [](Qwen3Model* self,
             const Qwen3Config& cfg,
             const Qwen3Weights& weights,
             const CublasLtHandle& cublas) {
            new (self) Qwen3Model(cfg, weights, &cublas);
          },
          nb::arg("config"),
          nb::arg("weights"),
          nb::arg("cublas"),
          nb::keep_alive<1, 3>(),
          nb::keep_alive<1, 4>())
      .def_prop_ro("config", &Qwen3Model::config)
      .def("set_use_fused_kernels",
           &Qwen3Model::set_use_fused_kernels,
           nb::arg("enabled"))
      .def_prop_ro("use_fused_kernels", &Qwen3Model::use_fused_kernels)
      .def(
          "forward_naive",
          [](const Qwen3Model& self,
             const Tensor& token_ids,
             int64_t start_pos,
             NaiveKVCache& kv_cache,
             CudaArenaAllocator& scratch,
             Tensor& logits_out,
             bool last_token_only) {
            self.forward_naive(
                token_ids, start_pos, kv_cache, scratch, logits_out, last_token_only, nullptr);
          },
          nb::arg("token_ids"),
          nb::arg("start_pos"),
          nb::arg("kv_cache"),
          nb::arg("scratch_arena"),
          nb::arg("logits_out"),
          nb::arg("last_token_only") = true)
      .def(
          "forward_batch",
          [](const Qwen3Model& self,
             const ForwardBatch& batch,
             PagedKVPool& kv_pool,
             CudaArenaAllocator& scratch,
             Tensor& logits_out) {
            self.forward_batch(batch, kv_pool, scratch, logits_out, nullptr);
          },
          nb::arg("batch"),
          nb::arg("kv_pool"),
          nb::arg("scratch_arena"),
          nb::arg("logits_out"));

  // ==========================================================================
  // Lab 2: PagedKVPool, ForwardBatch, HybridStateManager & PagedAttention
  // ==========================================================================
  nb::class_<PagedKVPool>(m, "PagedKVPool")
      .def(nb::init<int64_t, int64_t, int64_t, int64_t, int64_t, CudaArenaAllocator&>(),
           nb::arg("num_layers"),
           nb::arg("num_blocks"),
           nb::arg("block_size"),
           nb::arg("num_kv_heads"),
           nb::arg("head_dim"),
           nb::arg("arena"),
           nb::keep_alive<1, 7>())
      .def("has_sequence", &PagedKVPool::has_sequence, nb::arg("seq_id"))
      .def("blocks_needed_for",
           &PagedKVPool::blocks_needed_for,
           nb::arg("seq_id"),
           nb::arg("num_new_tokens"))
      .def("can_allocate",
           &PagedKVPool::can_allocate,
           nb::arg("seq_id"),
           nb::arg("num_new_tokens"))
      .def("allocate_sequence",
           &PagedKVPool::allocate_sequence,
           nb::arg("seq_id"),
           nb::arg("uncached_new_tokens"),
           nb::arg("shared_blocks") = std::vector<int32_t>{},
           nb::arg("cached_tokens") = 0)
      .def("append_tokens",
           &PagedKVPool::append_tokens,
           nb::arg("seq_id"),
           nb::arg("num_new_tokens"))
      .def("truncate_sequence",
           &PagedKVPool::truncate_sequence,
           nb::arg("seq_id"),
           nb::arg("new_num_tokens"))
      .def("get_slot_mapping",
           &PagedKVPool::get_slot_mapping,
           nb::arg("seq_id"),
           nb::arg("start_pos"),
           nb::arg("num_tokens"))
      .def("free_sequence", &PagedKVPool::free_sequence, nb::arg("seq_id"))
      .def("seq_len", &PagedKVPool::seq_len, nb::arg("seq_id"))
      .def("block_table", &PagedKVPool::block_table, nb::arg("seq_id"))
      .def_prop_ro("num_free_blocks", &PagedKVPool::num_free_blocks)
      .def_prop_ro("num_blocks", &PagedKVPool::num_blocks)
      .def_prop_ro("block_size", &PagedKVPool::block_size);

  nb::class_<SequenceStepInput>(m, "SequenceStepInput")
      .def(nb::init<int64_t, int64_t, std::vector<int32_t>>(),
           nb::arg("seq_id"),
           nb::arg("start_pos"),
           nb::arg("token_ids"))
      .def_rw("seq_id", &SequenceStepInput::seq_id)
      .def_rw("start_pos", &SequenceStepInput::start_pos)
      .def_rw("token_ids", &SequenceStepInput::token_ids);

  nb::class_<ForwardBatch>(m, "ForwardBatch")
      .def(nb::init<>())
      .def_rw("num_seqs", &ForwardBatch::num_seqs)
      .def_rw("total_tokens", &ForwardBatch::total_tokens)
      .def_rw("max_blocks_per_seq", &ForwardBatch::max_blocks_per_seq)
      .def_rw("is_decode_only", &ForwardBatch::is_decode_only)
      .def_rw("token_ids", &ForwardBatch::token_ids)
      .def_rw("positions", &ForwardBatch::positions)
      .def_rw("slot_mapping", &ForwardBatch::slot_mapping)
      .def_rw("cu_seqlens_q", &ForwardBatch::cu_seqlens_q)
      .def_rw("seq_lens", &ForwardBatch::seq_lens)
      .def_rw("block_tables", &ForwardBatch::block_tables)
      .def_rw("recurrent_slots", &ForwardBatch::recurrent_slots)
      .def_rw("engram_features", &ForwardBatch::engram_features);

  nb::class_<HybridStateManager>(m, "HybridStateManager")
      .def(nb::init<std::shared_ptr<PagedKVPool>>(), nb::arg("kv_pool"))
      .def("free_sequence", &HybridStateManager::free_sequence, nb::arg("seq_id"))
      .def(
          "build_forward_batch",
          [](const HybridStateManager& self,
             const std::vector<SequenceStepInput>& inputs,
             CudaArenaAllocator& meta_arena) {
            return self.build_forward_batch(inputs, meta_arena, nullptr);
          },
          nb::arg("seq_inputs"),
          nb::arg("meta_arena"),
          nb::keep_alive<0, 3>());

  m.def(
      "reshape_and_cache_kv_bf16",
      [](const Tensor& k,
         const Tensor& v,
         Tensor& k_pool,
         Tensor& v_pool,
         const Tensor& slots) {
        reshape_and_cache_kv_bf16(k, v, k_pool, v_pool, slots, nullptr);
      },
      nb::arg("k"),
      nb::arg("v"),
      nb::arg("k_pool"),
      nb::arg("v_pool"),
      nb::arg("slot_mapping"));

  m.def(
      "paged_decode_attention_bf16",
      [](const Tensor& q,
         const Tensor& k_pool,
         const Tensor& v_pool,
         Tensor& out,
         const Tensor& bt,
         const Tensor& sl) {
        paged_decode_attention_bf16(q, k_pool, v_pool, out, bt, sl, nullptr);
      },
      nb::arg("q"),
      nb::arg("k_pool"),
      nb::arg("v_pool"),
      nb::arg("out"),
      nb::arg("block_tables"),
      nb::arg("seq_lens"));

  m.def(
      "paged_prefill_attention_bf16",
      [](const Tensor& q,
         const Tensor& k_pool,
         const Tensor& v_pool,
         Tensor& out,
         const Tensor& cu,
         const Tensor& bt,
         const Tensor& sl) {
        paged_prefill_attention_bf16(q, k_pool, v_pool, out, cu, bt, sl, nullptr);
      },
      nb::arg("q"),
      nb::arg("k_pool"),
      nb::arg("v_pool"),
      nb::arg("out"),
      nb::arg("cu_seqlens_q"),
      nb::arg("block_tables"),
      nb::arg("seq_lens"));

  // ==========================================================================
  // Lab 3: RadixPrefixCache, Scheduler & GIL-free LLMEngine
  // ==========================================================================
  nb::class_<PrefixMatchResult>(m, "PrefixMatchResult")
      .def_ro("matched_tokens", &PrefixMatchResult::matched_tokens)
      .def_ro("matched_blocks", &PrefixMatchResult::matched_blocks)
      .def_ro("recurrent_ckpt_id", &PrefixMatchResult::recurrent_ckpt_id);

  nb::class_<RadixPrefixCache>(m, "RadixPrefixCache")
      .def(nb::init<std::shared_ptr<PagedKVPool>>(), nb::arg("kv_pool"))
      .def("match_prefix", &RadixPrefixCache::match_prefix, nb::arg("prompt_tokens"))
      .def("insert_prefix",
           &RadixPrefixCache::insert_prefix,
           nb::arg("tokens"),
           nb::arg("block_ids"),
           nb::arg("recurrent_ckpt_id") = -1)
      .def("evict", &RadixPrefixCache::evict, nb::arg("num_blocks_needed"))
      .def_prop_ro("num_cached_blocks", &RadixPrefixCache::num_cached_blocks);

  nb::class_<SamplingParams>(m, "SamplingParams")
      .def(nb::init<>())
      .def_rw("max_new_tokens", &SamplingParams::max_new_tokens)
      .def_rw("eos_token_id", &SamplingParams::eos_token_id)
      .def_rw("ignore_eos", &SamplingParams::ignore_eos);

  nb::class_<SchedulerConfig>(m, "SchedulerConfig")
      .def(nb::init<>())
      .def_rw("max_num_seqs", &SchedulerConfig::max_num_seqs)
      .def_rw("max_num_batched_tokens", &SchedulerConfig::max_num_batched_tokens)
      .def_rw("enable_chunked_prefill", &SchedulerConfig::enable_chunked_prefill)
      .def_rw("enable_prefix_caching", &SchedulerConfig::enable_prefix_caching);

  nb::class_<TokenStreamChunk>(m, "TokenStreamChunk")
      .def_ro("token_ids", &TokenStreamChunk::token_ids)
      .def_ro("finished", &TokenStreamChunk::finished);

  nb::class_<LLMEngine>(m, "LLMEngine")
      .def(nb::init<std::shared_ptr<Qwen3Model>,
                    std::shared_ptr<PagedKVPool>,
                    SchedulerConfig,
                    size_t>(),
           nb::arg("model"),
           nb::arg("kv_pool"),
           nb::arg("sched_config") = SchedulerConfig{},
           nb::arg("scratch_capacity_bytes") = 256ULL * 1024 * 1024)
      .def("attach_cuda_graph_runner",
           &LLMEngine::attach_cuda_graph_runner,
           nb::arg("runner"))
      .def("submit_request",
           &LLMEngine::submit_request,
           nb::arg("prompt_tokens"),
           nb::arg("sampling") = SamplingParams{})
      .def("step", &LLMEngine::step, nb::call_guard<nb::gil_scoped_release>())
      .def("start_background_loop", &LLMEngine::start_background_loop)
      .def("stop_background_loop",
           &LLMEngine::stop_background_loop,
           nb::call_guard<nb::gil_scoped_release>())
      .def("poll_request", &LLMEngine::poll_request, nb::arg("seq_id"))
      .def("wait_request_next",
           &LLMEngine::wait_request_next,
           nb::arg("seq_id"),
           nb::call_guard<nb::gil_scoped_release>())
      .def_prop_ro("cached_prefix_blocks", [](LLMEngine& self) {
        return self.prefix_cache() ? self.prefix_cache()->num_cached_blocks() : 0;
      });

  // ==========================================================================
  // Lab 4: Fused Kernels & Bucketed CudaGraphRunner
  // ==========================================================================
  m.def(
      "fused_add_rmsnorm_bf16",
      [](const Tensor& h, Tensor& res, const Tensor& w, Tensor& out, float eps) {
        fused_add_rmsnorm_bf16(h, res, w, out, eps, nullptr);
      },
      nb::arg("hidden_states"),
      nb::arg("residual"),
      nb::arg("weight"),
      nb::arg("norm_out"),
      nb::arg("eps") = 1e-6f);

  m.def(
      "fused_qknorm_rope_cache_bf16",
      [](const Tensor& q,
         const Tensor& k,
         const Tensor& v,
         const Tensor& qnw,
         const Tensor& knw,
         const Tensor& pos,
         const Tensor& slots,
         Tensor& q_out,
         Tensor& kp,
         Tensor& vp,
         float eps,
         float rope_theta,
         bool use_qk_norm) {
        fused_qknorm_rope_cache_bf16(q,
                                     k,
                                     v,
                                     qnw,
                                     knw,
                                     pos,
                                     slots,
                                     q_out,
                                     kp,
                                     vp,
                                     eps,
                                     rope_theta,
                                     use_qk_norm,
                                     nullptr);
      },
      nb::arg("q"),
      nb::arg("k"),
      nb::arg("v"),
      nb::arg("q_norm_weight"),
      nb::arg("k_norm_weight"),
      nb::arg("positions"),
      nb::arg("slot_mapping"),
      nb::arg("q_out"),
      nb::arg("k_pool"),
      nb::arg("v_pool"),
      nb::arg("eps") = 1e-6f,
      nb::arg("rope_theta") = 1000000.0f,
      nb::arg("use_qk_norm") = true);

  nb::class_<CudaGraphRunner>(m, "CudaGraphRunner")
      .def(nb::init<std::shared_ptr<Qwen3Model>,
                    std::shared_ptr<PagedKVPool>,
                    int64_t,
                    int64_t,
                    size_t>(),
           nb::arg("model"),
           nb::arg("kv_pool"),
           nb::arg("max_batch_size") = 32,
           nb::arg("max_blocks_per_seq") = 256,
           nb::arg("graph_scratch_bytes") = 128ULL * 1024 * 1024)
      .def("capture",
           &CudaGraphRunner::capture,
           nb::arg("batch_buckets") = std::vector<int64_t>{1, 2, 4, 8, 16, 32})
      .def("can_replay", &CudaGraphRunner::can_replay, nb::arg("num_seqs"))
      .def("select_bucket", &CudaGraphRunner::select_bucket, nb::arg("num_seqs"))
      .def(
          "replay",
          [](CudaGraphRunner& self, const ForwardBatch& batch, Tensor& logits_out) {
            self.replay(batch, logits_out, nullptr);
          },
          nb::arg("batch"),
          nb::arg("logits_out"))
      .def_prop_ro("num_captured_graphs", &CudaGraphRunner::num_captured_graphs);

  // ==========================================================================
  // Lab 5: SM80 W8A8 INT8 Tensor Core Quantization Kernels
  // ==========================================================================
  m.def(
      "dynamic_per_token_quant_bf16_to_int8",
      [](const Tensor& x, Tensor& q, Tensor& s) {
        dynamic_per_token_quant_bf16_to_int8(x, q, s, nullptr);
      },
      nb::arg("x_bf16"),
      nb::arg("x_int8"),
      nb::arg("act_scale_fp32"));

  m.def(
      "cublaslt_int8_gemm",
      [](const CublasLtHandle& handle,
         const Tensor& a,
         const Tensor& b,
         Tensor& c) {
        cublaslt_int8_gemm(handle, a, b, c, nullptr);
      },
      nb::arg("handle"),
      nb::arg("a_int8_mk"),
      nb::arg("b_int8_nk"),
      nb::arg("c_int32_mn"));

  m.def(
      "dequant_int32_to_bf16",
      [](const Tensor& acc,
         const Tensor& act_s,
         const Tensor& w_s,
         Tensor& out) {
        dequant_int32_to_bf16(acc, act_s, w_s, out, nullptr);
      },
      nb::arg("acc_int32"),
      nb::arg("act_scale_fp32"),
      nb::arg("weight_scale_fp32"),
      nb::arg("out_bf16"));

  // ==========================================================================
  // Lab 6: Qwen4Config, RecurrentStatePool, QSAIndexerPool & Hybrid Attention
  // ==========================================================================
  nb::class_<Qwen4Config>(m, "Qwen4Config")
      .def(nb::init<>())
      .def_static("from_json_file", &Qwen4Config::from_json_file, nb::arg("path"))
      .def_rw("vocab_size", &Qwen4Config::vocab_size)
      .def_rw("hidden_size", &Qwen4Config::hidden_size)
      .def_rw("num_hidden_layers", &Qwen4Config::num_hidden_layers)
      .def_rw("rms_norm_eps", &Qwen4Config::rms_norm_eps)
      .def_rw("eos_token_id", &Qwen4Config::eos_token_id)
      .def_rw("hc_count", &Qwen4Config::hc_count)
      .def_rw("hc_lowrank", &Qwen4Config::hc_lowrank)
      .def_rw("linear_num_key_heads", &Qwen4Config::linear_num_key_heads)
      .def_rw("linear_key_head_dim", &Qwen4Config::linear_key_head_dim)
      .def_rw("linear_num_value_heads", &Qwen4Config::linear_num_value_heads)
      .def_rw("linear_value_head_dim", &Qwen4Config::linear_value_head_dim)
      .def_rw("linear_conv_kernel_dim", &Qwen4Config::linear_conv_kernel_dim)
      .def_rw("num_attention_heads", &Qwen4Config::num_attention_heads)
      .def_rw("num_key_value_heads", &Qwen4Config::num_key_value_heads)
      .def_rw("head_dim", &Qwen4Config::head_dim)
      .def_rw("partial_rotary_factor", &Qwen4Config::partial_rotary_factor)
      .def_rw("rope_theta", &Qwen4Config::rope_theta)
      .def_rw("indexer_n_heads", &Qwen4Config::indexer_n_heads)
      .def_rw("indexer_kv_heads", &Qwen4Config::indexer_kv_heads)
      .def_rw("indexer_head_dim", &Qwen4Config::indexer_head_dim)
      .def_rw("indexer_compress_ratio", &Qwen4Config::indexer_compress_ratio)
      .def_rw("indexer_budget", &Qwen4Config::indexer_budget)
      .def_rw("num_experts", &Qwen4Config::num_experts)
      .def_rw("num_experts_per_tok", &Qwen4Config::num_experts_per_tok)
      .def_rw("moe_intermediate_size", &Qwen4Config::moe_intermediate_size)
      .def_rw("shared_expert_intermediate_size",
              &Qwen4Config::shared_expert_intermediate_size)
      .def_rw("ple_embed_dim", &Qwen4Config::ple_embed_dim)
      .def_rw("ngram_size", &Qwen4Config::ngram_size)
      .def_rw("heads_per_ngram", &Qwen4Config::heads_per_ngram)
      .def_rw("split_ngram_parts", &Qwen4Config::split_ngram_parts)
      .def("num_linear_layers", &Qwen4Config::num_linear_layers)
      .def("num_sparse_attn_layers", &Qwen4Config::num_sparse_attn_layers)
      .def("linear_conv_dim", &Qwen4Config::linear_conv_dim)
      .def("rotary_dim", &Qwen4Config::rotary_dim)
      .def("is_linear_layer", &Qwen4Config::is_linear_layer, nb::arg("layer_idx"))
      .def("has_ple", &Qwen4Config::has_ple, nb::arg("layer_idx"));

  nb::class_<RecurrentStatePool>(m, "RecurrentStatePool")
      .def(nb::init<int64_t,
                    int64_t,
                    int64_t,
                    int64_t,
                    int64_t,
                    int64_t,
                    int64_t,
                    int64_t,
                    CudaArenaAllocator&>(),
           nb::arg("num_linear_layers"),
           nb::arg("max_slots"),
           nb::arg("max_snapshots"),
           nb::arg("conv_dim"),
           nb::arg("conv_state_len"),
           nb::arg("num_v_heads"),
           nb::arg("head_k_dim"),
           nb::arg("head_v_dim"),
           nb::arg("arena"),
           nb::keep_alive<1, 10>())
      .def("has_sequence", &RecurrentStatePool::has_sequence, nb::arg("seq_id"))
      .def("allocate_sequence",
           &RecurrentStatePool::allocate_sequence,
           nb::arg("seq_id"))
      .def("slot_for", &RecurrentStatePool::slot_for, nb::arg("seq_id"))
      .def("free_sequence", &RecurrentStatePool::free_sequence, nb::arg("seq_id"))
      .def("snapshot_sequence",
           &RecurrentStatePool::snapshot_sequence,
           nb::arg("seq_id"))
      .def("rollback_sequence",
           &RecurrentStatePool::rollback_sequence,
           nb::arg("seq_id"),
           nb::arg("snapshot_id"))
      .def("free_snapshot",
           &RecurrentStatePool::free_snapshot,
           nb::arg("snapshot_id"))
      .def_prop_ro("num_free_slots", &RecurrentStatePool::num_free_slots)
      .def_prop_ro("bytes_per_sequence", &RecurrentStatePool::bytes_per_sequence);

  nb::class_<QSAIndexerPool>(m, "QSAIndexerPool")
      .def(nb::init<int64_t, int64_t, int64_t, int64_t, int64_t, CudaArenaAllocator&>(),
           nb::arg("num_qsa_layers"),
           nb::arg("max_seqs"),
           nb::arg("max_groups_per_seq"),
           nb::arg("compress_ratio"),
           nb::arg("index_head_dim"),
           nb::arg("arena"),
           nb::keep_alive<1, 7>())
      .def("allocate_sequence", &QSAIndexerPool::allocate_sequence, nb::arg("seq_id"))
      .def("free_sequence", &QSAIndexerPool::free_sequence, nb::arg("seq_id"))
      .def("truncate_sequence",
           &QSAIndexerPool::truncate_sequence,
           nb::arg("seq_id"),
           nb::arg("new_seq_len"));

  m.def(
      "qwen4_rmsnorm_plus1_bf16",
      [](const Tensor& x, const Tensor& w, Tensor& out, int64_t group_size, float eps) {
        qwen4_rmsnorm_plus1_bf16(x, w, out, group_size, eps, nullptr);
      },
      nb::arg("x"),
      nb::arg("weight"),
      nb::arg("out"),
      nb::arg("group_size") = 0,
      nb::arg("eps") = 1e-6f);

  m.def(
      "qwen4_rmsnorm_gated_bf16",
      [](const Tensor& x,
         const Tensor& gate,
         const Tensor& w,
         Tensor& out,
         float eps,
         bool use_sigmoid) {
        qwen4_rmsnorm_gated_bf16(x, gate, w, out, eps, use_sigmoid, nullptr);
      },
      nb::arg("x"),
      nb::arg("gate"),
      nb::arg("weight"),
      nb::arg("out"),
      nb::arg("eps") = 1e-6f,
      nb::arg("use_sigmoid") = true);

  m.def(
      "qwen4_partial_rope_inplace_bf16",
      [](Tensor& x, const Tensor& pos, int64_t rotary_dim, float rope_theta) {
        qwen4_partial_rope_inplace_bf16(x, pos, rotary_dim, rope_theta, nullptr);
      },
      nb::arg("x"),
      nb::arg("positions"),
      nb::arg("rotary_dim"),
      nb::arg("rope_theta") = 10000000.0f);

  m.def(
      "gated_deltanet_causal_conv1d_silu_bf16",
      [](const Tensor& x_in,
         Tensor& conv_state,
         const Tensor& w,
         const Tensor& slots,
         Tensor& x_out) {
        gated_deltanet_causal_conv1d_silu_bf16(
            x_in, conv_state, w, slots, x_out, nullptr);
      },
      nb::arg("x_in"),
      nb::arg("conv_state"),
      nb::arg("weight"),
      nb::arg("slots"),
      nb::arg("x_out"));

  m.def(
      "gated_deltanet_recurrent_bf16",
      [](const Tensor& q,
         const Tensor& k,
         const Tensor& v,
         const Tensor& a_raw,
         const Tensor& b_raw,
         const Tensor& A_log,
         const Tensor& dt_bias,
         Tensor& ssm_state,
         const Tensor& slots,
         Tensor& out) {
        gated_deltanet_recurrent_bf16(
            q, k, v, a_raw, b_raw, A_log, dt_bias, ssm_state, slots, out, nullptr);
      },
      nb::arg("q"),
      nb::arg("k"),
      nb::arg("v"),
      nb::arg("a_raw"),
      nb::arg("b_raw"),
      nb::arg("A_log"),
      nb::arg("dt_bias"),
      nb::arg("ssm_state"),
      nb::arg("slots"),
      nb::arg("out"));

  m.def(
      "qsa_indexer_select_groups_bf16",
      [](const Tensor& q_idx,
         const Tensor& k_groups,
         const Tensor& comp,
         int64_t budget,
         Tensor& out) {
        qsa_indexer_select_groups_bf16(q_idx, k_groups, comp, budget, out, nullptr);
      },
      nb::arg("q_idx"),
      nb::arg("k_groups"),
      nb::arg("complete_groups"),
      nb::arg("group_budget"),
      nb::arg("out_topk_groups"));

  m.def(
      "qsa_sparse_decode_attention_bf16",
      [](const Tensor& q,
         const Tensor& gate,
         const Tensor& kp,
         const Tensor& vp,
         const Tensor& bt,
         const Tensor& sl,
         const Tensor& topk,
         int64_t gs,
         Tensor& out) {
        qsa_sparse_decode_attention_bf16(
            q, gate, kp, vp, bt, sl, topk, gs, out, nullptr);
      },
      nb::arg("q"),
      nb::arg("gate"),
      nb::arg("k_pool"),
      nb::arg("v_pool"),
      nb::arg("block_tables"),
      nb::arg("seq_lens"),
      nb::arg("topk_groups"),
      nb::arg("group_size"),
      nb::arg("out"));

  // ==========================================================================
  // Lab 7: Fine-Grained MoE, Hyper-Connections & Qwen4TextModel
  // ==========================================================================
  m.def(
      "moe_topk_softmax_router_bf16",
      [](const CublasLtHandle& cublas,
         const Tensor& hidden,
         const Tensor& rw,
         Tensor& idx,
         Tensor& w,
         int64_t top_k,
         bool norm_prob,
         CudaArenaAllocator& scratch) {
        moe_topk_softmax_router_bf16(
            cublas, hidden, rw, idx, w, top_k, norm_prob, scratch, nullptr);
      },
      nb::arg("cublas"),
      nb::arg("hidden"),
      nb::arg("router_weight"),
      nb::arg("topk_indices"),
      nb::arg("topk_weights"),
      nb::arg("top_k"),
      nb::arg("norm_topk_prob"),
      nb::arg("scratch"));

  m.def(
      "moe_build_expert_dispatch",
      [](const Tensor& idx, int64_t E, Tensor& pt, Tensor& pk, Tensor& off) {
        moe_build_expert_dispatch(idx, E, pt, pk, off, nullptr);
      },
      nb::arg("topk_indices"),
      nb::arg("num_experts"),
      nb::arg("permuted_token_ids"),
      nb::arg("permuted_k_slots"),
      nb::arg("expert_offsets"));

  m.def(
      "qwen4_hyper_mix_streams_bf16",
      [](const Tensor& normed, const Tensor& mix_logits, int64_t hc, Tensor& out) {
        qwen4_hyper_mix_streams_bf16(normed, mix_logits, hc, out, nullptr);
      },
      nb::arg("normed_hyper"),
      nb::arg("mix_up_logits"),
      nb::arg("hc_count"),
      nb::arg("mixed_out"));

  m.def(
      "qwen4_hyper_inject_inplace_bf16",
      [](Tensor& hyper, const Tensor& blk, const Tensor& inj, int64_t hc) {
        qwen4_hyper_inject_inplace_bf16(hyper, blk, inj, hc, nullptr);
      },
      nb::arg("hyper_inout"),
      nb::arg("block_out"),
      nb::arg("inject_logits"),
      nb::arg("hc_count"));

  nb::class_<Qwen4Weights>(m, "Qwen4Weights")
      .def_static(
          "load_from_archive",
          [](const Qwen4Config& cfg,
             const SafetensorsArchive& archive,
             const CublasLtHandle& cublas,
             CudaArenaAllocator& weight_arena) {
            return Qwen4Weights::load_from_archive(
                cfg, archive, cublas, weight_arena, nullptr);
          },
          nb::arg("config"),
          nb::arg("archive"),
          nb::arg("cublas"),
          nb::arg("weight_arena"),
          nb::keep_alive<0, 3>(),
          nb::keep_alive<0, 4>())
      .def("total_gpu_weight_bytes", &Qwen4Weights::total_gpu_weight_bytes);

  // ==========================================================================
  // Lab 8: Zero-VRAM Host mmap EngramPrefetcher & Dual-Stream PLE Injection
  // ==========================================================================
  nb::class_<EngramPrefetcher>(m, "EngramPrefetcher")
      .def(nb::init<const Qwen4Config&,
                    std::shared_ptr<SafetensorsArchive>,
                    int64_t,
                    int64_t,
                    CudaArenaAllocator&>(),
           nb::arg("config"),
           nb::arg("archive"),
           nb::arg("ple_layer_idx"),
           nb::arg("max_tokens_per_step"),
           nb::arg("device_arena"),
           nb::keep_alive<1, 6>())
      .def("init_sequence", &EngramPrefetcher::init_sequence, nb::arg("seq_id"))
      .def("free_sequence", &EngramPrefetcher::free_sequence, nb::arg("seq_id"))
      .def("compute_ngram_ids_and_advance",
           &EngramPrefetcher::compute_ngram_ids_and_advance,
           nb::arg("seq_id"),
           nb::arg("token_ids"))
      .def("enqueue_async_prefetch",
           &EngramPrefetcher::enqueue_async_prefetch,
           nb::arg("seq_ids"),
           nb::arg("seq_tokens"))
      .def(
          "wait_on_compute_stream",
          [](const EngramPrefetcher& self) {
            return self.wait_on_compute_stream(nullptr);
          })
      .def_prop_ro("host_mmap_table_bytes", &EngramPrefetcher::host_mmap_table_bytes)
      .def_prop_ro("gpu_staging_bytes", &EngramPrefetcher::gpu_staging_bytes)
      .def_prop_ro("total_table_rows", &EngramPrefetcher::total_table_rows)
      .def_prop_ro("num_shards", &EngramPrefetcher::num_shards);

  m.def(
      "qwen4_ple_gate_values_bf16",
      [](const Tensor& kn, const Tensor& qn, const Tensor& v, int64_t hc, Tensor& out) {
        qwen4_ple_gate_values_bf16(kn, qn, v, hc, out, nullptr);
      },
      nb::arg("key_normed"),
      nb::arg("query_normed"),
      nb::arg("value"),
      nb::arg("hc_count"),
      nb::arg("gated_out"));

  nb::class_<Qwen4TextModel>(m, "Qwen4TextModel")
      .def(
          "__init__",
          [](Qwen4TextModel* self,
             const Qwen4Config& cfg,
             const Qwen4Weights& weights,
             const CublasLtHandle& cublas) {
            new (self) Qwen4TextModel(cfg, weights, &cublas);
          },
          nb::arg("config"),
          nb::arg("weights"),
          nb::arg("cublas"),
          nb::keep_alive<1, 3>(),
          nb::keep_alive<1, 4>())
      .def_prop_ro("config", &Qwen4TextModel::config)
      .def("attach_engram_prefetcher",
           &Qwen4TextModel::attach_engram_prefetcher,
           nb::arg("prefetcher"))
      .def(
          "forward_batch",
          [](const Qwen4TextModel& self,
             const ForwardBatch& batch,
             PagedKVPool& kv_pool,
             RecurrentStatePool& rec_pool,
             QSAIndexerPool& qsa_pool,
             CudaArenaAllocator& scratch,
             Tensor& logits_out,
             bool last_token_only,
             nb::object last_hidden_obj) {
            Tensor* hidden_ptr = nullptr;
            if (!last_hidden_obj.is_none()) {
              hidden_ptr = nb::cast<Tensor*>(last_hidden_obj);
            }
            self.forward_batch(batch,
                               kv_pool,
                               rec_pool,
                               qsa_pool,
                               scratch,
                               logits_out,
                               last_token_only,
                               hidden_ptr,
                               nullptr);
          },
          nb::arg("batch"),
          nb::arg("kv_pool"),
          nb::arg("recurrent_pool"),
          nb::arg("qsa_pool"),
          nb::arg("scratch_arena"),
          nb::arg("logits_out"),
          nb::arg("last_token_only") = true,
          nb::arg("last_hidden_out") = nb::none());

  // ==========================================================================
  // Lab 9: Native MTP Speculative Decoding & Hybrid Recurrent Rollback
  // ==========================================================================
  nb::class_<Qwen4MTPWeights>(m, "Qwen4MTPWeights")
      .def_static(
          "load_from_archive",
          [](const Qwen4Config& cfg,
             const SafetensorsArchive& archive,
             const CublasLtHandle& cublas,
             CudaArenaAllocator& weight_arena) {
            return Qwen4MTPWeights::load_from_archive(
                cfg, archive, cublas, weight_arena, nullptr);
          },
          nb::arg("config"),
          nb::arg("archive"),
          nb::arg("cublas"),
          nb::arg("weight_arena"),
          nb::keep_alive<0, 3>(),
          nb::keep_alive<0, 4>());

  nb::class_<SpeculativeStats>(m, "SpeculativeStats")
      .def_ro("num_verify_steps", &SpeculativeStats::num_verify_steps)
      .def_ro("total_drafted_tokens", &SpeculativeStats::total_drafted_tokens)
      .def_ro("total_accepted_tokens", &SpeculativeStats::total_accepted_tokens)
      .def("acceptance_rate", &SpeculativeStats::acceptance_rate)
      .def("mean_tokens_per_step", &SpeculativeStats::mean_tokens_per_step);

  nb::class_<SpeculativeStepResult>(m, "SpeculativeStepResult")
      .def_ro("emitted_tokens", &SpeculativeStepResult::emitted_tokens)
      .def_ro("num_accepted", &SpeculativeStepResult::num_accepted);

  nb::class_<Qwen4MTPRunner>(m, "Qwen4MTPRunner")
      .def(
          "__init__",
          [](Qwen4MTPRunner* self,
             std::shared_ptr<Qwen4TextModel> target_model,
             const Qwen4MTPWeights& mtp_weights,
             const CublasLtHandle& cublas,
             std::shared_ptr<PagedKVPool> target_kv,
             std::shared_ptr<RecurrentStatePool> target_rec,
             std::shared_ptr<QSAIndexerPool> target_qsa,
             std::shared_ptr<PagedKVPool> mtp_kv,
             std::shared_ptr<QSAIndexerPool> mtp_qsa,
             std::shared_ptr<EngramPrefetcher> prefetcher) {
            new (self) Qwen4MTPRunner(std::move(target_model),
                                      mtp_weights,
                                      &cublas,
                                      std::move(target_kv),
                                      std::move(target_rec),
                                      std::move(target_qsa),
                                      std::move(mtp_kv),
                                      std::move(mtp_qsa),
                                      std::move(prefetcher));
          },
          nb::arg("target_model"),
          nb::arg("mtp_weights"),
          nb::arg("cublas"),
          nb::arg("target_kv_pool"),
          nb::arg("target_recurrent_pool"),
          nb::arg("target_qsa_pool"),
          nb::arg("mtp_kv_pool"),
          nb::arg("mtp_qsa_pool"),
          nb::arg("engram_prefetcher") = nullptr,
          nb::keep_alive<1, 3>(),
          nb::keep_alive<1, 4>())
      .def(
          "draft_tokens",
          [](Qwen4MTPRunner& self,
             int64_t seq_id,
             int64_t start_pos,
             int32_t committed_tok,
             const Tensor& prev_hidden,
             int64_t num_spec,
             CudaArenaAllocator& scratch) {
            return self.draft_tokens(
                seq_id, start_pos, committed_tok, prev_hidden, num_spec, scratch, nullptr);
          },
          nb::arg("seq_id"),
          nb::arg("start_pos"),
          nb::arg("committed_token"),
          nb::arg("prev_target_hidden"),
          nb::arg("num_spec_tokens"),
          nb::arg("scratch_arena"))
      .def(
          "verify_and_rollback",
          [](Qwen4MTPRunner& self,
             int64_t seq_id,
             int64_t start_pos,
             int32_t committed_tok,
             const std::vector<int32_t>& drafts,
             CudaArenaAllocator& scratch,
             Tensor& next_hidden_out) {
            return self.verify_and_rollback(seq_id,
                                            start_pos,
                                            committed_tok,
                                            drafts,
                                            scratch,
                                            next_hidden_out,
                                            nullptr);
          },
          nb::arg("seq_id"),
          nb::arg("start_pos"),
          nb::arg("committed_token"),
          nb::arg("draft_token_ids"),
          nb::arg("scratch_arena"),
          nb::arg("next_target_hidden_out"))
      .def_prop_ro("stats", &Qwen4MTPRunner::stats)
      .def("reset_stats", &Qwen4MTPRunner::reset_stats);
}
