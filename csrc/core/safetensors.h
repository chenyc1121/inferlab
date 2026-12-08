#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/allocator.h"
#include "core/dtype.h"
#include "core/tensor.h"

namespace infersys {

struct TensorMeta {
  std::string name;
  DType dtype = DType::BF16;
  std::vector<int64_t> shape;
  size_t data_offset_begin = 0;  // Relative to start of binary payload (8 + header_len)
  size_t data_offset_end = 0;

  size_t nbytes() const { return data_offset_end - data_offset_begin; }
};

// Provided helper: parses the JSON header of a .safetensors file into TensorMeta map.
std::unordered_map<std::string, TensorMeta> parse_safetensors_header_json(
    std::string_view header_json);

// Provided helper: parses model.safetensors.index.json -> {tensor_name: shard_filename}.
std::unordered_map<std::string, std::string> parse_safetensors_index_json(
    std::string_view index_json);

// Zero-copy POSIX mmap reader for a single .safetensors file.
//
// Safetensors binary layout:
//   [0 .. 8)                      uint64_t little-endian `header_len`
//   [8 .. 8 + header_len)         UTF-8 JSON header (tensor metadata + optional __metadata__)
//   [8 + header_len .. file_size) Raw contiguous tensor byte payloads
class SafetensorsFile {
 public:
  // --- TODO(Lab0.3): Implement open/mmap/parse, destructor, host_ptr, load_to_cuda ---
  explicit SafetensorsFile(const std::string& path);
  ~SafetensorsFile();

  SafetensorsFile(const SafetensorsFile&) = delete;
  SafetensorsFile& operator=(const SafetensorsFile&) = delete;

  bool has_tensor(const std::string& name) const;
  const TensorMeta& meta(const std::string& name) const;
  std::vector<std::string> tensor_names() const;
  size_t file_size() const { return file_size_; }
  const std::string& path() const { return path_; }

  // Zero-copy pointer directly into the mmap'd region for `name`.
  const void* tensor_host_ptr(const std::string& name) const;

  // Allocate aligned GPU buffer from `arena` and copy tensor payload H2D via cudaMemcpyAsync.
  Tensor load_tensor_to_cuda(const std::string& name,
                             CudaArenaAllocator& arena,
                             cudaStream_t stream = nullptr) const;

 private:
  std::string path_;
  int fd_ = -1;
  void* mapped_ptr_ = nullptr;
  size_t file_size_ = 0;
  size_t data_base_offset_ = 0;
  std::unordered_map<std::string, TensorMeta> tensors_;
};

// Unified loader for either:
//   - a single .safetensors file,
//   - a directory containing model.safetensors, or
//   - a multi-shard HuggingFace directory containing model.safetensors.index.json.
class SafetensorsArchive {
 public:
  explicit SafetensorsArchive(const std::string& path);

  SafetensorsArchive(const SafetensorsArchive&) = delete;
  SafetensorsArchive& operator=(const SafetensorsArchive&) = delete;

  bool has_tensor(const std::string& name) const;
  const TensorMeta& meta(const std::string& name) const;
  std::vector<std::string> tensor_names() const;
  size_t shard_count() const { return shards_.size(); }
  size_t total_weight_bytes() const;

  const void* tensor_host_ptr(const std::string& name) const;

  Tensor load_tensor_to_cuda(const std::string& name,
                             CudaArenaAllocator& arena,
                             cudaStream_t stream = nullptr) const;

  // Load every tensor in the archive into `arena` and synchronize `stream`.
  std::unordered_map<std::string, Tensor> load_all_to_cuda(
      CudaArenaAllocator& arena,
      cudaStream_t stream = nullptr) const;

 private:
  std::vector<std::unique_ptr<SafetensorsFile>> shards_;
  std::unordered_map<std::string, const SafetensorsFile*> tensor_to_shard_;
};

}  // namespace infersys
