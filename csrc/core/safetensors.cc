#include "core/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

#include "core/cuda_check.h"
#include "core/mini_json.h"

namespace infersys {

namespace fs = std::filesystem;

// ============================================================================
// Provided JSON metadata helpers (Safetensors header & shard index)
// ============================================================================

std::unordered_map<std::string, TensorMeta> parse_safetensors_header_json(
    std::string_view header_json) {
  JsonValue root = parse_json(header_json);
  INFERSYS_CHECK(root.is_object(), "Safetensors header root must be a JSON object");

  std::unordered_map<std::string, TensorMeta> result;
  for (const auto& [key, val] : root.as_object()) {
    if (key == "__metadata__") continue;

    INFERSYS_CHECK(val.is_object(), "Tensor entry '" << key << "' must be an object");
    TensorMeta meta;
    meta.name = key;
    meta.dtype = dtype_from_safetensors(val.at("dtype").as_string());

    const auto& shape_arr = val.at("shape").as_array();
    meta.shape.reserve(shape_arr.size());
    for (const auto& dim_val : shape_arr) {
      int64_t d = dim_val.as_int();
      INFERSYS_CHECK(d >= 0, "Negative shape dim in tensor '" << key << "'");
      meta.shape.push_back(d);
    }

    const auto& offsets = val.at("data_offsets").as_array();
    INFERSYS_CHECK(offsets.size() == 2,
                   "data_offsets must have length 2 for tensor '" << key << "'");
    int64_t begin = offsets[0].as_int();
    int64_t end = offsets[1].as_int();
    INFERSYS_CHECK(begin >= 0 && end >= begin,
                   "Invalid data_offsets [" << begin << ", " << end << "] for '" << key
                                            << "'");
    meta.data_offset_begin = static_cast<size_t>(begin);
    meta.data_offset_end = static_cast<size_t>(end);
    result.emplace(key, std::move(meta));
  }
  return result;
}

std::unordered_map<std::string, std::string> parse_safetensors_index_json(
    std::string_view index_json) {
  JsonValue root = parse_json(index_json);
  INFERSYS_CHECK(root.is_object() && root.contains("weight_map"),
                 "safetensors index JSON missing 'weight_map'");
  std::unordered_map<std::string, std::string> map;
  for (const auto& [tensor_name, shard_val] : root.at("weight_map").as_object()) {
    map.emplace(tensor_name, shard_val.as_string());
  }
  return map;
}

// ============================================================================
// TODO(Lab0.3): Implement SafetensorsFile mmap lifecycle & zero-copy loading
// ============================================================================

SafetensorsFile::SafetensorsFile(const std::string& path) : path_(path) {
  // Hints:
  //   1. Open file read-only: fd_ = ::open(path.c_str(), O_RDONLY);
  //      Validate fd_ >= 0.
  //   2. Query file size via ::fstat(fd_, &st); validate st.st_size >= 8.
  //      Store file_size_ = static_cast<size_t>(st.st_size).
  //   3. Map entire file into virtual memory:
  //        mapped_ptr_ = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  //      Validate mapped_ptr_ != MAP_FAILED (set mapped_ptr_ = nullptr and close(fd_) on failure!).
  //   4. Read the 8-byte little-endian uint64_t `header_len` from mapped_ptr_ via std::memcpy.
  //      Validate header_len <= file_size_ - 8.
  //   5. Set data_base_offset_ = 8 + static_cast<size_t>(header_len).
  //   6. Parse header JSON:
  //        std::string_view header_view(static_cast<const char*>(mapped_ptr_) + 8, header_len);
  //        tensors_ = parse_safetensors_header_json(header_view);
  //   7. Validate EVERY tensor in tensors_:
  //        - data_base_offset_ + meta.data_offset_end <= file_size_
  //        - expected_nbytes (product of meta.shape * dtype_size(meta.dtype)) == meta.nbytes()
  //      NOTE: If any check throws inside the constructor, C++ will NOT invoke ~SafetensorsFile()!
  //      Make sure you munmap/close cleanly on error paths (or use a small RAII guard).
  try{
    fd_=::open(path.c_str(),O_RDONLY);
    INFERSYS_CHECK(fd_>=0,"Fail to open safetensors file"<<path);
    struct stat st{};
    INFERSYS_CHECK(::fstat(fd_,&st)==0,"fstat failed for"<<path);
    INFERSYS_CHECK(st.st_size>=8,"Safetensors file too small"<<path);
    file_size_=static_cast<size_t>(st.st_size);
    mapped_ptr_=::mmap(nullptr,file_size_,PROT_READ,MAP_PRIVATE,fd_,0);
    INFERSYS_CHECK(mapped_ptr_ != MAP_FAILED, "mmap failed for: " << path);

    uint64_t header_len=0;
    std::memcpy(&header_len,mapped_ptr_,sizeof(uint64_t));
    INFERSYS_CHECK(header_len<=file_size_-8,"Safetensors header_len exceeds file size: " << header_len);
    data_base_offset_ = 8 + static_cast<size_t>(header_len);

    std::string_view header_view(
      static_cast<const char*>(mapped_ptr_) + 8,
      static_cast<size_t>(header_len));
    tensors_ = parse_safetensors_header_json(header_view);

    for (const auto& [name, m] : tensors_) {
      INFERSYS_CHECK(m.data_offset_end <= file_size_ - data_base_offset_,
                     "Tensor '" << name << "' offset exceeds file size");
      size_t numel = 1;
      for (int64_t d : m.shape) {
        numel *= static_cast<size_t>(d);
      }
      size_t expected_bytes = numel * dtype_size(m.dtype);
      INFERSYS_CHECK(expected_bytes == m.nbytes(),
                     "Tensor '" << name << "' byte size mismatch");
    }
  }catch(...){
    if (mapped_ptr_ != nullptr && mapped_ptr_ != MAP_FAILED) {
      ::munmap(mapped_ptr_, file_size_);
    }
    mapped_ptr_ = nullptr;
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
    throw;
  }
}

SafetensorsFile::~SafetensorsFile() {
  // Hints:
  //   - If mapped_ptr_ != nullptr && mapped_ptr_ != MAP_FAILED, call ::munmap(mapped_ptr_, file_size_).
  //   - If fd_ >= 0, call ::close(fd_).
  if (mapped_ptr_ != nullptr && mapped_ptr_ != MAP_FAILED) {
    ::munmap(mapped_ptr_, file_size_);
    mapped_ptr_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

bool SafetensorsFile::has_tensor(const std::string& name) const {
  return tensors_.count(name) > 0;
}

const TensorMeta& SafetensorsFile::meta(const std::string& name) const {
  auto it = tensors_.find(name);
  INFERSYS_CHECK(it != tensors_.end(),
                 "Tensor '" << name << "' not found in " << path_);
  return it->second;
}

std::vector<std::string> SafetensorsFile::tensor_names() const {
  std::vector<std::string> names;
  names.reserve(tensors_.size());
  for (const auto& [k, _] : tensors_) {
    names.push_back(k);
  }
  std::sort(names.begin(), names.end());
  return names;
}

const void* SafetensorsFile::tensor_host_ptr(const std::string& name) const {
  // Hints:
  //   - Look up TensorMeta via meta(name).
  //   - Return static_cast<const char*>(mapped_ptr_) + data_base_offset_ + m.data_offset_begin.
  const TensorMeta& m=meta(name);
  return static_cast<const char*>(mapped_ptr_)+data_base_offset_+m.data_offset_begin;
}

Tensor SafetensorsFile::load_tensor_to_cuda(const std::string& name,
                                            CudaArenaAllocator& arena,
                                            cudaStream_t stream) const {
  // Hints:
  //   1. Look up TensorMeta `m = meta(name)`.
  //   2. Allocate aligned GPU tensor: `Tensor gpu_tensor = arena.allocate_tensor(m.shape, m.dtype);`
  //   3. If m.nbytes() > 0, copy from `tensor_host_ptr(name)` to `gpu_tensor.data_ptr()`
  //      using `CUDA_CHECK(cudaMemcpyAsync(..., cudaMemcpyHostToDevice, stream))`.
  //   4. Return `gpu_tensor`.
  //   Note: Caller is responsible for stream sync (or sync in load_all_to_cuda),
  //   allowing multiple shards/tensors to pipeline asynchronously!
  const TensorMeta& m = meta(name);
  Tensor gpu_tensor = arena.allocate_tensor(m.shape, m.dtype);
  if (m.nbytes() > 0) {
    CUDA_CHECK(cudaMemcpyAsync(
      gpu_tensor.data_ptr(),
      tensor_host_ptr(name),
      m.nbytes(),
      cudaMemcpyHostToDevice,
      stream));
  }
  return gpu_tensor;
}

// ============================================================================
// Provided SafetensorsArchive (multi-shard coordinator)
// ============================================================================

namespace {

std::string read_text_file(const fs::path& p) {
  std::ifstream ifs(p, std::ios::binary);
  INFERSYS_CHECK(ifs.is_open(), "Failed to open file: " << p.string());
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

}  // namespace

SafetensorsArchive::SafetensorsArchive(const std::string& path_str) {
  fs::path p(path_str);
  INFERSYS_CHECK(fs::exists(p), "Safetensors path does not exist: " << path_str);

  if (fs::is_regular_file(p)) {
    auto shard = std::make_unique<SafetensorsFile>(p.string());
    const SafetensorsFile* raw = shard.get();
    for (const auto& name : raw->tensor_names()) {
      tensor_to_shard_.emplace(name, raw);
    }
    shards_.push_back(std::move(shard));
    return;
  }

  INFERSYS_CHECK(fs::is_directory(p), "Expected file or directory: " << path_str);
  fs::path index_path = p / "model.safetensors.index.json";
  fs::path single_path = p / "model.safetensors";

  if (fs::exists(index_path)) {
    auto weight_map = parse_safetensors_index_json(read_text_file(index_path));
    std::set<std::string> unique_shards;
    for (const auto& [_, shard_file] : weight_map) {
      unique_shards.insert(shard_file);
    }
    std::unordered_map<std::string, const SafetensorsFile*> by_filename;
    for (const auto& shard_file : unique_shards) {
      fs::path full_shard_path = p / shard_file;
      auto shard = std::make_unique<SafetensorsFile>(full_shard_path.string());
      by_filename.emplace(shard_file, shard.get());
      shards_.push_back(std::move(shard));
    }
    for (const auto& [tensor_name, shard_file] : weight_map) {
      const SafetensorsFile* shard = by_filename.at(shard_file);
      INFERSYS_CHECK(shard->has_tensor(tensor_name),
                     "Index references tensor '" << tensor_name << "' missing from shard "
                                                 << shard_file);
      tensor_to_shard_.emplace(tensor_name, shard);
    }
  } else if (fs::exists(single_path)) {
    auto shard = std::make_unique<SafetensorsFile>(single_path.string());
    const SafetensorsFile* raw = shard.get();
    for (const auto& name : raw->tensor_names()) {
      tensor_to_shard_.emplace(name, raw);
    }
    shards_.push_back(std::move(shard));
  } else {
    INFERSYS_THROW("No model.safetensors or model.safetensors.index.json found in "
                   << path_str);
  }
}

bool SafetensorsArchive::has_tensor(const std::string& name) const {
  return tensor_to_shard_.count(name) > 0;
}

const TensorMeta& SafetensorsArchive::meta(const std::string& name) const {
  auto it = tensor_to_shard_.find(name);
  INFERSYS_CHECK(it != tensor_to_shard_.end(),
                 "Tensor '" << name << "' not found in SafetensorsArchive");
  return it->second->meta(name);
}

std::vector<std::string> SafetensorsArchive::tensor_names() const {
  std::vector<std::string> names;
  names.reserve(tensor_to_shard_.size());
  for (const auto& [k, _] : tensor_to_shard_) {
    names.push_back(k);
  }
  std::sort(names.begin(), names.end());
  return names;
}

size_t SafetensorsArchive::total_weight_bytes() const {
  size_t total = 0;
  for (const auto& [name, shard] : tensor_to_shard_) {
    total += shard->meta(name).nbytes();
  }
  return total;
}

const void* SafetensorsArchive::tensor_host_ptr(const std::string& name) const {
  auto it = tensor_to_shard_.find(name);
  INFERSYS_CHECK(it != tensor_to_shard_.end(),
                 "Tensor '" << name << "' not found in SafetensorsArchive");
  return it->second->tensor_host_ptr(name);
}

Tensor SafetensorsArchive::load_tensor_to_cuda(const std::string& name,
                                               CudaArenaAllocator& arena,
                                               cudaStream_t stream) const {
  auto it = tensor_to_shard_.find(name);
  INFERSYS_CHECK(it != tensor_to_shard_.end(),
                 "Tensor '" << name << "' not found in SafetensorsArchive");
  return it->second->load_tensor_to_cuda(name, arena, stream);
}

std::unordered_map<std::string, Tensor> SafetensorsArchive::load_all_to_cuda(
    CudaArenaAllocator& arena,
    cudaStream_t stream) const {
  std::unordered_map<std::string, Tensor> loaded;
  loaded.reserve(tensor_to_shard_.size());
  for (const auto& name : tensor_names()) {
    loaded.emplace(name, load_tensor_to_cuda(name, arena, stream));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return loaded;
}

}  // namespace infersys
