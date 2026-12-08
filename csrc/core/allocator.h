#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/dtype.h"
#include "core/tensor.h"

namespace infersys {

// Rounds `n` up to the next multiple of `alignment` (must be a power of 2).
inline size_t align_up(size_t n, size_t alignment) {
  INFERSYS_CHECK(alignment > 0 && (alignment & (alignment - 1)) == 0,
                 "Alignment must be a positive power of 2, got " << alignment);
  return (n + alignment - 1) & ~(alignment - 1);
}

// Pre-allocated contiguous GPU memory arena (bump-pointer + mark/rewind).
//
// Why this exists in an LLM inference engine:
//   - Calling cudaMalloc/cudaFree per-step triggers implicit GPU synchronization
//     and causes severe latency jitter & fragmentation.
//   - Model weights sit permanently at the bottom of the arena; per-step activation
//     scratchpad uses mark()/rewind() for O(1), zero-sync reclamation.
class CudaArenaAllocator {
 public:
  static constexpr size_t kDefaultAlignment = 256;

  explicit CudaArenaAllocator(size_t capacity_bytes, int device_id = 0);
  ~CudaArenaAllocator();

  CudaArenaAllocator(const CudaArenaAllocator&) = delete;
  CudaArenaAllocator& operator=(const CudaArenaAllocator&) = delete;

  CudaArenaAllocator(CudaArenaAllocator&& other) noexcept;
  CudaArenaAllocator& operator=(CudaArenaAllocator&& other) noexcept;

  // --- TODO(Lab0.2): Implement in csrc/core/allocator.cc ---

  // Allocate `nbytes` aligned to `alignment` (power of 2) from the GPU slab.
  // Returns nullptr if nbytes == 0. Throws std::runtime_error on OOM.
  void* allocate(size_t nbytes, size_t alignment = kDefaultAlignment);

  // Record current offset for later rewind() (scratchpad checkpoint).
  size_t mark() const;

  // Rewind allocation offset back to a previously marked checkpoint.
  // Throws if saved_offset > offset_.
  void rewind(size_t saved_offset);

  // Reset entire arena back to offset 0 (retains peak_used_ high-water mark).
  void reset();

  // Allocate a non-owning CUDA Tensor backed by this arena.
  Tensor allocate_tensor(const std::vector<int64_t>& shape,
                         DType dtype,
                         size_t alignment = kDefaultAlignment);

  // --- Observability ---
  void* base_ptr() const { return base_ptr_; }
  size_t capacity() const { return capacity_; }
  size_t used() const { return offset_; }
  size_t remaining() const { return capacity_ - offset_; }
  size_t peak_used() const { return peak_used_; }
  int device_id() const { return device_id_; }

 private:
  void* base_ptr_ = nullptr;
  size_t capacity_ = 0;
  size_t offset_ = 0;
  size_t peak_used_ = 0;
  int device_id_ = 0;
};

// Page-locked (pinned) host memory allocator for asynchronous H2D/D2H DMA.
//
// Used in Stage 1 for low-latency control-plane transfers & KV swapping, and
// critical in Stage 2 (Lab 8) for overlapping Qwen4 Engram table H2D prefetch
// with GPU layer execution.
class PinnedHostAllocator {
 public:
  PinnedHostAllocator();
  ~PinnedHostAllocator() = default;

  // --- TODO(Lab0.2): Implement in csrc/core/allocator.cc ---

  // Allocate a page-locked CPU Tensor via cudaHostAlloc().
  // The returned Tensor's shared_ptr deleter MUST call cudaFreeHost() and
  // decrement `*active_bytes_` when the last reference is destroyed.
  Tensor allocate_tensor(const std::vector<int64_t>& shape, DType dtype);

  size_t active_bytes() const { return active_bytes_->load(std::memory_order_relaxed); }

 private:
  // Shared with Tensor deleters so freeing a Tensor after the allocator is
  // destroyed never causes a dangling-pointer write.
  std::shared_ptr<std::atomic<size_t>> active_bytes_;
};

}  // namespace infersys
