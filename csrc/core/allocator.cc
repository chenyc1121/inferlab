#include "core/allocator.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <utility>

#include "core/cuda_check.h"

namespace infersys {

// ============================================================================
// CudaArenaAllocator (Lifecycle provided; allocation logic is TODO(Lab0.2))
// ============================================================================

CudaArenaAllocator::CudaArenaAllocator(size_t capacity_bytes, int device_id)
    : capacity_(capacity_bytes), device_id_(device_id) {
  CUDA_CHECK(cudaSetDevice(device_id_));
  if (capacity_bytes > 0) {
    CUDA_CHECK(cudaMalloc(&base_ptr_, capacity_bytes));
  }
}

CudaArenaAllocator::~CudaArenaAllocator() {
  if (base_ptr_ != nullptr) {
    cudaSetDevice(device_id_);
    cudaFree(base_ptr_);
    base_ptr_ = nullptr;
  }
}

CudaArenaAllocator::CudaArenaAllocator(CudaArenaAllocator&& other) noexcept
    : base_ptr_(std::exchange(other.base_ptr_, nullptr)),
      capacity_(std::exchange(other.capacity_, 0)),
      offset_(std::exchange(other.offset_, 0)),
      peak_used_(std::exchange(other.peak_used_, 0)),
      device_id_(other.device_id_) {}

CudaArenaAllocator& CudaArenaAllocator::operator=(CudaArenaAllocator&& other) noexcept {
  if (this != &other) {
    if (base_ptr_ != nullptr) {
      cudaSetDevice(device_id_);
      cudaFree(base_ptr_);
    }
    base_ptr_ = std::exchange(other.base_ptr_, nullptr);
    capacity_ = std::exchange(other.capacity_, 0);
    offset_ = std::exchange(other.offset_, 0);
    peak_used_ = std::exchange(other.peak_used_, 0);
    device_id_ = other.device_id_;
  }
  return *this;
}

// ============================================================================
// TODO(Lab0.2): Implement CudaArenaAllocator & PinnedHostAllocator methods
// ============================================================================

void* CudaArenaAllocator::allocate(size_t nbytes, size_t alignment) {
  // Hints:
  //   1. If nbytes == 0, return nullptr without changing offset_.
  //   2. Compute `size_t aligned = align_up(offset_, alignment);`.
  //   3. Check overflow & OOM: aligned <= capacity_ && nbytes <= capacity_ - aligned.
  //      Throw a descriptive error via INFERSYS_CHECK if insufficient space.
  //   4. Advance offset_ = aligned + nbytes, update peak_used_ = std::max(peak_used_, offset_).
  //   5. Return static_cast<char*>(base_ptr_) + aligned.
  (void)nbytes;
  (void)alignment;
  INFERSYS_TODO("Lab0.2", "Implement CudaArenaAllocator::allocate()");
}

size_t CudaArenaAllocator::mark() const {
  INFERSYS_TODO("Lab0.2", "Implement CudaArenaAllocator::mark()");
}

void CudaArenaAllocator::rewind(size_t saved_offset) {
  // Hint: Validate saved_offset <= offset_ using INFERSYS_CHECK, then restore offset_.
  (void)saved_offset;
  INFERSYS_TODO("Lab0.2", "Implement CudaArenaAllocator::rewind()");
}

void CudaArenaAllocator::reset() {
  // Hint: Reset offset_ to 0 (do NOT reset peak_used_).
  INFERSYS_TODO("Lab0.2", "Implement CudaArenaAllocator::reset()");
}

Tensor CudaArenaAllocator::allocate_tensor(const std::vector<int64_t>& shape,
                                           DType dtype,
                                           size_t alignment) {
  // Hints:
  //   1. Compute total elements & nbytes from shape and dtype_size(dtype)
  //      (validate no negative dimensions).
  //   2. Allocate device pointer via allocate(nbytes, alignment).
  //   3. Return Tensor::from_raw_ptr(ptr, shape, dtype, DeviceType::CUDA).
  (void)shape;
  (void)dtype;
  (void)alignment;
  INFERSYS_TODO("Lab0.2", "Implement CudaArenaAllocator::allocate_tensor()");
}

// ============================================================================
// PinnedHostAllocator
// ============================================================================

PinnedHostAllocator::PinnedHostAllocator()
    : active_bytes_(std::make_shared<std::atomic<size_t>>(0)) {}

Tensor PinnedHostAllocator::allocate_tensor(const std::vector<int64_t>& shape,
                                            DType dtype) {
  // Hints:
  //   1. Compute total elements & nbytes (validate non-negative dims).
  //   2. If nbytes == 0, return Tensor(nullptr, shape, dtype, DeviceType::CPU).
  //   3. Allocate page-locked memory:
  //        void* ptr = nullptr;
  //        CUDA_CHECK(cudaHostAlloc(&ptr, nbytes, cudaHostAllocDefault));
  //   4. Add nbytes to active_bytes_.
  //   5. Wrap `ptr` in a std::shared_ptr<void> with a custom deleter capturing
  //      `counter = active_bytes_` and `nbytes` that calls cudaFreeHost(p) and
  //      subtracts `nbytes` from `*counter`.
  //   6. Return Tensor(storage, shape, dtype, DeviceType::CPU).
  (void)shape;
  (void)dtype;
  INFERSYS_TODO("Lab0.2", "Implement PinnedHostAllocator::allocate_tensor()");
}

}  // namespace infersys
