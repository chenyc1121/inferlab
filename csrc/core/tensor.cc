#include "core/tensor.h"

#include <cstring>
#include <sstream>

#include "core/cuda_check.h"

namespace infersys {

std::vector<int64_t> compute_contiguous_strides(const std::vector<int64_t>& shape) {
  std::vector<int64_t> strides(shape.size(), 1);
  int64_t running = 1;
  for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) {
    INFERSYS_CHECK(shape[static_cast<size_t>(i)] >= 0,
                   "Negative dimension in shape: " << shape[static_cast<size_t>(i)]);
    strides[static_cast<size_t>(i)] = running;
    running *= shape[static_cast<size_t>(i)];
  }
  return strides;
}

Tensor::Tensor(std::shared_ptr<void> storage,
               size_t byte_offset,
               std::vector<int64_t> shape,
               std::vector<int64_t> strides,
               DType dtype,
               DeviceType device)
    : storage_(std::move(storage)),
      byte_offset_(byte_offset),
      shape_(std::move(shape)),
      strides_(std::move(strides)),
      dtype_(dtype),
      device_(device) {
  INFERSYS_CHECK(shape_.size() == strides_.size(),
                 "shape and strides must have identical rank");
  for (int64_t d : shape_) {
    INFERSYS_CHECK(d >= 0, "Tensor dimension cannot be negative: " << d);
  }
}

Tensor::Tensor(std::shared_ptr<void> storage,
               std::vector<int64_t> shape,
               DType dtype,
               DeviceType device)
    : Tensor(std::move(storage),
             0,
             shape,
             compute_contiguous_strides(shape),
             dtype,
             device) {}

Tensor Tensor::from_raw_ptr(void* ptr,
                            std::vector<int64_t> shape,
                            DType dtype,
                            DeviceType device) {
  std::shared_ptr<void> non_owning(ptr, [](void*) {});
  return Tensor(std::move(non_owning), std::move(shape), dtype, device);
}

// ============================================================================
// TODO(Lab0.1): Implement the 5 core Tensor metadata & zero-copy view methods
// ============================================================================

int64_t Tensor::numel() const {
  // Hints:
  //   - A 0-D scalar tensor (shape_ is empty) has 1 element.
  //   - If any dimension is 0, total numel is 0.
  //   - Multiply all dimensions in shape_.
  int64_t n=1;
  for(int64_t i=0;i<static_cast<int64_t>(this->shape_.size());i++){
    n*=shape_[i];
  }
  return n;
}

size_t Tensor::nbytes() const {
  // Hint: numel() * dtype_size(dtype_).
  return numel()*dtype_size(dtype_);
}

bool Tensor::is_contiguous() const {
  // Hints:
  //   - Empty tensors (numel() == 0) and scalars (shape_.empty()) are contiguous.
  //   - Walk from the last dimension down to 0 maintaining `expected_stride = 1`.
  //   - If shape_[i] == 1, skip stride check (size-1 dims never break contiguity).
  //   - Otherwise verify strides_[i] == expected_stride, then expected_stride *= shape_[i].
  if(!numel()||shape_.empty())return true;
  int64_t shapemul=1;
  for(int64_t i=static_cast<int64_t>(shape_.size())-1;i>=0;i--){
    if(shape_[i]==1)continue;
    if(strides_[i]!=shapemul)return false;
    shapemul*=shape_[i];
  }
  return true;
}

Tensor Tensor::view(const std::vector<int64_t>& new_shape) const {
  // Hints:
  //   1. Check is_contiguous() via INFERSYS_CHECK.
  //   2. Scan new_shape: allow at most one `-1` dimension; reject values < -1.
  //   3. If `-1` is present, infer its size from total numel() and verify exact division
  //      (watch out for known_product == 0 when inferring -1).
  //   4. Verify total elements of resolved shape == this->numel().
  //   5. Return a new Tensor sharing `storage_` and `byte_offset_` with the new shape
  //      and compute_contiguous_strides(resolved_shape).
  std::vector<int64_t> n_shape=new_shape;
  INFERSYS_CHECK(is_contiguous(),"The tensor is not continues");
  int64_t idx=-1,mulshape=1;
  for(int64_t i=0;i<new_shape.size();i++){
    INFERSYS_CHECK(new_shape[i]>=-1,"values < -1");
    if(new_shape[i]==-1){
      INFERSYS_CHECK(idx==-1,"new_shape has more than one -1");
      idx=i;
    }
    else{
      mulshape*=new_shape[i];
    }
  }
  if(idx!=-1){
    INFERSYS_CHECK(mulshape>0,"negative numel");
    INFERSYS_CHECK(numel()%mulshape==0,"Not exact division");
    n_shape[idx]=numel()/mulshape;
  }
  else {
    INFERSYS_CHECK(numel()==mulshape,"Numel don't match");
  }
  return Tensor(storage_,byte_offset_,n_shape,compute_contiguous_strides(n_shape),dtype_,device_);
}

Tensor Tensor::slice(int64_t start, int64_t end) const {
  // Hints:
  //   1. Validate ndim() >= 1 and 0 <= start <= end <= shape_[0].
  //   2. Compute new_byte_offset = byte_offset_ +
  //      static_cast<size_t>(start) * static_cast<size_t>(strides_[0]) * dtype_size(dtype_).
  //   3. Copy shape_ and set new_shape[0] = end - start; keep strides_ unchanged.
  //   4. Return Tensor(storage_, new_byte_offset, new_shape, strides_, dtype_, device_).
  INFERSYS_CHECK(shape_.size()>=1&&start>=0&&end>=start&&end<=shape_[0],"Invalid input");
  size_t new_byte_offset=byte_offset_+static_cast<size_t>(start)*static_cast<size_t>(strides_[0])*dtype_size(dtype_);
  std::vector<int64_t> new_shape=shape_;
  new_shape[0]=end-start;
  return Tensor(storage_,new_byte_offset,new_shape,strides_,dtype_,device_);
}

// ============================================================================
// Provided data transfer & formatting helpers
// ============================================================================

void Tensor::copy_from_host(const void* src, size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return;
  INFERSYS_CHECK(data_ptr() != nullptr, "Destination tensor has null data_ptr");
  INFERSYS_CHECK(src != nullptr, "Source host pointer is null");
  if (is_cuda()) {
    if (stream != nullptr) {
      CUDA_CHECK(cudaMemcpyAsync(data_ptr(), src, bytes, cudaMemcpyHostToDevice, stream));
    } else {
      CUDA_CHECK(cudaMemcpy(data_ptr(), src, bytes, cudaMemcpyHostToDevice));
    }
  } else {
    std::memcpy(data_ptr(), src, bytes);
  }
}

void Tensor::copy_to_host(void* dst, size_t bytes, cudaStream_t stream) const {
  if (bytes == 0) return;
  INFERSYS_CHECK(data_ptr() != nullptr, "Source tensor has null data_ptr");
  INFERSYS_CHECK(dst != nullptr, "Destination host pointer is null");
  if (is_cuda()) {
    if (stream != nullptr) {
      CUDA_CHECK(cudaMemcpyAsync(dst, data_ptr(), bytes, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
      CUDA_CHECK(cudaMemcpy(dst, data_ptr(), bytes, cudaMemcpyDeviceToHost));
    }
  } else {
    std::memcpy(dst, data_ptr(), bytes);
  }
}

void Tensor::copy_from_device_ptr(const void* src, size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return;
  INFERSYS_CHECK(is_cuda(), "copy_from_device_ptr requires a CUDA destination tensor");
  INFERSYS_CHECK(data_ptr() != nullptr && src != nullptr, "Null device pointer");
  if (stream != nullptr) {
    CUDA_CHECK(cudaMemcpyAsync(data_ptr(), src, bytes, cudaMemcpyDeviceToDevice, stream));
  } else {
    CUDA_CHECK(cudaMemcpy(data_ptr(), src, bytes, cudaMemcpyDeviceToDevice));
  }
}

std::string Tensor::debug_string() const {
  std::ostringstream oss;
  oss << "Tensor(shape=[";
  for (size_t i = 0; i < shape_.size(); ++i) {
    if (i > 0) oss << ", ";
    oss << shape_[i];
  }
  oss << "], dtype=" << dtype_name(dtype_) << ", device=" << device_name(device_)
      << ", ptr=" << data_ptr() << ")";
  return oss.str();
}

}  // namespace infersys
