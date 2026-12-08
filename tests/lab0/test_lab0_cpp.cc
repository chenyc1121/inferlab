#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common/test_harness.h"
#include "core/allocator.h"
#include "core/cuda_check.h"
#include "core/safetensors.h"
#include "core/tensor.h"
#include "kernels/gemm.h"

namespace fs = std::filesystem;
using namespace infersys;

namespace {

void write_synthetic_safetensors(const fs::path& path,
                                 const std::string& header_json,
                                 const std::vector<uint8_t>& payload) {
  std::ofstream ofs(path, std::ios::binary);
  uint64_t header_len = header_json.size();
  ofs.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
  ofs.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
  ofs.write(reinterpret_cast<const char*>(payload.data()),
            static_cast<std::streamsize>(payload.size()));
  ofs.close();
}

}  // namespace

// ============================================================================
// Task 0.1: Tensor metadata & zero-copy view / slice
// ============================================================================

INFERSYS_TEST(Task01_TensorNumelAndNbytes) {
  std::vector<float> buf(24, 0.0f);
  Tensor t = Tensor::from_raw_ptr(buf.data(), {2, 3, 4}, DType::FP32, DeviceType::CPU);
  EXPECT_EQ(t.numel(), 24);
  EXPECT_EQ(t.nbytes(), 24ULL * 4ULL);

  // 0-D scalar tensor has numel == 1
  Tensor scalar = Tensor::from_raw_ptr(buf.data(), {}, DType::BF16, DeviceType::CPU);
  EXPECT_EQ(scalar.numel(), 1);
  EXPECT_EQ(scalar.nbytes(), 2ULL);

  // Empty tensor has numel == 0
  Tensor empty = Tensor::from_raw_ptr(nullptr, {4, 0, 8}, DType::INT8, DeviceType::CPU);
  EXPECT_EQ(empty.numel(), 0);
  EXPECT_EQ(empty.nbytes(), 0ULL);
}

INFERSYS_TEST(Task01_TensorContiguityAndView) {
  std::vector<uint16_t> buf(24, 0);
  Tensor t = Tensor::from_raw_ptr(buf.data(), {2, 3, 4}, DType::BF16, DeviceType::CPU);
  EXPECT_TRUE(t.is_contiguous());

  // Valid reshapes (including -1 inference) share exact pointer
  Tensor v1 = t.view({6, 4});
  EXPECT_EQ(v1.data_ptr(), t.data_ptr());
  EXPECT_EQ(v1.dim(0), 6);
  EXPECT_EQ(v1.dim(1), 4);
  EXPECT_TRUE(v1.is_contiguous());

  Tensor v2 = t.view({-1, 8});
  EXPECT_EQ(v2.dim(0), 3);
  EXPECT_EQ(v2.dim(1), 8);
  EXPECT_EQ(v2.data_ptr(), t.data_ptr());

  // Size-1 dimension with arbitrary stride is still contiguous
  Tensor size1(std::shared_ptr<void>(buf.data(), [](void*) {}),
               0,
               {1, 4, 1, 6},
               {999, 6, 777, 1},
               DType::BF16,
               DeviceType::CPU);
  EXPECT_TRUE(size1.is_contiguous());

  // Non-contiguous tensor must reject view()
  Tensor non_contig(std::shared_ptr<void>(buf.data(), [](void*) {}),
                    0,
                    {3, 4},
                    {1, 3},  // column-major strides
                    DType::BF16,
                    DeviceType::CPU);
  EXPECT_TRUE(!non_contig.is_contiguous());
  EXPECT_THROW(non_contig.view({12}));

  // Invalid view shapes
  EXPECT_THROW(t.view({5, 5}));
  EXPECT_THROW(t.view({-1, -1}));
  EXPECT_THROW(t.view({-1, 5}));
}

INFERSYS_TEST(Task01_TensorZeroCopySlice) {
  std::vector<int32_t> buf(20);
  for (int i = 0; i < 20; ++i) buf[i] = i;

  Tensor t = Tensor::from_raw_ptr(buf.data(), {5, 4}, DType::INT32, DeviceType::CPU);
  Tensor sub = t.slice(2, 4);  // rows 2 and 3

  EXPECT_EQ(sub.dim(0), 2);
  EXPECT_EQ(sub.dim(1), 4);
  EXPECT_EQ(sub.numel(), 8);
  EXPECT_EQ(sub.byte_offset(), 2ULL * 4ULL * sizeof(int32_t));
  EXPECT_EQ(sub.data_ptr<int32_t>()[0], 8);
  EXPECT_EQ(sub.data_ptr<int32_t>()[7], 15);

  // Chained slice preserves accumulated byte_offset
  Tensor sub2 = sub.slice(1, 2);  // row 3 of original
  EXPECT_EQ(sub2.dim(0), 1);
  EXPECT_EQ(sub2.data_ptr<int32_t>()[0], 12);

  // Out-of-bounds slices must throw
  EXPECT_THROW(t.slice(-1, 2));
  EXPECT_THROW(t.slice(3, 2));
  EXPECT_THROW(t.slice(0, 6));
}

// ============================================================================
// Task 0.2: CudaArenaAllocator & PinnedHostAllocator
// ============================================================================

INFERSYS_TEST(Task02_CudaArenaAlignmentMarkRewindOOM) {
  CudaArenaAllocator arena(4096, 0);
  EXPECT_EQ(arena.capacity(), 4096ULL);
  EXPECT_EQ(arena.used(), 0ULL);

  void* p0 = arena.allocate(0);
  EXPECT_TRUE(p0 == nullptr);
  EXPECT_EQ(arena.used(), 0ULL);

  // First allocation of 13 bytes; next allocation must still be 256-byte aligned!
  void* p1 = arena.allocate(13, 256);
  EXPECT_TRUE(p1 != nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(p1) % 256, 0ULL);
  EXPECT_EQ(arena.used(), 13ULL);

  size_t checkpoint = arena.mark();
  void* p2 = arena.allocate(100, 256);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(p2) % 256, 0ULL);
  EXPECT_EQ(static_cast<char*>(p2) - static_cast<char*>(p1), 256L);
  EXPECT_EQ(arena.used(), 356ULL);
  EXPECT_EQ(arena.peak_used(), 356ULL);

  // Rewind restores offset without losing peak_used
  arena.rewind(checkpoint);
  EXPECT_EQ(arena.used(), 13ULL);
  EXPECT_EQ(arena.peak_used(), 356ULL);

  // Invalid rewind throws
  EXPECT_THROW(arena.rewind(1024));

  // OOM check
  EXPECT_THROW(arena.allocate(4096, 256));

  // Reset restores offset to 0, keeps peak_used
  arena.reset();
  EXPECT_EQ(arena.used(), 0ULL);
  EXPECT_EQ(arena.peak_used(), 356ULL);

  // allocate_tensor produces a CUDA Tensor with proper alignment
  Tensor gpu_t = arena.allocate_tensor({16, 32}, DType::BF16);
  EXPECT_TRUE(gpu_t.is_cuda());
  EXPECT_EQ(reinterpret_cast<uintptr_t>(gpu_t.data_ptr()) % 256, 0ULL);
  EXPECT_EQ(gpu_t.dim(0), 16);
  EXPECT_EQ(gpu_t.dim(1), 32);
}

INFERSYS_TEST(Task02_PinnedHostAllocatorLifecycle) {
  PinnedHostAllocator pinned;
  EXPECT_EQ(pinned.active_bytes(), 0ULL);

  {
    Tensor h = pinned.allocate_tensor({128, 64}, DType::FP32);
    EXPECT_TRUE(h.is_cpu());
    EXPECT_TRUE(h.data_ptr() != nullptr);
    EXPECT_EQ(pinned.active_bytes(), 128ULL * 64ULL * 4ULL);

    // Verify pointer is actually CUDA page-locked (pinned) host memory!
    cudaPointerAttributes attr{};
    CUDA_CHECK(cudaPointerGetAttributes(&attr, h.data_ptr()));
    EXPECT_EQ(attr.type, cudaMemoryTypeHost);
  }

  // Once Tensor goes out of scope, cudaFreeHost runs and active_bytes drops to 0
  EXPECT_EQ(pinned.active_bytes(), 0ULL);
}

// ============================================================================
// Task 0.3: SafetensorsFile & SafetensorsArchive (mmap -> CUDA Arena)
// ============================================================================

INFERSYS_TEST(Task03_SafetensorsMmapAndCudaLoad) {
  fs::path tmp_dir = fs::temp_directory_path() / "infersys_lab0_test";
  fs::create_directories(tmp_dir);
  fs::path st_path = tmp_dir / "tiny.safetensors";

  // Build synthetic payload: w0 = 6 FP32 values (24B), w1 = 8 INT8 values (8B)
  std::vector<float> w0_host = {1.5f, -2.25f, 3.0f, 0.5f, -4.0f, 7.75f};
  std::vector<int8_t> w1_host = {10, -20, 30, -40, 50, -60, 70, -80};
  std::vector<uint8_t> payload(32);
  std::memcpy(payload.data(), w0_host.data(), 24);
  std::memcpy(payload.data() + 24, w1_host.data(), 8);

  std::string header =
      R"({"__metadata__":{"format":"pt"},)"
      R"("w0":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
      R"("w1":{"dtype":"I8","shape":[8],"data_offsets":[24,32]}})";
  write_synthetic_safetensors(st_path, header, payload);

  SafetensorsArchive archive(st_path.string());
  EXPECT_EQ(archive.shard_count(), 1ULL);
  EXPECT_TRUE(archive.has_tensor("w0"));
  EXPECT_TRUE(archive.has_tensor("w1"));
  EXPECT_EQ(archive.total_weight_bytes(), 32ULL);

  // Verify zero-copy host pointer matches payload directly
  const float* mmap_w0 = static_cast<const float*>(archive.tensor_host_ptr("w0"));
  for (size_t i = 0; i < w0_host.size(); ++i) {
    EXPECT_EQ(mmap_w0[i], w0_host[i]);
  }

  // Load into GPU arena and read back to host for bit-exact verification
  CudaArenaAllocator arena(1024 * 1024, 0);
  auto weights = archive.load_all_to_cuda(arena);
  EXPECT_EQ(weights.size(), 2ULL);

  std::vector<float> w0_readback(6);
  weights.at("w0").copy_to_host(w0_readback.data(), 24);
  for (size_t i = 0; i < 6; ++i) {
    EXPECT_EQ(w0_readback[i], w0_host[i]);
  }

  std::vector<int8_t> w1_readback(8);
  weights.at("w1").copy_to_host(w1_readback.data(), 8);
  for (size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(w1_readback[i], w1_host[i]);
  }

  // Corrupted file (data_offsets exceeds file_size) must throw cleanly without leaking fd
  fs::path bad_path = tmp_dir / "bad.safetensors";
  std::string bad_header = R"({"bad":{"dtype":"F32","shape":[100],"data_offsets":[0,400]}})";
  write_synthetic_safetensors(bad_path, bad_header, payload);
  EXPECT_THROW(SafetensorsFile(bad_path.string()));

  fs::remove_all(tmp_dir);
}

// ============================================================================
// Task 0.4: cuBLASLt Row-Major BF16 GEMM (trans_b = false & trans_b = true)
// ============================================================================

INFERSYS_TEST(Task04_CublasLtBf16Gemm) {
  CublasLtHandle handle;
  CudaArenaAllocator arena(16 * 1024 * 1024, 0);

  const int M = 4, K = 8, N = 6;
  std::vector<float> a_f32(M * K), b_f32(K * N), bt_f32(N * K);
  for (int i = 0; i < M * K; ++i) a_f32[i] = 0.25f * static_cast<float>((i % 7) - 3);
  for (int i = 0; i < K * N; ++i) b_f32[i] = 0.25f * static_cast<float>((i % 5) - 2);
  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K; ++k) {
      bt_f32[n * K + k] = b_f32[k * N + n];
    }
  }

  auto to_bf16 = [](const std::vector<float>& src) {
    std::vector<__nv_bfloat16> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = __float2bfloat16(src[i]);
    return dst;
  };
  auto a_bf16 = to_bf16(a_f32);
  auto b_bf16 = to_bf16(b_f32);
  auto bt_bf16 = to_bf16(bt_f32);

  Tensor A = arena.allocate_tensor({M, K}, DType::BF16);
  Tensor B = arena.allocate_tensor({K, N}, DType::BF16);
  Tensor BT = arena.allocate_tensor({N, K}, DType::BF16);
  Tensor C1 = arena.allocate_tensor({M, N}, DType::BF16);
  Tensor C2 = arena.allocate_tensor({M, N}, DType::BF16);

  A.copy_from_host(a_bf16.data(), a_bf16.size() * sizeof(__nv_bfloat16));
  B.copy_from_host(b_bf16.data(), b_bf16.size() * sizeof(__nv_bfloat16));
  BT.copy_from_host(bt_bf16.data(), bt_bf16.size() * sizeof(__nv_bfloat16));

  // Case 1: C1 = A @ B  (trans_b = false)
  cublaslt_bf16_gemm(handle, A, B, C1, /*trans_b=*/false);
  // Case 2: C2 = A @ BT^T (trans_b = true, standard LLM Linear!)
  cublaslt_bf16_gemm(handle, A, BT, C2, /*trans_b=*/true);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> c1_host(M * N), c2_host(M * N);
  C1.copy_to_host(c1_host.data(), c1_host.size() * sizeof(__nv_bfloat16));
  C2.copy_to_host(c2_host.data(), c2_host.size() * sizeof(__nv_bfloat16));

  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float ref = 0.0f;
      for (int k = 0; k < K; ++k) {
        ref += __bfloat162float(a_bf16[m * K + k]) *
               __bfloat162float(b_bf16[k * N + n]);
      }
      EXPECT_NEAR(__bfloat162float(c1_host[m * N + n]), ref, 1e-2f);
      EXPECT_NEAR(__bfloat162float(c2_host[m * N + n]), ref, 1e-2f);
    }
  }
}

int main(int argc, char** argv) {
  std::string filter = (argc > 1) ? argv[1] : "";
  return infersys::test::run_all_tests(filter);
}
