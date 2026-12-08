cmake_minimum_required(VERSION 3.24)
project(infersys LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Default to NVIDIA A100 (sm_80); override with -DCMAKE_CUDA_ARCHITECTURES=...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 80)
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# Core C++20/CUDA library (Stage 1 Labs 0-5 + Stage 2 Labs 6-9, zero libtorch dependency)
add_library(infersys_core STATIC
  # Lab 0: Core Runtime, Memory, Safetensors & cuBLASLt BF16 GEMM
  csrc/core/mini_json.cc
  csrc/core/tensor.cc
  csrc/core/allocator.cc
  csrc/core/safetensors.cc
  csrc/kernels/gemm.cu
  # Lab 1: Qwen3 Dense Model & Baseline CUDA Kernels
  csrc/quant/bf16_linear.cc
  csrc/kernels/elementwise.cu
  csrc/kernels/attention_naive.cu
  csrc/kernels/sampling.cu
  csrc/models/qwen3_config.cc
  csrc/models/qwen3.cc
  # Lab 2: PagedKVPool, HybridStateManager & PagedAttention Kernels
  csrc/state/paged_kv_pool.cc
  csrc/state/state_manager.cc
  csrc/kernels/paged_attention.cu
  # Lab 3: RadixPrefixCache, Continuous Batching / Chunked Prefill Scheduler & LLMEngine
  csrc/state/radix_cache.cc
  csrc/scheduler/scheduler.cc
  csrc/engine/llm_engine.cc
  # Lab 4: Fused Kernels & Bucketed CudaGraphRunner
  csrc/kernels/fused_ops.cu
  csrc/engine/cuda_graph_runner.cc
  # Lab 5: SM80 W8A8 INT8 Tensor Core Quantization
  csrc/kernels/w8a8_kernels.cu
  csrc/quant/w8a8_linear.cc
  # Lab 6: Qwen4 Config, Hybrid Recurrent & QSA State Pools, GDN & QSA Kernels
  csrc/models/qwen4_config.cc
  csrc/state/recurrent_state_pool.cc
  csrc/kernels/qwen4_attention.cu
  # Lab 7: Fine-Grained 256-Expert W8A8 MoE, Hyper-Connections & Qwen4TextModel
  csrc/kernels/moe_kernels.cu
  csrc/models/qwen4.cc
  # Lab 8: Zero-VRAM Host mmap EngramPrefetcher & Dual-Stream PLE Injection
  csrc/engine/engram_prefetcher.cc
  csrc/kernels/ple_kernels.cu
  # Lab 9: Native MTP Speculative Decoding & Hybrid Recurrent Rollback
  csrc/engine/mtp_speculative_runner.cc
)

target_include_directories(infersys_core PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

target_link_libraries(infersys_core PUBLIC
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  Threads::Threads
)

target_compile_options(infersys_core PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

# Python nanobind extension module (_infersys)
option(INFERSYS_BUILD_PYTHON "Build nanobind Python bindings" ON)
if(INFERSYS_BUILD_PYTHON)
  find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
    RESULT_VARIABLE nanobind_rc
  )
  if(NOT nanobind_rc EQUAL 0)
    message(FATAL_ERROR "nanobind not found in ${Python_EXECUTABLE}. Run: pip install nanobind")
  endif()
  find_package(nanobind CONFIG REQUIRED)

  nanobind_add_module(_infersys
    csrc/bindings/pybind_module.cc
  )
  target_link_libraries(_infersys PRIVATE infersys_core)
  set_target_properties(_infersys PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/infersys"
  )
endif()

# C++ Lab Unit Tests (Stage 1: Labs 0 - 5, Stage 2: Labs 6 - 9)
enable_testing()

foreach(LAB_IDX IN ITEMS 0 1 2 3 4 5 6 7 8 9)
  set(TEST_TARGET "test_lab${LAB_IDX}_cpp")
  add_executable(${TEST_TARGET}
    "tests/lab${LAB_IDX}/test_lab${LAB_IDX}_cpp.cc"
  )
  target_include_directories(${TEST_TARGET} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/tests
  )
  target_link_libraries(${TEST_TARGET} PRIVATE infersys_core)
  add_test(NAME "lab${LAB_IDX}_cpp" COMMAND ${TEST_TARGET})
endforeach()
