#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "core/status.h"

namespace infersys {

enum class DType : uint8_t {
  BF16 = 0,
  FP16 = 1,
  FP32 = 2,
  INT8 = 3,
  INT32 = 4,
  INT64 = 5,
};

enum class DeviceType : uint8_t {
  CPU = 0,
  CUDA = 1,
};

inline size_t dtype_size(DType dtype) {
  switch (dtype) {
    case DType::BF16:
    case DType::FP16:
      return 2;
    case DType::FP32:
    case DType::INT32:
      return 4;
    case DType::INT8:
      return 1;
    case DType::INT64:
      return 8;
  }
  INFERSYS_THROW("Unsupported DType: " << static_cast<int>(dtype));
}

inline const char* dtype_name(DType dtype) {
  switch (dtype) {
    case DType::BF16:
      return "BF16";
    case DType::FP16:
      return "FP16";
    case DType::FP32:
      return "FP32";
    case DType::INT8:
      return "INT8";
    case DType::INT32:
      return "INT32";
    case DType::INT64:
      return "INT64";
  }
  return "UNKNOWN";
}

inline const char* device_name(DeviceType device) {
  switch (device) {
    case DeviceType::CPU:
      return "CPU";
    case DeviceType::CUDA:
      return "CUDA";
  }
  return "UNKNOWN";
}

inline DType dtype_from_safetensors(const std::string& token) {
  if (token == "BF16") return DType::BF16;
  if (token == "F16") return DType::FP16;
  if (token == "F32") return DType::FP32;
  if (token == "I8") return DType::INT8;
  if (token == "I32") return DType::INT32;
  if (token == "I64") return DType::INT64;
  INFERSYS_THROW("Unsupported safetensors dtype string: '" << token << "'");
}

}  // namespace infersys
