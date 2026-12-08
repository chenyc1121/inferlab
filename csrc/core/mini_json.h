#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

#include "core/status.h"

namespace infersys {

// Lightweight zero-dependency JSON DOM used for Safetensors headers,
// model.safetensors.index.json, and HuggingFace config.json.
class JsonValue {
 public:
  using Array = std::vector<JsonValue>;
  using Object = std::unordered_map<std::string, JsonValue>;
  using Storage = std::variant<std::nullptr_t,
                               bool,
                               int64_t,
                               double,
                               std::string,
                               std::shared_ptr<Array>,
                               std::shared_ptr<Object>>;

  JsonValue() : data_(nullptr) {}
  explicit JsonValue(std::nullptr_t) : data_(nullptr) {}
  explicit JsonValue(bool v) : data_(v) {}
  explicit JsonValue(int64_t v) : data_(v) {}
  explicit JsonValue(double v) : data_(v) {}
  explicit JsonValue(std::string v) : data_(std::move(v)) {}
  explicit JsonValue(Array v)
      : data_(std::make_shared<Array>(std::move(v))) {}
  explicit JsonValue(Object v)
      : data_(std::make_shared<Object>(std::move(v))) {}

  bool is_null() const { return std::holds_alternative<std::nullptr_t>(data_); }
  bool is_bool() const { return std::holds_alternative<bool>(data_); }
  bool is_int() const { return std::holds_alternative<int64_t>(data_); }
  bool is_double() const { return std::holds_alternative<double>(data_); }
  bool is_number() const { return is_int() || is_double(); }
  bool is_string() const { return std::holds_alternative<std::string>(data_); }
  bool is_array() const {
    return std::holds_alternative<std::shared_ptr<Array>>(data_);
  }
  bool is_object() const {
    return std::holds_alternative<std::shared_ptr<Object>>(data_);
  }

  bool as_bool() const {
    INFERSYS_CHECK(is_bool(), "JsonValue is not a bool");
    return std::get<bool>(data_);
  }

  int64_t as_int() const {
    INFERSYS_CHECK(is_int(), "JsonValue is not an integer");
    return std::get<int64_t>(data_);
  }

  double as_double() const {
    if (is_double()) return std::get<double>(data_);
    if (is_int()) return static_cast<double>(std::get<int64_t>(data_));
    INFERSYS_THROW("JsonValue is not a number");
  }

  const std::string& as_string() const {
    INFERSYS_CHECK(is_string(), "JsonValue is not a string");
    return std::get<std::string>(data_);
  }

  const Array& as_array() const {
    INFERSYS_CHECK(is_array(), "JsonValue is not an array");
    return *std::get<std::shared_ptr<Array>>(data_);
  }

  const Object& as_object() const {
    INFERSYS_CHECK(is_object(), "JsonValue is not an object");
    return *std::get<std::shared_ptr<Object>>(data_);
  }

  bool contains(const std::string& key) const {
    if (!is_object()) return false;
    return as_object().count(key) > 0;
  }

  const JsonValue& at(const std::string& key) const {
    const auto& obj = as_object();
    auto it = obj.find(key);
    INFERSYS_CHECK(it != obj.end(), "JSON key not found: '" << key << "'");
    return it->second;
  }

 private:
  Storage data_;
};

// Parse a UTF-8 JSON document into a JsonValue tree.
JsonValue parse_json(std::string_view input);

}  // namespace infersys
