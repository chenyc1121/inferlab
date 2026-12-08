#include "core/mini_json.h"

#include <cctype>
#include <cstdlib>

namespace infersys {
namespace {

class JsonParser {
 public:
  explicit JsonParser(std::string_view src) : src_(src), pos_(0) {}

  JsonValue parse() {
    skip_ws();
    JsonValue val = parse_value();
    skip_ws();
    INFERSYS_CHECK(pos_ == src_.size(),
                   "Trailing characters after JSON document at byte " << pos_);
    return val;
  }

 private:
  void skip_ws() {
    while (pos_ < src_.size() &&
           (src_[pos_] == ' ' || src_[pos_] == '\t' || src_[pos_] == '\n' ||
            src_[pos_] == '\r')) {
      ++pos_;
    }
  }

  char peek() const {
    INFERSYS_CHECK(pos_ < src_.size(), "Unexpected end of JSON input");
    return src_[pos_];
  }

  char get() {
    char c = peek();
    ++pos_;
    return c;
  }

  void expect(char expected) {
    char c = get();
    INFERSYS_CHECK(c == expected, "Expected '" << expected << "' but got '"
                                               << c << "' at byte " << pos_);
  }

  JsonValue parse_value() {
    skip_ws();
    char c = peek();
    if (c == '{') return parse_object();
    if (c == '[') return parse_array();
    if (c == '"') return JsonValue(parse_string());
    if (c == 't' || c == 'f') return parse_bool();
    if (c == 'n') return parse_null();
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return parse_number();
    }
    INFERSYS_THROW("Unexpected character '" << c << "' at byte " << pos_);
  }

  JsonValue parse_object() {
    expect('{');
    skip_ws();
    JsonValue::Object obj;
    if (peek() == '}') {
      ++pos_;
      return JsonValue(std::move(obj));
    }
    while (true) {
      skip_ws();
      std::string key = parse_string();
      skip_ws();
      expect(':');
      JsonValue val = parse_value();
      obj.emplace(std::move(key), std::move(val));
      skip_ws();
      char next = get();
      if (next == '}') break;
      INFERSYS_CHECK(next == ',',
                     "Expected ',' or '}' in JSON object at byte " << pos_);
    }
    return JsonValue(std::move(obj));
  }

  JsonValue parse_array() {
    expect('[');
    skip_ws();
    JsonValue::Array arr;
    if (peek() == ']') {
      ++pos_;
      return JsonValue(std::move(arr));
    }
    while (true) {
      arr.push_back(parse_value());
      skip_ws();
      char next = get();
      if (next == ']') break;
      INFERSYS_CHECK(next == ',',
                     "Expected ',' or ']' in JSON array at byte " << pos_);
    }
    return JsonValue(std::move(arr));
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (pos_ < src_.size()) {
      char c = get();
      if (c == '"') return out;
      if (c == '\\') {
        char esc = get();
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            INFERSYS_CHECK(pos_ + 4 <= src_.size(), "Incomplete \\u escape");
            unsigned int code = 0;
            for (int i = 0; i < 4; ++i) {
              char h = get();
              code <<= 4;
              if (h >= '0' && h <= '9') code |= (h - '0');
              else if (h >= 'a' && h <= 'f') code |= (h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') code |= (h - 'A' + 10);
              else INFERSYS_THROW("Invalid hex digit in \\u escape");
            }
            if (code < 0x80) {
              out.push_back(static_cast<char>(code));
            } else if (code < 0x800) {
              out.push_back(static_cast<char>(0xC0 | (code >> 6)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            } else {
              out.push_back(static_cast<char>(0xE0 | (code >> 12)));
              out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
              out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
            }
            break;
          }
          default:
            INFERSYS_THROW("Invalid escape sequence \\" << esc);
        }
      } else {
        out.push_back(c);
      }
    }
    INFERSYS_THROW("Unterminated JSON string");
  }

  JsonValue parse_bool() {
    if (src_.substr(pos_, 4) == "true") {
      pos_ += 4;
      return JsonValue(true);
    }
    if (src_.substr(pos_, 5) == "false") {
      pos_ += 5;
      return JsonValue(false);
    }
    INFERSYS_THROW("Invalid boolean token at byte " << pos_);
  }

  JsonValue parse_null() {
    if (src_.substr(pos_, 4) == "null") {
      pos_ += 4;
      return JsonValue(nullptr);
    }
    INFERSYS_THROW("Invalid null token at byte " << pos_);
  }

  JsonValue parse_number() {
    size_t start = pos_;
    bool is_float = false;
    if (src_[pos_] == '-') ++pos_;
    while (pos_ < src_.size() &&
           std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
      ++pos_;
    }
    if (pos_ < src_.size() && src_[pos_] == '.') {
      is_float = true;
      ++pos_;
      while (pos_ < src_.size() &&
             std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
        ++pos_;
      }
    }
    if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
        ++pos_;
      }
      while (pos_ < src_.size() &&
             std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
        ++pos_;
      }
    }
    std::string token(src_.substr(start, pos_ - start));
    if (is_float) {
      char* endp = nullptr;
      double val = std::strtod(token.c_str(), &endp);
      INFERSYS_CHECK(endp == token.c_str() + token.size(),
                     "Invalid float token: " << token);
      return JsonValue(val);
    }
    char* endp = nullptr;
    long long val = std::strtoll(token.c_str(), &endp, 10);
    INFERSYS_CHECK(endp == token.c_str() + token.size(),
                   "Invalid integer token: " << token);
    return JsonValue(static_cast<int64_t>(val));
  }

  std::string_view src_;
  size_t pos_;
};

}  // namespace

JsonValue parse_json(std::string_view input) {
  JsonParser parser(input);
  return parser.parse();
}

}  // namespace infersys
