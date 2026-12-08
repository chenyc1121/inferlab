#pragma once

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "core/status.h"

namespace infersys::test {

template <typename T>
void format_value(std::ostream& os, const T& val) {
  if constexpr (std::is_enum_v<T>) {
    os << static_cast<long long>(val);
  } else {
    os << val;
  }
}

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> cases;
  return cases;
}

struct Registrar {
  Registrar(std::string name, std::function<void()> fn) {
    registry().push_back(TestCase{std::move(name), std::move(fn)});
  }
};

class AssertionFailure : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

inline int run_all_tests(const std::string& filter = "") {
  int passed = 0;
  int todo = 0;
  int failed = 0;

  for (const auto& tc : registry()) {
    if (!filter.empty() && tc.name.find(filter) == std::string::npos) {
      continue;
    }
    try {
      tc.fn();
      std::cout << "[ PASS ] " << tc.name << "\n";
      ++passed;
    } catch (const infersys::NotImplementedError& e) {
      std::cout << "[ TODO ] " << tc.name << "\n"
                << "         " << e.what() << "\n";
      ++todo;
    } catch (const std::exception& e) {
      std::cout << "[ FAIL ] " << tc.name << "\n"
                << "         " << e.what() << "\n";
      ++failed;
    }
  }

  std::cout << "\nSummary: " << passed << " passed, " << todo << " todo, "
            << failed << " failed (total " << (passed + todo + failed) << ")\n";
  return (failed == 0 && todo == 0) ? 0 : 1;
}

}  // namespace infersys::test

#define INFERSYS_TEST(test_name)                                                \
  static void test_fn_##test_name();                                            \
  static ::infersys::test::Registrar test_reg_##test_name(#test_name,           \
                                                          test_fn_##test_name); \
  static void test_fn_##test_name()

#define EXPECT_TRUE(cond)                                                       \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::ostringstream _oss;                                                  \
      _oss << __FILE__ << ":" << __LINE__ << " EXPECT_TRUE failed: " << #cond;  \
      throw ::infersys::test::AssertionFailure(_oss.str());                     \
    }                                                                           \
  } while (0)

#define EXPECT_EQ(a, b)                                                         \
  do {                                                                          \
    auto _va = (a);                                                             \
    auto _vb = (b);                                                             \
    if (!(_va == _vb)) {                                                        \
      std::ostringstream _oss;                                                  \
      _oss << __FILE__ << ":" << __LINE__ << " EXPECT_EQ failed: " << #a        \
           << " (";                                                             \
      ::infersys::test::format_value(_oss, _va);                                \
      _oss << ") != " << #b << " (";                                            \
      ::infersys::test::format_value(_oss, _vb);                                \
      _oss << ")";                                                              \
      throw ::infersys::test::AssertionFailure(_oss.str());                     \
    }                                                                           \
  } while (0)

#define EXPECT_NEAR(a, b, tol)                                                  \
  do {                                                                          \
    double _va = static_cast<double>(a);                                        \
    double _vb = static_cast<double>(b);                                        \
    if (std::fabs(_va - _vb) > static_cast<double>(tol)) {                      \
      std::ostringstream _oss;                                                  \
      _oss << __FILE__ << ":" << __LINE__ << " EXPECT_NEAR failed: |" << _va    \
           << " - " << _vb << "| > " << (tol);                                  \
      throw ::infersys::test::AssertionFailure(_oss.str());                     \
    }                                                                           \
  } while (0)

#define EXPECT_THROW(expr)                                                      \
  do {                                                                          \
    bool _threw = false;                                                        \
    try {                                                                       \
      (void)(expr);                                                             \
    } catch (const ::infersys::NotImplementedError&) {                          \
      throw;                                                                    \
    } catch (const std::exception&) {                                           \
      _threw = true;                                                            \
    }                                                                           \
    if (!_threw) {                                                              \
      std::ostringstream _oss;                                                  \
      _oss << __FILE__ << ":" << __LINE__ << " EXPECT_THROW failed: " << #expr; \
      throw ::infersys::test::AssertionFailure(_oss.str());                     \
    }                                                                           \
  } while (0)
