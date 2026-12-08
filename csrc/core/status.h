#pragma once

#include <sstream>
#include <stdexcept>
#include <string>

namespace infersys {

class NotImplementedError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

}  // namespace infersys

#define INFERSYS_THROW(msg)                                                   \
  do {                                                                        \
    std::ostringstream _infersys_oss;                                         \
    _infersys_oss << "[InferSys Error] " << __FILE__ << ":" << __LINE__       \
                  << " (" << __func__ << "): " << msg;                        \
    throw std::runtime_error(_infersys_oss.str());                            \
  } while (0)

#define INFERSYS_CHECK(cond, msg)                                             \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::ostringstream _infersys_oss;                                       \
      _infersys_oss << "[InferSys Check Failed] " << #cond << " at "          \
                    << __FILE__ << ":" << __LINE__ << " (" << __func__        \
                    << "): " << msg;                                          \
      throw std::runtime_error(_infersys_oss.str());                          \
    }                                                                         \
  } while (0)

#define INFERSYS_TODO(lab_tag, msg)                                           \
  do {                                                                        \
    std::ostringstream _infersys_oss;                                         \
    _infersys_oss << "[TODO " << (lab_tag) << "] " << __FILE__ << ":"         \
                  << __LINE__ << " (" << __func__ << "): " << msg;            \
    throw ::infersys::NotImplementedError(_infersys_oss.str());               \
  } while (0)
