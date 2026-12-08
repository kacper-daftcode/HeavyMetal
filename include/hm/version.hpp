#pragma once

#include <string_view>

namespace hm {

#ifndef HM_VERSION_STRING
#define HM_VERSION_STRING "0.2.0"
#endif

inline constexpr std::string_view kVersion = HM_VERSION_STRING;
inline constexpr std::string_view kServiceLabel = "com.heavymetal.server";

} // namespace hm
