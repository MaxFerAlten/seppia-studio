#pragma once
// Local clangd shim — stand-in for the CMake-GENERATED serve/web_ui.h
// (cmake/GenerateWebUI.cmake bakes web/index.html into k_web_ui_html at
// build time; the generated file only exists in a build directory).
// Parse-only: an empty string_view keeps src/serve/http.cpp checkable
// locally. The real build generates the genuine header.
#include <string_view>

namespace seppia::serve {
inline constexpr std::string_view k_web_ui_html{};
}  // namespace seppia::serve