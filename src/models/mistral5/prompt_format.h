#pragma once

#include "text/chat.h"

#include <cstdint>
#include <string_view>

namespace seppia::models::mistral5 {

inline constexpr std::string_view k_inst_open = "[INST]";
inline constexpr std::string_view k_inst_close = "[/INST]";
inline constexpr std::string_view k_eos = "</s>";
inline constexpr std::string_view k_think_open = "[THINK]";
inline constexpr std::string_view k_think_close = "[/THINK]";
inline constexpr std::string_view k_tool_calls = "[TOOL_CALLS]";
inline constexpr std::string_view k_tool_args = "[ARGS]";
inline constexpr std::string_view k_image = "[IMG]";
inline constexpr int32_t k_image_token_id = 10;

const text::ChatDialect& chat_dialect() noexcept;

}  // namespace seppia::models::mistral5
