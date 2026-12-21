#include "models/mistral5/prompt_format.h"

namespace seppia::models::mistral5 {
namespace {

constexpr std::string_view k_tekken_template = R"TMPL(<s>
{%- set ns = namespace(open=false) -%}
{%- for message in messages -%}
{%- if message.role == 'system' -%}
{%- if ns.open -%}{{ '\n\n' }}{%- else -%}[SYSTEM_PROMPT]{%- set ns.open = true -%}{%- endif -%}
{%- if message.content is string -%}{{ message.content }}
{%- elif message.content -%}{%- for part in message.content -%}{%- if part.type == 'text' -%}{{ part.text }}{%- endif -%}{%- endfor -%}
{%- endif -%}
{%- endif -%}
{%- endfor -%}
{%- if ns.open -%}[/SYSTEM_PROMPT]{%- endif -%}
{%- if tools -%}[AVAILABLE_TOOLS]{{ tools | tojson }}[/AVAILABLE_TOOLS]{%- endif -%}
{%- if enable_thinking -%}[MODEL_SETTINGS]{"reasoning_effort": "{{ 'max' if reasoning_effort == 'xhigh' else reasoning_effort }}"}[/MODEL_SETTINGS]{%- endif -%}
{%- for message in messages -%}
{%- if message.role == 'user' or message.role == 'tool' -%}
{{- '[INST]' if message.role == 'user' else '[TOOL_RESULTS]' -}}
{%- if message.content is string -%}{{ message.content }}
{%- elif message.content -%}{%- for part in message.content -%}{%- if part.type == 'text' -%}{{ part.text }}{%- endif -%}{%- endfor -%}
{%- endif -%}
{{- '[/INST]' if message.role == 'user' else '[/TOOL_RESULTS]' -}}
{%- elif message.role == 'assistant' -%}
{%- if message.reasoning_content -%}[THINK]{{ message.reasoning_content }}[/THINK]{%- endif -%}
{%- if message.content is string -%}{{ message.content }}
{%- elif message.content -%}{%- for part in message.content -%}{%- if part.type == 'text' -%}{{ part.text }}{%- endif -%}{%- endfor -%}
{%- endif -%}
{%- if message.tool_calls -%}
{%- for call in message.tool_calls -%}
{%- set fn = call.function if call.function is defined else call -%}
[TOOL_CALLS]{{ fn.name }}[ARGS]{{ fn.arguments if fn.arguments is string else (fn.arguments | tojson) }}
{%- endfor -%}
{%- endif -%}
</s>
{%- endif -%}
{%- endfor -%}
{%- if enable_thinking and add_generation_prompt -%}[THINK]{%- endif -%})TMPL";

}  // namespace

const text::ChatDialect& chat_dialect() noexcept {
    static constexpr text::ChatDialect k_dialect{
        .name = "mistral_tekken",
        .framing = text::ChatFraming::inline_tags,
        .effort_policy = text::EffortPolicy::quantized_four_tier,
        .strip_generation_tags = true,
        .require_template = true,
        .add_generation_prompt = true,
        .normalize_content_parts = true,
        .trim_stream_text = true,
        .probe_token = k_inst_open,
        .probe_token_alt = k_inst_close,
        .turn_open = {},
        .turn_close = {},
        .text_channel = {},
        .thinking_channel = {},
        .tool_json_channel = {},
        .tool_text_channel = {},
        .tool_error_channel = {},
        .think_open = k_think_open,
        .think_close = k_think_close,
        .tool_open = k_tool_calls,
        .tool_close = {},
        .tool_args = k_tool_args,
        .required_stops = {k_eos},
        .optional_stops = {},
        .grammar_hard_stops = {},
        .image_placeholder = k_image,
        .fallback_image_placeholder_id = k_image_token_id,
        .fallback_template = k_tekken_template,
        .close_think_when_off = false,
    };
    return k_dialect;
}

}  // namespace seppia::models::mistral5
