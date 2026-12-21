#pragma once

#include <array>
#include <cstdint>
#include <string_view>

namespace seppia::gguf {
class File;
}

namespace seppia::models::mistral5 {

inline constexpr std::string_view k_arch_name = "mistral5";
inline constexpr int k_max_blocks = 96;

enum class Mixer : uint8_t { none, gdp, attn };
enum class Ffn : uint8_t { none, dense, moe };

struct Block {
    Mixer mixer = Mixer::none;
    Ffn ffn = Ffn::none;
    int slot = -1;
};

struct Arch {
    int hidden = 0;
    int vocab = 0;
    int blocks = 0;
    std::array<Block, k_max_blocks> block{};
    int num_attn = 0;
    int num_gdp = 0;

    int wide = 0;
    float max_forget = 0.0f;
    float rms_eps = 1e-5f;

    int heads = 0;
    int kv_heads = 0;
    int head_dim = 0;

    int gdp_heads = 0;
    int gdp_qk_dim = 0;
    int gdp_v_dim = 0;
    int gdp_conv = 0;
    int gdp_householder = 0;
    float gdp_decay_floor = 0.0f;

    int ff_dense = 0;
    int experts = 0;
    int top_k = 0;
    int latent = 0;
    int ff_expert = 0;
    float routed_scale = 1.0f;
    bool router_bias_logit = false;
    float sqrelu_clamp = 0.0f;

    int dsa_heads = 0;
    int dsa_dim = 0;
    int dsa_top_k = 0;

    int mtp_layers = 0;
    int ctx_tokens = 0;

    constexpr int q_dim() const noexcept { return heads * head_dim; }
    constexpr int kv_dim() const noexcept { return kv_heads * head_dim; }
    constexpr int gdp_q_dim() const noexcept { return gdp_heads * gdp_qk_dim; }
    constexpr int gdp_k_dim() const noexcept { return gdp_householder * gdp_q_dim(); }
    constexpr int gdp_out_dim() const noexcept { return gdp_heads * gdp_v_dim; }
    constexpr int gdp_v_in_dim() const noexcept { return gdp_householder * gdp_out_dim(); }
    constexpr std::size_t gdp_state_floats() const noexcept {
        return static_cast<std::size_t>(gdp_heads) * gdp_qk_dim * gdp_v_dim;
    }
    constexpr int conv_taps() const noexcept { return gdp_conv - 1; }
};

Arch parse(const gguf::File& file);

}  // namespace seppia::models::mistral5
