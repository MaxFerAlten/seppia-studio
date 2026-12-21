#include "models/mistral5/arch.h"

#include "core/host/gguf.h"

#include <stdexcept>
#include <string>

namespace seppia::models::mistral5 {
namespace {

std::string key_of(std::string_view suffix) {
    return std::string(k_arch_name) + "." + std::string(suffix);
}

int need_int(const gguf::File& file, std::string_view suffix) {
    const std::string key = key_of(suffix);
    if (const auto v = file.kv_u64(key)) return static_cast<int>(*v);
    if (const auto v = file.kv_i64(key)) return static_cast<int>(*v);
    throw std::invalid_argument("mistral5: missing GGUF key " + key);
}

int opt_int(const gguf::File& file, std::string_view suffix, int fallback) {
    const std::string key = key_of(suffix);
    if (const auto v = file.kv_u64(key)) return static_cast<int>(*v);
    if (const auto v = file.kv_i64(key)) return static_cast<int>(*v);
    return fallback;
}

float opt_float(const gguf::File& file, std::string_view suffix, float fallback) {
    if (const auto v = file.kv_f64(key_of(suffix))) return static_cast<float>(*v);
    return fallback;
}

void parse_pattern(std::string_view pattern, Arch& a) {
    int n = 0;
    for (std::size_t pos = 0; pos < pattern.size();) {
        if (n >= k_max_blocks) throw std::invalid_argument("mistral5: hybrid_layer_pattern too long");
        Block& b = a.block[static_cast<std::size_t>(n)];
        const char ch = pattern[pos];
        if (ch == 'M' || ch == '*') {
            b.mixer = ch == 'M' ? Mixer::gdp : Mixer::attn;
            b.slot = ch == 'M' ? a.num_gdp++ : a.num_attn++;
            const bool moe = pos + 1 < pattern.size() && pattern[pos + 1] == 'E';
            b.ffn = moe ? Ffn::moe : Ffn::none;
            pos += moe ? 2 : 1;
        } else if (ch == '-') {
            b.ffn = Ffn::dense;
            ++pos;
        } else {
            throw std::invalid_argument(std::string("mistral5: invalid char '") + ch +
                                        "' in hybrid_layer_pattern");
        }
        ++n;
    }
    a.blocks = n;
}

void validate(const Arch& a) {
    const bool ok = a.hidden > 0 && a.hidden % 128 == 0 && a.wide >= 1 && a.wide <= 8 &&
                    a.heads > 0 && a.kv_heads == 1 && a.head_dim == 256 && a.gdp_qk_dim == 128 &&
                    a.gdp_v_dim == 64 && a.gdp_householder == 3 && a.gdp_conv == 4 &&
                    a.experts > 0 && a.experts <= 512 && a.top_k > 0 && a.top_k <= 16 &&
                    a.latent % 128 == 0 && a.ff_expert % 128 == 0 && a.ff_dense % 128 == 0 &&
                    (a.dsa_heads == 0 || a.dsa_dim == 128) && a.mtp_layers <= 1;
    if (!ok) throw std::invalid_argument("mistral5: unsupported model configuration");
}

}  // namespace

Arch parse(const gguf::File& file) {
    const auto arch = file.kv_string("general.architecture");
    if (!arch || *arch != k_arch_name) throw std::invalid_argument("mistral5: not a mistral5 GGUF");
    Arch a;
    a.hidden = need_int(file, "embedding_length");
    a.wide = need_int(file, "wide_residual.count");
    a.max_forget = opt_float(file, "wide_residual.max_forget", 0.0f);
    a.rms_eps = opt_float(file, "attention.layer_norm_rms_epsilon", 1e-5f);
    a.heads = need_int(file, "attention.head_count");
    a.kv_heads = need_int(file, "attention.head_count_kv");
    a.head_dim = opt_int(file, "attention.key_length", a.hidden / a.heads);
    a.gdp_heads = need_int(file, "gdp.v_head_count");
    if (need_int(file, "gdp.qk_head_count") != a.gdp_heads) {
        throw std::invalid_argument("mistral5: grouped GDP heads are not supported");
    }
    a.gdp_qk_dim = need_int(file, "gdp.qk_head_dim");
    a.gdp_v_dim = need_int(file, "gdp.v_head_dim");
    a.gdp_conv = need_int(file, "gdp.conv_kernel");
    a.gdp_householder = need_int(file, "gdp.num_householder");
    a.gdp_decay_floor = opt_float(file, "gdp.decay_lower_bound", 0.0f);
    a.ff_dense = need_int(file, "feed_forward_length");
    a.experts = need_int(file, "expert_count");
    a.top_k = need_int(file, "expert_used_count");
    a.latent = need_int(file, "expert_latent_dim");
    a.ff_expert = need_int(file, "expert_feed_forward_length");
    a.routed_scale = opt_float(file, "expert_weight_scale", 1.0f);
    const auto bias = file.kv_string(key_of("router_bias_space"));
    a.router_bias_logit = bias.has_value() && *bias == "logit";
    a.sqrelu_clamp = opt_float(file, "squared_relu_tanh_clamp_scale", 0.0f);
    a.dsa_heads = opt_int(file, "dsa.head_count", 0);
    a.dsa_dim = opt_int(file, "dsa.head_dim", 0);
    a.dsa_top_k = opt_int(file, "dsa.top_k", 0);
    a.mtp_layers = opt_int(file, "nextn_predict_layers", 0);
    a.ctx_tokens = opt_int(file, "context_length", 0);
    if (const auto* toks = file.kv_string_array("tokenizer.ggml.tokens")) {
        a.vocab = static_cast<int>(toks->size());
    }
    const auto pattern = file.kv_string(key_of("hybrid_layer_pattern"));
    if (!pattern || pattern->empty()) throw std::invalid_argument("mistral5: missing hybrid_layer_pattern");
    parse_pattern(*pattern, a);
    if (a.blocks != need_int(file, "block_count")) {
        throw std::invalid_argument("mistral5: block_count does not match hybrid_layer_pattern");
    }
    validate(a);
    return a;
}

}  // namespace seppia::models::mistral5
