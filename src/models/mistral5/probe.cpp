#include "models/mistral5/probe.h"

#include "core/host/gguf.h"
#include "models/common/probe_helpers.h"
#include "models/mistral5/arch.h"
#include "models/mistral5/prompt_format.h"

namespace seppia::models::mistral5 {
namespace {

bool matches_arch(std::string_view lower_arch) noexcept { return lower_arch == k_arch_name; }

void parse_gguf(const gguf::File& file, std::string_view, ModelConfig& cfg) {
    const Arch a = parse(file);
    cfg.hidden = a.hidden;
    cfg.num_layers = a.blocks;
    cfg.num_visits = a.blocks;
    cfg.full_visits = a.num_attn;
    cfg.sliding_visits = 0;
    cfg.q_heads = a.heads;
    cfg.kv_heads = a.kv_heads;
    cfg.head_dim = a.head_dim;
    cfg.inter_size = a.ff_expert;
    cfg.shared_inter_size = a.ff_expert;
    cfg.experts = a.experts;
    cfg.top_k = a.top_k;
    cfg.vocab_size = a.vocab;
    cfg.vocab_padded = a.vocab;
    cfg.gdn_k_heads = a.gdp_heads;
    cfg.gdn_v_heads = a.gdp_heads;
    cfg.gdn_head_dim = a.gdp_qk_dim;
    cfg.gdn_conv_k = a.gdp_conv;
    cfg.indexer_q_heads = a.dsa_heads;
    cfg.indexer_head_dim = a.dsa_dim;
    cfg.indexer_budget = a.dsa_top_k;
    cfg.rms_norm_eps = a.rms_eps;
    cfg.rotary_dim = 0;
    cfg.has_mtp = a.mtp_layers > 0;
}

}  // namespace

const Family& family() noexcept {
    static constexpr Family k_family{
        .id = ArchFamily::mistral5,
        .name = "mistral5",
        .matches_arch = &matches_arch,
        .default_config = nullptr,
        .parse_json = nullptr,
        .parse_gguf = &parse_gguf,
        .chat_dialect = &chat_dialect,
    };
    return k_family;
}

}  // namespace seppia::models::mistral5
