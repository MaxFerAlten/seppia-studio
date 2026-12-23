#pragma once

#include "core/hip/arena.h"
#include "core/hip/heap.h"
#include "core/hip/memory.h"
#include "core/hip/stream.h"
#include "kernels/head_hip/head.h"
#include "models/common/graph.h"
#include "models/common/model.h"
#include "models/common/spec_helpers.h"
#include "models/mistral5/arch.h"
#include "nn/ctx.h"
#include "nn/head.h"
#include "seppia/bf16.h"
#include "seppia/draft.h"
#include "seppia/kv.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace seppia::models::mistral5 {

inline constexpr int k_prefill_chunk_tokens = 1024;
inline constexpr int k_grouped_moe_min_tokens = 96;
inline constexpr int k_max_verify_tokens = 2;
inline constexpr int k_page_tokens = 16;
inline constexpr std::size_t k_dsa_scores_budget_bytes = std::size_t{256} << 20;
inline constexpr std::size_t k_gemm_workspace_bytes = std::size_t{32} << 20;

struct Dense {
    const void* q8 = nullptr;
    const __nv_bfloat16* bf16 = nullptr;
    int rows = 0;
    int cols = 0;
    bool packed = false;
};

struct GdpWeights {
    Dense q{};
    Dense k{};
    Dense v{};
    Dense decay{};
    Dense beta{};
    Dense gate{};
    Dense out{};
    Dense in{};
    const float* q_conv = nullptr;
    const float* k_conv = nullptr;
    const float* v_conv = nullptr;
    const float* a_log = nullptr;
    const float* dt_bias = nullptr;
    const float* o_norm = nullptr;
};

struct AttnWeights {
    Dense q{};
    Dense k{};
    Dense v{};
    Dense o{};
    const float* idx_q_norm = nullptr;
    const float* idx_q_bias = nullptr;
    Dense idx_q{};
    Dense idx_k{};
    const float* idx_k_norm = nullptr;
    const float* idx_k_bias = nullptr;
    Dense idx_w{};
};

struct MoeWeights {
    const float* sc_read = nullptr;
    const float* sc_norm = nullptr;
    const float* gate = nullptr;
    const float* gate_bias = nullptr;
    Dense latent_down{};
    Dense latent_up{};
    const float* up_norm = nullptr;
    Dense shared_up{};
    Dense shared_down{};
    const void* up_experts = nullptr;
    const void* down_experts = nullptr;
};

struct WideGate {
    const float* read = nullptr;
    const float* write = nullptr;
    const float* retain = nullptr;
    const float* norm = nullptr;
};

struct BlockWeights {
    WideGate mixer_gate{};
    GdpWeights gdp{};
    AttnWeights attn{};
    WideGate ffn_gate{};
    Dense ffn_up{};
    Dense ffn_down{};
    MoeWeights moe{};
};

struct MtpWeights {
    bool present = false;
    const float* enorm = nullptr;
    const float* hnorm = nullptr;
    const float* head_norm = nullptr;
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    Dense eh_proj{};
    AttnWeights attn{};
    MoeWeights moe{};
};

struct Weights {
    hip::Heap heap;
    const void* embed_q8 = nullptr;
    Dense head{};
    const float* head_read = nullptr;
    const float* head_norm = nullptr;
    std::vector<BlockWeights> blocks;
    MtpWeights mtp{};
    uint64_t hash = 0;
    std::size_t resident_bytes = 0;
};

struct AttnCache {
    __nv_bfloat16* k = nullptr;
    __nv_bfloat16* v = nullptr;
    float* idx_k = nullptr;
};

struct GdpState {
    float* state = nullptr;
    float* q_hist = nullptr;
    float* k_hist = nullptr;
    float* v_hist = nullptr;
};

struct Scratch {
    float* wide = nullptr;
    float* normed = nullptr;
    float* rx = nullptr;
    float* u = nullptr;
    float* u_shared = nullptr;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* q_conv = nullptr;
    float* k_conv = nullptr;
    float* v_conv = nullptr;
    float* decay = nullptr;
    float* beta = nullptr;
    float* gate = nullptr;
    float* o = nullptr;
    float* o_normed = nullptr;
    float* idx_qin = nullptr;
    float* idx_q = nullptr;
    float* idx_k_raw = nullptr;
    float* idx_w = nullptr;
    float* scores = nullptr;
    int32_t* sel = nullptr;
    float* ffn_h = nullptr;
    float* router_logits = nullptr;
    int32_t* route_idx = nullptr;
    float* route_wts = nullptr;
    float* latent = nullptr;
    float* routed = nullptr;
    float* routed_normed = nullptr;
    float* moe_h = nullptr;
    float* moe_parts = nullptr;
    int32_t* lists = nullptr;
    int32_t* counts = nullptr;
    float* attn_partials = nullptr;
    __nv_bfloat16* act_bf16 = nullptr;
    void* gemm_ws = nullptr;
    int scores_rows = 0;
};

struct State {
    int max_ctx = 0;
    hip::Arena cache_arena;
    std::vector<AttnCache> attn;
    std::vector<GdpState> gdp;
    std::vector<GdpState> gdp_snap;
    AttnCache mtp_cache{};
    std::size_t gdp_bytes = 0;

    hip::Arena io_arena;
    int32_t* dev_tokens = nullptr;
    int32_t* dev_pos = nullptr;
    int32_t* dev_mtp_pos = nullptr;
    float* dev_logits = nullptr;
    float* dev_hidden = nullptr;
    float* dev_mtp_logits = nullptr;
    int32_t* dev_argmax = nullptr;
    void* head_scratch = nullptr;
    std::size_t head_scratch_bytes = 0;
    uint32_t* head_counters = nullptr;
    std::size_t head_counter_bytes = 0;
    PenaltyBuf penalty_buf{};
    uint32_t* dev_bitmask = nullptr;
    int bitmask_words = 0;
    int bitmask_stride_words = 0;

    hip::PinnedHost io_pinned;
    int32_t* host_tokens = nullptr;
    int32_t* host_pos = nullptr;
    int32_t* host_out_tokens = nullptr;
    uint32_t* host_bitmask = nullptr;

    hip::Arena prefill_arena;
    hip::Arena decode_arena;
    Scratch prefill{};
    Scratch decode{};

    int cur_pos = 0;
    int mtp_pos = 0;
    bool hidden_valid = false;
};

struct GraphKey {
    int tokens = 1;
    bool snapshot = false;
    bool mtp = false;
    bool operator==(const GraphKey&) const noexcept = default;
};

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const Arch& arch, Stream stream);

class Mistral5Runtime final : public ModelRuntime {
  public:
    Mistral5Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan);
    ~Mistral5Runtime() noexcept override;

    const ModelConfig& config() const noexcept override { return model_; }
    const gpu::Facts& facts() const noexcept override { return cfg_.facts; }
    const gpu::Paths& paths() const noexcept override { return cfg_.profile.precision.paths; }
    Stream stream() const noexcept override { return stream_.get(); }
    const edit::Plan& edit_plan() const noexcept override { return edit_plan_; }
    const weights::Policy& resolved_policy() const noexcept override { return policy_; }
    uint64_t model_hash() const noexcept override { return weights_->hash; }
    std::string_view family_name() const noexcept override { return "mistral5"; }
    std::string_view default_model_id() const noexcept override { return model_id_; }
    int vocab_size() const noexcept override { return arch_.vocab; }
    int max_ctx_tokens() const noexcept override { return state_->max_ctx; }
    kv::Format kv_format() const noexcept override { return kv::Format::bf16; }
    // The GDP recurrent state is not part of the paged KV cache and cannot be
    // restored on prefix reuse, so every request must prefill from position 0.
    bool supports_prefix_reuse() const noexcept override { return false; }
    bool supports_paged_solo_spec() const noexcept override { return true; }
    bool has_vision() const noexcept override { return false; }
    bool has_drafter() const noexcept override { return drafter_ != nullptr; }
    bool has_native_mtp() const noexcept override { return weights_->mtp.present; }
    bool has_width(int m) const noexcept override { return m >= 1 && m <= k_max_verify_tokens; }
    std::span<const int> verify_widths() const noexcept override { return verify_widths_; }

    draft::SharedWeights shared_drafter_weights() const noexcept override;
    std::unique_ptr<draft::Drafter> make_native_drafter(draft::Kind kind,
                                                        const draft::Settings& settings,
                                                        int max_ctx_tokens) override;
    void bind_drafter(draft::Drafter* drafter) override;
    BatchSpec batch_spec() const noexcept override;
    void init_batch_pool(const PoolConfig& cfg) override;
    void reset_state() override;
    void reset_slot(int32_t slot_id) override;
    void set_slot_modifiers(int32_t slot_id, const Sampling& sampling,
                            std::span<const int32_t> history_tokens) override;
    SlotSampleResult sample_slot_logits(int32_t slot_id, const SlotSampling& sampling,
                                        const uint32_t* bitmask_host = nullptr,
                                        int bitmask_stride_words = 0) override;
    BatchResult step_batch(const BatchRequest& req) override;

    void set_inputs(std::span<const int32_t> tokens, int position) override;
    const float* run_step(int m) override;
    const float* run_step_eager(int m) override;
    void run_greedy_step1() override;
    const float* decode_logits(int32_t token, int position) override;

    PrefillResult prefill(const PrefillRequest& req, draft::Drafter* drafter = nullptr) override;
    SpecStats run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                              const Sampling& sampling, std::span<const int32_t> stop_ids,
                              draft::Drafter& drafter,
                              const std::function<bool(std::span<const int32_t>)>& on_tokens,
                              CancelToken cancel, std::span<const int32_t> prompt_ids = {},
                              const SpecRoundHook* hook = nullptr) override;

    void copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const override;

  private:
    struct Pass {
        const Scratch* s = nullptr;
        int tokens = 0;
        int pos0 = 0;
        const int32_t* pos_dev = nullptr;
        bool snapshot = false;
    };

    void allocate_state(int ctx_tokens);
    Scratch carve_scratch(nn::Ctx& c, int tokens, bool prefill) const;
    void allocate_scratch();

    void project(const Pass& p, const Dense& w, const float* x, float* out) const;
    void run_gdp(const Pass& p, const BlockWeights& b, int slot) const;
    void run_attn(const Pass& p, const AttnWeights& w, const AttnCache& cache) const;
    void run_dense_ffn(const Pass& p, const BlockWeights& b) const;
    void route_moe(const Pass& p, const MoeWeights& w, const float* rx) const;
    void run_moe(const Pass& p, const MoeWeights& w, const float* x) const;
    void run_blocks(const Pass& p) const;
    void run_head(const Pass& p, int rows, float* logits) const;
    void emit_step(int tokens, bool snapshot) const;
    const float* run_decode(int tokens, bool allow_graph, bool snapshot);
    SpecStats run_plain_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                               const Sampling& sampling, std::span<const int32_t> stop_ids,
                               const std::function<bool(std::span<const int32_t>)>& on_tokens,
                               CancelToken cancel, std::span<const int32_t> prompt_ids);
    void run_mtp(const Scratch& s, int h_row, const int32_t* token_dev, bool want_logits) const;
    void feed_mtp_prompt(const Pass& p, int count) const;
    void swap_snapshots() noexcept;

    SlotSampleResult sample_slot_row(const float* logits_dev, const SlotSampling& sampling,
                                     const uint32_t* bitmask_host, int bitmask_stride_words);
    int32_t sample_host(const float* logits_dev, const nn::Sampler& sampler,
                        kernels::head::SamplerRng& rng, const kernels::head::Workspace& hws,
                        const LogitModifier& modifier, TokenConstraint* constraint);

    RuntimeConfig cfg_{};
    ModelConfig model_{};
    Arch arch_{};
    std::string model_id_;
    edit::Plan edit_plan_{};
    weights::Policy policy_{};
    hip::OwnedStream stream_;
    std::unique_ptr<Weights> weights_;
    std::unique_ptr<State> state_;
    draft::Drafter* drafter_ = nullptr;
    std::vector<int> verify_widths_;
    model::GraphCache<GraphKey, std::monostate, 16> graphs_;
    LogitModifier slot_modifier_;
    std::array<int32_t, 1> batch_tokens_{};
    std::array<int32_t, 1> batch_accepted_{};
    std::array<SlotError, 1> batch_errors_{};
    bool graphs_enabled_ = true;
};

}  // namespace seppia::models::mistral5
