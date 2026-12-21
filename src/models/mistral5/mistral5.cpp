#include "models/mistral5/mistral5.h"

#include "core/hip/check.h"
#include "core/host/check.h"
#include "core/host/gguf.h"
#include "core/host/log.h"
#include "core/host/math.h"
#include "core/host/perf.h"
#include "models/mistral5/kernels/m5.h"
#include "models/common/registry.h"
#include "models/mistral5/mistral5_internal.h"
#include "nn/head.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>

namespace seppia::models::mistral5 {
namespace {

constexpr std::size_t k_align_bytes = 256;
constexpr int k_host_out_tokens = 8;

std::unique_ptr<ModelRuntime> make_runtime(const RuntimeConfig& cfg, edit::Plan edit_plan) {
    return std::make_unique<Mistral5Runtime>(cfg, std::move(edit_plan));
}

Arch read_arch(const std::filesystem::path& path) {
    const gguf::File file(path);
    return parse(file);
}

struct Carver {
    std::size_t offset = 0;

    std::size_t take(std::size_t bytes) {
        const std::size_t at = offset;
        offset = math::align_up(offset + bytes, k_align_bytes);
        return at;
    }
};

class MtpDrafter final : public draft::Drafter {
  public:
    draft::Kind kind() const noexcept override { return draft::Kind::mtp; }
    std::string_view display_name() const noexcept override { return "Mistral5 MTP drafter"; }
    bool has_taps() const noexcept override { return false; }
    int max_tokens() const noexcept override { return 1; }
    uint64_t fingerprint_hash() const noexcept override { return math::fnv1a64("seppia.mistral5.mtp.v1"); }
    draft::Proposal proposal_buffers() const noexcept override { return {}; }
    void reset(Stream) override {}
    void note_prompt(std::span<const int32_t>, const uint16_t*, int, Stream) override {}
    draft::Proposal propose(int32_t, int, float, uint64_t, Stream) override { return {}; }
    draft::Proposal advance(std::span<const int32_t>, const int32_t*, const uint16_t*, int, float, uint64_t,
                            Stream) override {
        return {};
    }
    void finish_round(std::span<const int32_t>, const int32_t*, const uint16_t*, int, Stream) override {}
    void save_checkpoint(Stream) override {}
    void restore_checkpoint(Stream) override {}
    std::vector<ConstDeviceSpan> checkpoint_read_spans() const override { return {}; }
    std::vector<DeviceSpan> checkpoint_write_spans() override { return {}; }
    std::span<const int32_t> context_tokens() const noexcept override { return {}; }
    bool adopt_checkpoint(std::span<const int32_t>, Stream) override { return true; }
};

}  // namespace

void register_family() { register_factory(ArchFamily::mistral5, &make_runtime); }

Mistral5Runtime::Mistral5Runtime(const RuntimeConfig& cfg, edit::Plan edit_plan)
    : cfg_(cfg),
      model_(cfg.model),
      arch_(read_arch(cfg.model_path)),
      edit_plan_(std::move(edit_plan)),
      stream_(hip::OwnedStream::create(true)),
      state_(std::make_unique<State>()),
      graphs_enabled_(cfg.use_cuda_graphs) {
    if (edit_plan_.is_active()) {
        throw std::invalid_argument("mistral5: --ablate and --steer are not supported");
    }
    if (cfg_.profile.precision.kv != kv::Format::bf16) {
        perf::state().note("kv_format_override", "mistral5 keeps K/V in bf16");
    }
    weights_ = load_weights(cfg_, arch_, stream_.get());
    policy_.wproj.assign(static_cast<std::size_t>(arch_.blocks), weights::DenseFormat::q8_0);
    policy_.wo.assign(static_cast<std::size_t>(arch_.blocks), weights::DenseFormat::q8_0);
    policy_.w13_expert.assign(static_cast<std::size_t>(arch_.blocks), weights::ExpertFormat::mxfp4);
    policy_.w2_expert.assign(static_cast<std::size_t>(arch_.blocks), weights::ExpertFormat::mxfp4);
    policy_.head = weights::DenseFormat::q8_0;
    policy_.embed = weights::DenseFormat::q8_0;
    if (weights_->mtp.present) verify_widths_ = {k_max_verify_tokens};
    allocate_state(std::max(16, cfg_.max_ctx_tokens));
}

Mistral5Runtime::~Mistral5Runtime() noexcept {
    graphs_.clear();
    hip::drain_teardown(stream_.get());
}

void Mistral5Runtime::allocate_state(int ctx_tokens) {
    const Arch& a = arch_;
    graphs_.clear();
    hip::drain_teardown(stream_.get());
    state_ = std::make_unique<State>();
    State& st = *state_;
    st.max_ctx = ctx_tokens;
    const auto ctx = static_cast<std::size_t>(ctx_tokens);
    const std::size_t kv_bytes = ctx * a.kv_dim() * sizeof(__nv_bfloat16);
    const std::size_t idx_bytes = ctx * a.dsa_dim * sizeof(float);
    const int caches = a.num_attn + (weights_->mtp.present ? 1 : 0);
    Carver cache;
    std::vector<std::array<std::size_t, 3>> cache_at(static_cast<std::size_t>(caches));
    for (auto& at : cache_at) at = {cache.take(kv_bytes), cache.take(kv_bytes), cache.take(std::max<std::size_t>(idx_bytes, 1))};
    const std::size_t state_bytes = a.gdp_state_floats() * sizeof(float);
    const std::size_t hist_q = static_cast<std::size_t>(a.conv_taps()) * a.gdp_q_dim() * sizeof(float);
    const std::size_t hist_k = static_cast<std::size_t>(a.conv_taps()) * a.gdp_k_dim() * sizeof(float);
    const std::size_t hist_v = static_cast<std::size_t>(a.conv_taps()) * a.gdp_v_in_dim() * sizeof(float);
    const std::size_t per_gdp = math::align_up(state_bytes + hist_q + hist_k + hist_v, k_align_bytes);
    st.gdp_bytes = per_gdp * static_cast<std::size_t>(a.num_gdp);
    const std::size_t live_at = cache.take(st.gdp_bytes);
    const std::size_t snap_at = cache.take(st.gdp_bytes);
    st.cache_arena.resize(cache.offset);
    auto bind_cache = [&](const std::array<std::size_t, 3>& at) {
        return AttnCache{reinterpret_cast<__nv_bfloat16*>(st.cache_arena.at(at[0])),
                         reinterpret_cast<__nv_bfloat16*>(st.cache_arena.at(at[1])),
                         reinterpret_cast<float*>(st.cache_arena.at(at[2]))};
    };
    for (int i = 0; i < a.num_attn; ++i) st.attn.push_back(bind_cache(cache_at[static_cast<std::size_t>(i)]));
    if (weights_->mtp.present) st.mtp_cache = bind_cache(cache_at.back());
    auto bind_gdp = [&](std::size_t base, int slot) {
        std::byte* p = st.cache_arena.at(base + per_gdp * static_cast<std::size_t>(slot));
        GdpState g;
        g.state = reinterpret_cast<float*>(p);
        g.q_hist = reinterpret_cast<float*>(p + state_bytes);
        g.k_hist = reinterpret_cast<float*>(p + state_bytes + hist_q);
        g.v_hist = reinterpret_cast<float*>(p + state_bytes + hist_q + hist_k);
        return g;
    };
    for (int i = 0; i < a.num_gdp; ++i) {
        st.gdp.push_back(bind_gdp(live_at, i));
        st.gdp_snap.push_back(bind_gdp(snap_at, i));
    }

    const std::size_t logits_bytes = static_cast<std::size_t>(a.vocab) * sizeof(float);
    const std::size_t hidden_bytes = static_cast<std::size_t>(k_max_verify_tokens) * a.hidden * sizeof(float);
    Carver ck;
    const std::size_t ck_gdp = ck.take(st.gdp_bytes);
    const std::size_t ck_logits = ck.take(logits_bytes);
    const std::size_t ck_hidden = ck.take(hidden_bytes);
    st.checkpoint_arena.resize(ck.offset);
    st.ckpt_gdp = st.checkpoint_arena.at(ck_gdp);
    st.ckpt_logits = reinterpret_cast<float*>(st.checkpoint_arena.at(ck_logits));
    st.ckpt_hidden = reinterpret_cast<float*>(st.checkpoint_arena.at(ck_hidden));

    const kernels::head::WorkspaceBytes hb = nn::Sampler::workspace_bytes(k_max_verify_tokens);
    const int bm_words = kernels::head::bitmask_words(a.vocab);
    const int bm_stride = kernels::head::bitmask_stride_words(a.vocab);
    Carver io;
    const std::size_t o_tokens = io.take(static_cast<std::size_t>(k_prefill_chunk_tokens) * sizeof(int32_t));
    const std::size_t o_pos = io.take(sizeof(int32_t));
    const std::size_t o_mtp_pos = io.take(sizeof(int32_t));
    const std::size_t o_logits = io.take(logits_bytes * k_max_verify_tokens);
    const std::size_t o_hidden = io.take(hidden_bytes);
    const std::size_t o_mtp_logits = io.take(logits_bytes);
    const std::size_t o_argmax = io.take(k_host_out_tokens * sizeof(int32_t));
    const std::size_t o_head = io.take(hb.scratch_bytes);
    const std::size_t o_counters = io.take(hb.counter_bytes);
    const std::size_t o_pen = io.take(penalty_dev_bytes(a.vocab));
    const std::size_t o_bitmask = io.take(static_cast<std::size_t>(bm_stride) * k_max_verify_tokens * sizeof(uint32_t));
    st.io_arena.resize(io.offset);
    st.dev_tokens = reinterpret_cast<int32_t*>(st.io_arena.at(o_tokens));
    st.dev_pos = reinterpret_cast<int32_t*>(st.io_arena.at(o_pos));
    st.dev_mtp_pos = reinterpret_cast<int32_t*>(st.io_arena.at(o_mtp_pos));
    st.dev_logits = reinterpret_cast<float*>(st.io_arena.at(o_logits));
    st.dev_hidden = reinterpret_cast<float*>(st.io_arena.at(o_hidden));
    st.dev_mtp_logits = reinterpret_cast<float*>(st.io_arena.at(o_mtp_logits));
    st.dev_argmax = reinterpret_cast<int32_t*>(st.io_arena.at(o_argmax));
    st.head_scratch = st.io_arena.at(o_head);
    st.head_scratch_bytes = hb.scratch_bytes;
    st.head_counters = reinterpret_cast<uint32_t*>(st.io_arena.at(o_counters));
    st.head_counter_bytes = hb.counter_bytes;
    bind_penalty_dev(st.io_arena.at(o_pen), a.vocab, st.penalty_buf);
    st.dev_bitmask = reinterpret_cast<uint32_t*>(st.io_arena.at(o_bitmask));
    st.bitmask_words = bm_words;
    st.bitmask_stride_words = bm_stride;

    Carver host;
    const std::size_t h_tokens = host.take(static_cast<std::size_t>(k_prefill_chunk_tokens) * sizeof(int32_t));
    const std::size_t h_pos = host.take(2 * sizeof(int32_t));
    const std::size_t h_out = host.take(k_host_out_tokens * sizeof(int32_t));
    const std::size_t h_bitmask = host.take(static_cast<std::size_t>(bm_stride) * k_max_verify_tokens * sizeof(uint32_t));
    const std::size_t h_pen = host.take(penalty_host_bytes());
    std::optional<hip::PinnedHost> pinned = hip::try_pin(host.offset);
    if (!pinned) throw std::runtime_error("mistral5: cannot pin host I/O buffers");
    st.io_pinned = std::move(*pinned);
    std::byte* hp = st.io_pinned.data();
    st.host_tokens = reinterpret_cast<int32_t*>(hp + h_tokens);
    st.host_pos = reinterpret_cast<int32_t*>(hp + h_pos);
    st.host_out_tokens = reinterpret_cast<int32_t*>(hp + h_out);
    st.host_bitmask = reinterpret_cast<uint32_t*>(hp + h_bitmask);
    bind_penalty_host(hp + h_pen, st.penalty_buf);

    allocate_scratch();
    reset_state();
}

void Mistral5Runtime::allocate_scratch() {
    State& st = *state_;
    nn::Ctx pm = nn::Ctx::measure();
    (void)carve_scratch(pm, k_prefill_chunk_tokens, true);
    st.prefill_arena.resize(pm.total_bytes());
    nn::Ctx pc = nn::Ctx::over(st.prefill_arena.data(), st.prefill_arena.capacity_bytes(), stream_.get());
    st.prefill = carve_scratch(pc, k_prefill_chunk_tokens, true);
    nn::Ctx dm = nn::Ctx::measure();
    (void)carve_scratch(dm, k_max_verify_tokens, false);
    st.decode_arena.resize(dm.total_bytes());
    nn::Ctx dc = nn::Ctx::over(st.decode_arena.data(), st.decode_arena.capacity_bytes(), stream_.get());
    st.decode = carve_scratch(dc, k_max_verify_tokens, false);
}

void Mistral5Runtime::finalize_ctx_and_graphs(int fitted_ctx_tokens) {
    const int target = std::max(16, fitted_ctx_tokens);
    if (target != state_->max_ctx) allocate_state(target);
    log::info("mistral5: " + std::to_string(arch_.blocks) + " blocks (" + std::to_string(arch_.num_gdp) +
              " GDP, " + std::to_string(arch_.num_attn) + " DSA attention), ctx " + std::to_string(target) +
              ", weights " + std::to_string(weights_->resident_bytes >> 20) + " MiB");
}

void Mistral5Runtime::reset_state() {
    State& st = *state_;
    hip::sync_setup(stream_.get());
    HIP_CHECK(hipMemsetAsync(st.gdp.empty() ? nullptr : st.gdp.front().state, 0, st.gdp_bytes, stream_.get()));
    st.cur_pos = 0;
    st.mtp_pos = 0;
    st.ckpt_pos = 0;
    st.ckpt_mtp_pos = 0;
    st.hidden_valid = false;
    hip::sync_setup(stream_.get());
}

draft::SharedWeights Mistral5Runtime::shared_drafter_weights() const noexcept {
    draft::SharedWeights sw{};
    sw.embed = weights::Dense{weights_->embed_q8, nullptr, nullptr, nullptr, arch_.vocab, arch_.hidden, 32,
                              weights::DenseFormat::q8_0};
    sw.unembed = weights::Dense{weights_->head.q8, nullptr, nullptr, nullptr, arch_.vocab, arch_.hidden, 32,
                                weights::DenseFormat::q8_0};
    sw.valid_vocab_size = arch_.vocab;
    return sw;
}

std::unique_ptr<draft::Drafter> Mistral5Runtime::make_native_drafter(draft::Kind kind, const draft::Settings&,
                                                                     int) {
    if (!weights_->mtp.present || (kind != draft::Kind::mtp && kind != draft::Kind::dspark)) return nullptr;
    return std::make_unique<MtpDrafter>();
}

void Mistral5Runtime::bind_drafter(draft::Drafter* drafter) { drafter_ = drafter; }

void Mistral5Runtime::set_inputs(std::span<const int32_t> tokens, int position) {
    const int m = static_cast<int>(tokens.size());
    SEPPIA_CHECK(m >= 1 && m <= k_max_verify_tokens, "mistral5::set_inputs: invalid width");
    SEPPIA_CHECK(position >= 0 && position + m <= state_->max_ctx, "mistral5::set_inputs: position out of range");
    State& st = *state_;
    hip::sync_setup(stream_.get());
    std::copy(tokens.begin(), tokens.end(), st.host_tokens);
    st.host_pos[0] = position;
    st.host_pos[1] = st.mtp_pos;
    HIP_CHECK(hipMemcpyAsync(st.dev_tokens, st.host_tokens, static_cast<std::size_t>(m) * sizeof(int32_t),
                             hipMemcpyHostToDevice, stream_.get()));
    HIP_CHECK(hipMemcpyAsync(st.dev_pos, st.host_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream_.get()));
    HIP_CHECK(hipMemcpyAsync(st.dev_mtp_pos, st.host_pos + 1, sizeof(int32_t), hipMemcpyHostToDevice,
                             stream_.get()));
}

const float* Mistral5Runtime::run_decode(int tokens, bool allow_graph, bool snapshot) {
    const bool use_graph = allow_graph && graphs_enabled_;
    if (use_graph) {
        const GraphKey key{tokens, snapshot, false};
        const auto r = model::capture_or_replay(graphs_, key, stream_.get(), [&] { emit_step(tokens, snapshot); });
        if (r.status == model::GraphReplay::fallback) emit_step(tokens, snapshot);
        const bool ok = r.status != model::GraphReplay::fallback;
        const char* err = r.error ? r.error : "capture_fallback";
        if (snapshot) {
            perf::state().spec_graph.hit(ok, err);
        } else {
            perf::state().decode_graph.hit(ok, err);
        }
    } else {
        if (snapshot) {
            perf::state().spec_graph.hit(false, "disabled by config", false);
        } else {
            perf::state().decode_graph.hit(false, "disabled by config", false);
        }
        emit_step(tokens, snapshot);
    }
    state_->hidden_valid = true;
    return state_->dev_logits;
}

const float* Mistral5Runtime::run_step(int m) { return run_decode(m, true, false); }

const float* Mistral5Runtime::run_step_eager(int m) { return run_decode(m, false, false); }

void Mistral5Runtime::run_greedy_step1() {
    (void)run_decode(1, true, false);
    kern::argmax(state_->dev_argmax, state_->dev_logits, arch_.vocab, stream_.get());
}

const float* Mistral5Runtime::decode_logits(int32_t token, int position) {
    SEPPIA_CHECK(position == state_->cur_pos, "mistral5::decode_logits: position does not match state");
    set_inputs(std::span<const int32_t>(&token, 1), position);
    const float* logits = run_decode(1, true, false);
    state_->cur_pos = position + 1;
    return logits;
}

PrefillResult Mistral5Runtime::prefill(const PrefillRequest& req, draft::Drafter*) {
    SEPPIA_CHECK(req.images.empty(), "mistral5: image prompts are not supported");
    SEPPIA_CHECK(!req.tokens.empty(), "mistral5::prefill: empty prompt");
    State& st = *state_;
    SEPPIA_CHECK(req.start_pos == st.cur_pos, "mistral5::prefill: start position does not match state");
    const int total = static_cast<int>(req.tokens.size());
    SEPPIA_CHECK(req.start_pos + total <= st.max_ctx, "mistral5::prefill: prompt exceeds context");
    PrefillResult out{};
    for (int done = 0; done < total;) {
        if (req.cancel.is_requested()) {
            out.cancelled = true;
            return out;
        }
        const int n = std::min(k_prefill_chunk_tokens, total - done);
        hip::sync_setup(stream_.get());
        std::copy_n(req.tokens.begin() + done, n, st.host_tokens);
        HIP_CHECK(hipMemcpyAsync(st.dev_tokens, st.host_tokens, static_cast<std::size_t>(n) * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream_.get()));
        const Pass p{&st.prefill, n, st.cur_pos, nullptr, false};
        run_blocks(p);
        if (done + n == total) run_head(p, 1, st.dev_logits);
        st.cur_pos += n;
        done += n;
        out.processed_tokens = done;
    }
    st.hidden_valid = true;
    out.last_logits_dev = st.dev_logits;
    return out;
}

int32_t Mistral5Runtime::sample_host(const float* logits_dev, const nn::Sampler& sampler,
                                     kernels::head::SamplerRng& rng, const kernels::head::Workspace& hws,
                                     const LogitModifier& modifier, TokenConstraint* constraint) {
    State& st = *state_;
    const Stream s = stream_.get();
    float* scratch_logits = st.dev_mtp_logits;
    const float* modified = modifier.apply(logits_dev, scratch_logits, nullptr, 1, arch_.vocab, s);
    const BitmaskBuf bm{st.host_bitmask, st.dev_bitmask, st.bitmask_words, st.bitmask_stride_words};
    const float* masked = apply_single_bitmask(bm, modified, scratch_logits, arch_.vocab, arch_.vocab, constraint, s);
    nn::Ctx c = nn::Ctx::over(st.decode_arena.data(), st.decode_arena.capacity_bytes(), s);
    if (sampler.params.temperature <= 0.0f) {
        sampler.argmax(c, {masked, 1, arch_.vocab}, st.dev_argmax, arch_.vocab, hws);
    } else {
        sampler.sample(c, {masked, 1, arch_.vocab}, rng, st.dev_argmax, arch_.vocab, hws);
    }
    HIP_CHECK(hipMemcpyAsync(st.host_out_tokens, st.dev_argmax, sizeof(int32_t), hipMemcpyDeviceToHost, s));
    hip::sync_download(s);
    return st.host_out_tokens[0];
}

SpecStats Mistral5Runtime::run_plain_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                                            const Sampling& sampling, std::span<const int32_t> stop_ids,
                                            const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                            CancelToken cancel, std::span<const int32_t> prompt_ids) {
    SpecStats stats{};
    if (max_new_tokens <= 0) {
        stats.finish = FinishReason::length;
        return stats;
    }
    State& st = *state_;
    const kernels::head::Workspace hws{st.head_scratch, st.head_scratch_bytes, st.head_counters,
                                       st.head_counter_bytes};
    const nn::Sampler sampler{to_sampling_params(sampling)};
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0ULL};
    LogitModifier modifier;
    modifier.begin(st.penalty_buf, sampling, prompt_ids, stream_.get());
    TokenConstraint* constraint = sampling.constraint.get();
    const float* logits = first_logits_dev;
    int pos = start_pos;
    stats.finish = FinishReason::length;
    for (int step = 0; step < max_new_tokens; ++step) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int32_t tok = static_cast<std::size_t>(step) < sampling.forced.size()
                                ? sampling.forced[static_cast<std::size_t>(step)]
                                : sample_host(logits, sampler, rng, hws, modifier, constraint);
        if (constraint != nullptr) constraint->accept(tok);
        modifier.commit(std::span<const int32_t>(&tok, 1), stream_.get());
        ++stats.generated_tokens;
        ++stats.rounds;
        if (on_tokens) {
            const std::array<int32_t, 1> emitted{tok};
            if (!on_tokens(emitted)) {
                stats.finish = FinishReason::cancelled;
                break;
            }
        }
        if (is_stop_token(tok, stop_ids)) {
            stats.finish = FinishReason::stop;
            break;
        }
        if (step + 1 >= max_new_tokens) break;
        if (pos >= st.max_ctx) {
            stats.finish = FinishReason::ctx_limit;
            break;
        }
        logits = decode_logits(tok, pos);
        ++pos;
    }
    return stats;
}

void Mistral5Runtime::swap_snapshots() noexcept {
    State& st = *state_;
    if (st.gdp.empty()) return;
    (void)hipMemcpyAsync(st.gdp.front().state, st.gdp_snap.front().state, st.gdp_bytes, hipMemcpyDeviceToDevice,
                         stream_.get());
}

SpecStats Mistral5Runtime::run_spec_decode(const float* first_logits_dev, int start_pos, int max_new_tokens,
                                           const Sampling& sampling, std::span<const int32_t> stop_ids,
                                           draft::Drafter&,
                                           const std::function<bool(std::span<const int32_t>)>& on_tokens,
                                           CancelToken cancel, std::span<const int32_t> prompt_ids) {
    State& st = *state_;
    if (!sampling.forced.empty() || !weights_->mtp.present || !st.hidden_valid) {
        return run_plain_decode(first_logits_dev, start_pos, max_new_tokens, sampling, stop_ids, on_tokens,
                                cancel, prompt_ids);
    }
    SpecStats stats{};
    stats.finish = FinishReason::length;
    if (max_new_tokens <= 0) return stats;
    const kernels::head::Workspace hws{st.head_scratch, st.head_scratch_bytes, st.head_counters,
                                       st.head_counter_bytes};
    const nn::Sampler sampler{to_sampling_params(sampling)};
    kernels::head::SamplerRng rng{resolve_seed(sampling.seed), 0ULL};
    LogitModifier modifier;
    modifier.begin(st.penalty_buf, sampling, prompt_ids, stream_.get());
    TokenConstraint* constraint = sampling.constraint.get();
    const Stream s = stream_.get();

    auto emit = [&](int32_t tok) -> bool {
        if (constraint != nullptr) constraint->accept(tok);
        modifier.commit(std::span<const int32_t>(&tok, 1), s);
        ++stats.generated_tokens;
        if (on_tokens) {
            const std::array<int32_t, 1> one{tok};
            if (!on_tokens(one)) {
                stats.finish = FinishReason::cancelled;
                return false;
            }
        }
        if (is_stop_token(tok, stop_ids)) {
            stats.finish = FinishReason::stop;
            return false;
        }
        if (stats.generated_tokens >= max_new_tokens) {
            stats.finish = FinishReason::length;
            return false;
        }
        return true;
    };
    auto draft_token = [&](int h_row, bool want_logits) {
        hip::sync_setup(s);
        st.host_pos[1] = st.mtp_pos;
        HIP_CHECK(hipMemcpyAsync(st.dev_mtp_pos, st.host_pos + 1, sizeof(int32_t), hipMemcpyHostToDevice, s));
        const GraphKey key{h_row, want_logits, true};
        auto body = [&] {
            run_mtp(st.decode, h_row, st.dev_tokens + 1, want_logits);
            if (want_logits) kern::argmax(st.dev_argmax + 2, st.dev_mtp_logits, arch_.vocab, s);
        };
        if (graphs_enabled_) {
            const auto r = model::capture_or_replay(graphs_, key, s, body);
            if (r.status == model::GraphReplay::fallback) body();
        } else {
            body();
        }
        ++st.mtp_pos;
    };

    int32_t pending = sample_host(first_logits_dev, sampler, rng, hws, modifier, constraint);
    if (!emit(pending)) return stats;
    int h_row = 0;
    while (true) {
        if (cancel.is_requested()) {
            stats.finish = FinishReason::cancelled;
            break;
        }
        const int pos = st.cur_pos;
        if (pos + 2 > st.max_ctx || stats.generated_tokens + 1 >= max_new_tokens) {
            if (pos >= st.max_ctx) {
                stats.finish = FinishReason::ctx_limit;
                break;
            }
            const float* logits = decode_logits(pending, pos);
            ++stats.rounds;
            h_row = 0;
            pending = sample_host(logits, sampler, rng, hws, modifier, constraint);
            if (!emit(pending)) break;
            continue;
        }
        hip::sync_setup(s);
        st.host_tokens[1] = pending;
        HIP_CHECK(hipMemcpyAsync(st.dev_tokens + 1, st.host_tokens + 1, sizeof(int32_t), hipMemcpyHostToDevice, s));
        draft_token(h_row, true);
        HIP_CHECK(hipMemcpyAsync(st.host_out_tokens + 2, st.dev_argmax + 2, sizeof(int32_t), hipMemcpyDeviceToHost, s));
        hip::sync_download(s);
        const int32_t draft = st.host_out_tokens[2];
        const std::array<int32_t, 2> pair{pending, draft};
        set_inputs(pair, pos);
        (void)run_decode(2, true, true);
        ++stats.rounds;
        const float* row1 = st.dev_logits + arch_.vocab;
        const int32_t target = sample_host(st.dev_logits, sampler, rng, hws, modifier, constraint);
        if (target == draft && !is_stop_token(draft, stop_ids) && stats.generated_tokens + 2 <= max_new_tokens) {
            ++stats.accepted_tokens;
            st.cur_pos = pos + 2;
            hip::sync_setup(s);
            st.host_tokens[1] = draft;
            HIP_CHECK(hipMemcpyAsync(st.dev_tokens + 1, st.host_tokens + 1, sizeof(int32_t), hipMemcpyHostToDevice, s));
            draft_token(0, false);
            if (!emit(draft)) break;
            pending = sample_host(row1, sampler, rng, hws, modifier, constraint);
            h_row = 1;
            if (!emit(pending)) break;
        } else {
            swap_snapshots();
            st.cur_pos = pos + 1;
            h_row = 0;
            pending = target;
            if (!emit(pending)) break;
        }
    }
    return stats;
}

std::size_t Mistral5Runtime::checkpoint_bytes() const noexcept { return state_->checkpoint_arena.capacity_bytes(); }

std::size_t Mistral5Runtime::full_rows_bytes(int tokens) const noexcept {
    const Arch& a = arch_;
    const std::size_t per_row = static_cast<std::size_t>(a.kv_dim()) * 2 * sizeof(__nv_bfloat16) +
                                static_cast<std::size_t>(a.dsa_dim) * sizeof(float);
    const int caches = a.num_attn + (weights_->mtp.present ? 1 : 0);
    return per_row * static_cast<std::size_t>(caches) * static_cast<std::size_t>(std::max(0, tokens));
}

void Mistral5Runtime::save_device_checkpoint() {
    State& st = *state_;
    const Stream s = stream_.get();
    if (!st.gdp.empty()) {
        HIP_CHECK(hipMemcpyAsync(st.ckpt_gdp, st.gdp.front().state, st.gdp_bytes, hipMemcpyDeviceToDevice, s));
    }
    HIP_CHECK(hipMemcpyAsync(st.ckpt_logits, st.dev_logits, static_cast<std::size_t>(arch_.vocab) * sizeof(float),
                             hipMemcpyDeviceToDevice, s));
    HIP_CHECK(hipMemcpyAsync(st.ckpt_hidden, st.dev_hidden, static_cast<std::size_t>(arch_.hidden) * sizeof(float),
                             hipMemcpyDeviceToDevice, s));
    st.ckpt_pos = st.cur_pos;
    st.ckpt_mtp_pos = st.mtp_pos;
}

void Mistral5Runtime::restore_device_checkpoint() {
    State& st = *state_;
    const Stream s = stream_.get();
    if (!st.gdp.empty()) {
        HIP_CHECK(hipMemcpyAsync(st.gdp.front().state, st.ckpt_gdp, st.gdp_bytes, hipMemcpyDeviceToDevice, s));
    }
    HIP_CHECK(hipMemcpyAsync(st.dev_hidden, st.ckpt_hidden, static_cast<std::size_t>(arch_.hidden) * sizeof(float),
                             hipMemcpyDeviceToDevice, s));
    st.cur_pos = st.ckpt_pos;
    st.mtp_pos = st.ckpt_mtp_pos;
    st.hidden_valid = st.cur_pos > 0;
}

std::vector<int32_t> Mistral5Runtime::checkpoint_metadata() const {
    return {state_->ckpt_mtp_pos, state_->ckpt_pos};
}

bool Mistral5Runtime::can_adopt_device_checkpoint(std::span<const int32_t> metadata,
                                                  std::span<const int32_t> tokens) const {
    return metadata.size() == 2 && metadata[1] == static_cast<int32_t>(tokens.size()) && metadata[0] >= 0 &&
           metadata[0] <= metadata[1] && metadata[1] <= state_->max_ctx;
}

bool Mistral5Runtime::adopt_device_checkpoint(std::span<const int32_t> metadata, std::span<const int32_t> tokens) {
    if (!can_adopt_device_checkpoint(metadata, tokens)) return false;
    state_->ckpt_mtp_pos = metadata[0];
    state_->ckpt_pos = metadata[1];
    return true;
}

std::vector<ConstDeviceSpan> Mistral5Runtime::park_read_spans(int tokens) const {
    std::vector<ConstDeviceSpan> out;
    for (DeviceSpan sp : const_cast<Mistral5Runtime*>(this)->park_write_spans(tokens)) out.emplace_back(sp);
    return out;
}

std::vector<DeviceSpan> Mistral5Runtime::park_write_spans(int tokens) {
    const Arch& a = arch_;
    State& st = *state_;
    const auto rows = static_cast<std::size_t>(std::max(0, tokens));
    std::vector<DeviceSpan> out;
    out.emplace_back(st.checkpoint_arena.data(), st.checkpoint_arena.capacity_bytes());
    if (rows == 0) return out;
    auto add_cache = [&](const AttnCache& c) {
        out.emplace_back(c.k, rows * a.kv_dim() * sizeof(__nv_bfloat16));
        out.emplace_back(c.v, rows * a.kv_dim() * sizeof(__nv_bfloat16));
        out.emplace_back(c.idx_k, rows * a.dsa_dim * sizeof(float));
    };
    for (const AttnCache& c : st.attn) add_cache(c);
    if (weights_->mtp.present) add_cache(st.mtp_cache);
    return out;
}

void Mistral5Runtime::copy_logits_to_host(const float* logits_dev, std::span<float> out_host) const {
    HIP_CHECK(hipMemcpyAsync(out_host.data(), logits_dev, out_host.size() * sizeof(float), hipMemcpyDeviceToHost,
                             stream_.get()));
    hip::sync_download(stream_.get());
}

}  // namespace seppia::models::mistral5
