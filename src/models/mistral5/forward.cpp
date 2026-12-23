#include "core/hip/check.h"
#include "core/check.h"
#include "kernels/blas_hip/blas.h"
#include "models/mistral5/kernels/m5.h"
#include "models/mistral5/mistral5_internal.h"

#include <algorithm>
#include <utility>

namespace seppia::models::mistral5 {

Scratch Mistral5Runtime::carve_scratch(nn::Ctx& c, int tokens, bool prefill) const {
    const Arch& a = arch_;
    const int t = tokens;
    const int slots = t * a.top_k;
    auto f = [&](int rows, int cols) { return c.alloc<float>(rows, cols).data; };
    auto i = [&](int rows, int cols) { return c.alloc<int32_t>(rows, cols).data; };
    Scratch s;
    s.wide = f(t, a.wide * a.hidden);
    s.normed = f(t, a.hidden);
    s.rx = f(t, a.hidden);
    s.u = f(t, a.hidden);
    s.u_shared = f(t, a.hidden);
    s.q = f(t, std::max(a.q_dim(), a.gdp_q_dim()));
    s.k = f(t, std::max(a.gdp_k_dim(), a.kv_dim()));
    s.v = f(t, std::max(a.gdp_v_in_dim(), a.kv_dim()));
    s.q_conv = f(t, a.gdp_q_dim());
    s.k_conv = f(t, a.gdp_k_dim());
    s.v_conv = f(t, a.gdp_v_in_dim());
    s.decay = f(t, a.gdp_heads);
    s.beta = f(t, a.gdp_heads * a.gdp_householder);
    s.gate = f(t, a.gdp_out_dim());
    s.o = f(t, std::max(a.q_dim(), a.gdp_out_dim()));
    s.o_normed = f(t, a.gdp_out_dim());
    if (a.dsa_heads > 0) {
        s.idx_qin = f(t, a.hidden);
        s.idx_q = f(t, a.dsa_heads * a.dsa_dim);
        s.idx_k_raw = f(t, a.dsa_dim);
        s.idx_w = f(t, a.dsa_heads);
        const std::size_t row_bytes = static_cast<std::size_t>(state_->max_ctx) * sizeof(float);
        s.scores_rows = prefill ? std::clamp(static_cast<int>(k_dsa_scores_budget_bytes / row_bytes), 1, t) : t;
        s.scores = f(s.scores_rows, state_->max_ctx);
        s.sel = i(t, a.dsa_top_k);
    }
    s.ffn_h = f(t, std::max(a.ff_dense, a.ff_expert));
    s.router_logits = f(t, a.experts);
    s.route_idx = i(t, a.top_k);
    s.route_wts = f(t, a.top_k);
    s.latent = f(t, a.latent);
    s.routed = f(t, a.latent);
    s.routed_normed = f(t, a.latent);
    s.moe_h = f(slots, a.ff_expert);
    if (prefill) {
        s.moe_parts = f(slots, a.latent);
        s.lists = i(a.experts, t);
        s.counts = i(1, a.experts);
        const int widest = std::max({2 * a.hidden, a.ff_dense, a.ff_expert, a.q_dim(), a.gdp_out_dim(),
                                     kern::k_planes_count * a.latent});
        s.act_bf16 = c.alloc<__nv_bfloat16>(t, widest).data;
        s.gemm_ws = c.alloc_ws(k_gemm_workspace_bytes).data;
    } else {
        s.attn_partials = f(1, static_cast<int>(kern::attn_partial_floats(t, a.heads)));
    }
    return s;
}

void Mistral5Runtime::project(const Pass& p, const Dense& w, const float* x, float* out) const {
    const Stream st = stream_.get();
    if (p.tokens > kern::k_max_gemv_tokens && w.bf16 != nullptr) {
        kern::to_bf16(p.s->act_bf16, x, static_cast<std::size_t>(p.tokens) * w.cols, st);
        kernels::blas::bf16_gemm(p.s->act_bf16, w.cols, w.bf16, w.cols, out, w.rows, true, p.tokens, w.rows,
                                 w.cols, p.s->gemm_ws, k_gemm_workspace_bytes, st,
                                 cfg_.profile.precision.paths.prefill_gemm, cfg_.facts.sms);
        return;
    }
    for (int t0 = 0; t0 < p.tokens; t0 += kern::k_max_gemv_tokens) {
        const int n = std::min(kern::k_max_gemv_tokens, p.tokens - t0);
        float* dst = out + static_cast<std::size_t>(t0) * w.rows;
        const float* src = x + static_cast<std::size_t>(t0) * w.cols;
        if (w.packed) {
            kern::gemv_q8_packed(dst, w.q8, src, n, w.cols, w.rows, st);
        } else {
            kern::gemv_q8(dst, w.q8, src, n, w.cols, w.rows, st);
        }
    }
}

void Mistral5Runtime::run_gdp(const Pass& p, const BlockWeights& b, int slot) const {
    const Arch& a = arch_;
    const Scratch& s = *p.s;
    const GdpWeights& w = b.gdp;
    const Stream st = stream_.get();
    const GdpState& live = state_->gdp[static_cast<std::size_t>(slot)];
    const GdpState* snap = p.snapshot ? &state_->gdp_snap[static_cast<std::size_t>(slot)] : nullptr;
    if (p.tokens <= kern::k_max_gemv_tokens && w.in.packed) {
        kern::OutSegs segs{};
        unsigned end = 0;
        const std::pair<const Dense*, float*> parts[] = {{&w.q, s.q},         {&w.k, s.k},       {&w.v, s.v},
                                                         {&w.decay, s.decay}, {&w.beta, s.beta}, {&w.gate, s.gate}};
        for (const auto& [d, dst] : parts) {
            end += static_cast<unsigned>(d->rows);
            segs.out[segs.count] = dst;
            segs.end[segs.count] = end;
            ++segs.count;
        }
        kern::gemv_q8_packed_segs(segs, w.in.q8, s.normed, p.tokens, w.in.cols, w.in.rows, st);
    } else {
        project(p, w.q, s.normed, s.q);
        project(p, w.k, s.normed, s.k);
        project(p, w.v, s.normed, s.v);
        project(p, w.decay, s.normed, s.decay);
        project(p, w.beta, s.normed, s.beta);
        project(p, w.gate, s.normed, s.gate);
    }
    kern::conv_silu(s.q_conv, live.q_hist, snap ? snap->q_hist : nullptr, s.q, w.q_conv, p.tokens,
                    a.gdp_q_dim(), a.gdp_conv, st);
    kern::conv_silu(s.k_conv, live.k_hist, snap ? snap->k_hist : nullptr, s.k, w.k_conv, p.tokens,
                    a.gdp_k_dim(), a.gdp_conv, st);
    kern::conv_silu(s.v_conv, live.v_hist, snap ? snap->v_hist : nullptr, s.v, w.v_conv, p.tokens,
                    a.gdp_v_in_dim(), a.gdp_conv, st);
    kern::gdp_scan(s.o, live.state, snap ? snap->state : nullptr, s.q_conv, s.k_conv, s.v_conv, s.decay,
                   s.beta, w.a_log, w.dt_bias, p.tokens, a.gdp_heads, a.gdp_decay_floor, st);
    kern::gated_norm(s.o_normed, s.o, s.gate, w.o_norm, p.tokens, a.gdp_heads, a.gdp_v_dim, a.rms_eps, st);
    project(p, w.out, s.o_normed, s.u);
}

void Mistral5Runtime::run_attn(const Pass& p, const AttnWeights& w, const AttnCache& cache) const {
    const Arch& a = arch_;
    const Scratch& s = *p.s;
    const Stream st = stream_.get();
    project(p, w.q, s.normed, s.q);
    project(p, w.k, s.normed, s.k);
    project(p, w.v, s.normed, s.v);
    kern::kv_store(cache.k, cache.v, s.k, s.v, p.tokens, a.kv_dim(), p.pos0, p.pos_dev, st);
    const int32_t* sel = nullptr;
    if (a.dsa_heads > 0) {
        constexpr float k_idx_eps = 1e-6f;
        kern::layer_norm(s.idx_qin, s.normed, w.idx_q_norm, w.idx_q_bias, p.tokens, a.hidden, 0, nullptr,
                         k_idx_eps, st);
        project(p, w.idx_q, s.idx_qin, s.idx_q);
        project(p, w.idx_k, s.normed, s.idx_k_raw);
        kern::layer_norm(cache.idx_k, s.idx_k_raw, w.idx_k_norm, w.idx_k_bias, p.tokens, a.dsa_dim, p.pos0,
                         p.pos_dev, k_idx_eps, st);
        project(p, w.idx_w, s.normed, s.idx_w);
        const int q_row = a.dsa_heads * a.dsa_dim;
        for (int r0 = 0; r0 < p.tokens; r0 += s.scores_rows) {
            const int n = std::min(s.scores_rows, p.tokens - r0);
            kern::dsa_select(s.sel + static_cast<std::size_t>(r0) * a.dsa_top_k, s.scores,
                             s.idx_q + static_cast<std::size_t>(r0) * q_row,
                             s.idx_w + static_cast<std::size_t>(r0) * a.dsa_heads, cache.idx_k, n, p.pos0 + r0,
                             p.pos_dev, a.dsa_heads, a.dsa_dim, a.dsa_top_k, state_->max_ctx, st);
        }
        sel = s.sel;
    }
    kern::attend(s.o, s.attn_partials, s.q, cache.k, cache.v, sel, p.tokens, p.pos0, p.pos_dev, a.heads,
                 a.kv_heads, a.dsa_top_k, st);
    project(p, w.o, s.o, s.u);
}

void Mistral5Runtime::run_dense_ffn(const Pass& p, const BlockWeights& b) const {
    const Scratch& s = *p.s;
    project(p, b.ffn_up, s.normed, s.ffn_h);
    kern::sqrelu(s.ffn_h, static_cast<std::size_t>(p.tokens) * arch_.ff_dense, arch_.sqrelu_clamp, stream_.get());
    project(p, b.ffn_down, s.ffn_h, s.u);
}

void Mistral5Runtime::route_moe(const Pass& p, const MoeWeights& w, const float* rx) const {
    const Arch& a = arch_;
    const Scratch& s = *p.s;
    const Stream st = stream_.get();
    kern::gemv_f32(s.router_logits, w.gate, rx, p.tokens, a.hidden, a.experts, st);
    kern::route(s.route_idx, s.route_wts, s.router_logits, w.gate_bias, p.tokens, a.experts, a.top_k,
                a.router_bias_logit, a.routed_scale, st);
    project(p, w.latent_down, rx, s.latent);
}

void Mistral5Runtime::run_moe(const Pass& p, const MoeWeights& w, const float* x) const {
    const Arch& a = arch_;
    const Scratch& s = *p.s;
    const Stream st = stream_.get();
    project(p, w.shared_up, x, s.ffn_h);
    kern::sqrelu(s.ffn_h, static_cast<std::size_t>(p.tokens) * a.ff_expert, a.sqrelu_clamp, st);
    project(p, w.shared_down, s.ffn_h, s.u_shared);
    if (p.tokens >= k_grouped_moe_min_tokens && s.lists != nullptr) {
        kern::build_lists(s.lists, s.counts, s.route_idx, p.tokens, a.top_k, a.experts, st);
        if (kern::experts_planes_supported(a.latent, a.ff_expert)) {
            auto* h_planes = reinterpret_cast<__nv_bfloat16*>(s.moe_h);
            kern::experts_up_planes(h_planes, s.act_bf16, s.latent, s.lists, s.counts, w.up_experts, p.tokens,
                                    a.top_k, a.experts, a.latent, a.ff_expert, a.sqrelu_clamp, st);
            kern::experts_down_planes(s.moe_parts, h_planes, s.lists, s.counts, w.down_experts, p.tokens,
                                      a.top_k, a.experts, a.ff_expert, a.latent, st);
        } else {
            kern::experts_mm(s.moe_h, s.latent, s.lists, s.counts, w.up_experts, p.tokens, a.top_k, a.experts,
                             a.latent, a.ff_expert, true, a.sqrelu_clamp, st);
            kern::experts_mm(s.moe_parts, s.moe_h, s.lists, s.counts, w.down_experts, p.tokens, a.top_k,
                             a.experts, a.ff_expert, a.latent, false, 0.0f, st);
        }
        kern::reduce_routes(s.routed, s.moe_parts, s.route_wts, p.tokens, a.top_k, a.latent, st);
    } else {
        kern::experts_up(s.moe_h, s.latent, s.route_idx, w.up_experts, p.tokens, a.top_k, a.latent,
                         a.ff_expert, a.sqrelu_clamp, st);
        kern::experts_down(s.routed, s.moe_h, s.route_idx, s.route_wts, w.down_experts, p.tokens, a.top_k,
                           a.ff_expert, a.latent, st);
    }
    kern::rms_norm(s.routed_normed, s.routed, w.up_norm, p.tokens, a.latent, 0, a.rms_eps, st);
    project(p, w.latent_up, s.routed_normed, s.u);
}

void Mistral5Runtime::run_blocks(const Pass& p) const {
    const Arch& a = arch_;
    const Scratch& s = *p.s;
    const Stream st = stream_.get();
    kern::embed_wide(s.wide, state_->dev_tokens, weights_->embed_q8, p.tokens, a.hidden, a.vocab, a.wide, st);
    for (int i = 0; i < a.blocks; ++i) {
        const Block& blk = a.block[static_cast<std::size_t>(i)];
        const BlockWeights& b = weights_->blocks[static_cast<std::size_t>(i)];
        if (blk.ffn == Ffn::moe) {
            kern::wide_read_norm(s.rx, s.wide, b.moe.sc_read, b.moe.sc_norm, p.tokens, a.hidden, a.wide,
                                 a.rms_eps, st);
            route_moe(p, b.moe, s.rx);
        }
        if (blk.mixer != Mixer::none) {
            kern::wide_read_norm(s.normed, s.wide, b.mixer_gate.read, b.mixer_gate.norm, p.tokens, a.hidden,
                                 a.wide, a.rms_eps, st);
            if (blk.mixer == Mixer::gdp) {
                run_gdp(p, b, blk.slot);
            } else {
                run_attn(p, b.attn, state_->attn[static_cast<std::size_t>(blk.slot)]);
            }
            kern::wide_write(s.wide, s.u, nullptr, b.mixer_gate.write, b.mixer_gate.retain, p.tokens, a.hidden,
                             a.wide, a.max_forget, st);
        }
        if (blk.ffn == Ffn::none) continue;
        kern::wide_read_norm(s.normed, s.wide, b.ffn_gate.read, b.ffn_gate.norm, p.tokens, a.hidden, a.wide,
                             a.rms_eps, st);
        if (blk.ffn == Ffn::dense) {
            run_dense_ffn(p, b);
        } else {
            run_moe(p, b.moe, s.normed);
        }
        kern::wide_write(s.wide, s.u, blk.ffn == Ffn::moe ? s.u_shared : nullptr, b.ffn_gate.write,
                         b.ffn_gate.retain, p.tokens, a.hidden, a.wide, a.max_forget, st);
    }
}

void Mistral5Runtime::run_head(const Pass& p, int rows, float* logits) const {
    const Arch& a = arch_;
    const Stream st = stream_.get();
    const float* last = p.s->wide + static_cast<std::size_t>(p.tokens - rows) * a.wide * a.hidden;
    kern::wide_read_norm(state_->dev_hidden, last, weights_->head_read, weights_->head_norm, rows, a.hidden,
                         a.wide, a.rms_eps, st);
    kern::gemv_q8(logits, weights_->head.q8, state_->dev_hidden, rows, a.hidden, a.vocab, st);
}

void Mistral5Runtime::emit_step(int tokens, bool snapshot) const {
    const Pass p{&state_->decode, tokens, 0, state_->dev_pos, snapshot};
    run_blocks(p);
    run_head(p, tokens, state_->dev_logits);
}

void Mistral5Runtime::feed_mtp_prompt(const Pass& p, int count) const {
    const Arch& a = arch_;
    const MtpWeights& w = weights_->mtp;
    const Scratch& s = *p.s;
    const Stream st = stream_.get();
    const AttnCache& cache = state_->mtp_cache;
    const Pass q{p.s, count, state_->mtp_pos, nullptr, false};
    kern::wide_read_norm(s.rx, s.wide, weights_->head_read, weights_->head_norm, count, a.hidden, a.wide, a.rms_eps,
                         st);
    kern::embed_wide(s.u, state_->dev_tokens + 1, weights_->embed_q8, count, a.hidden, a.vocab, 1, st);
    kern::rms_norm_strided(s.wide, 2 * a.hidden, s.u, w.enorm, count, a.hidden, a.rms_eps, st);
    kern::rms_norm_strided(s.wide + a.hidden, 2 * a.hidden, s.rx, w.hnorm, count, a.hidden, a.rms_eps, st);
    project(q, w.eh_proj, s.wide, s.u_shared);
    kern::rms_norm(s.normed, s.u_shared, w.attn_norm, count, a.hidden, 0, a.rms_eps, st);
    project(q, w.attn.k, s.normed, s.k);
    project(q, w.attn.v, s.normed, s.v);
    kern::kv_store(cache.k, cache.v, s.k, s.v, count, a.kv_dim(), q.pos0, nullptr, st);
    if (a.dsa_heads > 0) {
        constexpr float k_idx_eps = 1e-6f;
        project(q, w.attn.idx_k, s.normed, s.idx_k_raw);
        kern::layer_norm(cache.idx_k, s.idx_k_raw, w.attn.idx_k_norm, w.attn.idx_k_bias, count, a.dsa_dim, q.pos0,
                         nullptr, k_idx_eps, st);
    }
}

void Mistral5Runtime::run_mtp(const Scratch& s, int h_row, const int32_t* token_dev, bool want_logits) const {
    const Arch& a = arch_;
    const MtpWeights& w = weights_->mtp;
    const Stream st = stream_.get();
    const Pass p{&s, 1, 0, state_->dev_mtp_pos, false};
    const AttnCache& cache = state_->mtp_cache;
    kern::embed_wide(s.u, token_dev, weights_->embed_q8, 1, a.hidden, a.vocab, 1, st);
    kern::rms_norm(s.wide, s.u, w.enorm, 1, a.hidden, 0, a.rms_eps, st);
    kern::rms_norm(s.wide, state_->dev_hidden + static_cast<std::size_t>(h_row) * a.hidden, w.hnorm, 1, a.hidden,
                   1, a.rms_eps, st);
    float* x = s.u_shared;
    project(p, w.eh_proj, s.wide, x);
    kern::rms_norm(s.normed, x, w.attn_norm, 1, a.hidden, 0, a.rms_eps, st);
    project(p, w.attn.k, s.normed, s.k);
    project(p, w.attn.v, s.normed, s.v);
    kern::kv_store(cache.k, cache.v, s.k, s.v, 1, a.kv_dim(), 0, p.pos_dev, st);
    constexpr float k_idx_eps = 1e-6f;
    if (a.dsa_heads > 0) {
        project(p, w.attn.idx_k, s.normed, s.idx_k_raw);
        kern::layer_norm(cache.idx_k, s.idx_k_raw, w.attn.idx_k_norm, w.attn.idx_k_bias, 1, a.dsa_dim, 0,
                         p.pos_dev, k_idx_eps, st);
    }
    if (!want_logits) return;
    kern::rms_norm(s.rx, x, w.moe.sc_norm, 1, a.hidden, 0, a.rms_eps, st);
    const int32_t* sel = nullptr;
    if (a.dsa_heads > 0) {
        kern::layer_norm(s.idx_qin, s.normed, w.attn.idx_q_norm, w.attn.idx_q_bias, 1, a.hidden, 0, nullptr,
                         k_idx_eps, st);
        project(p, w.attn.idx_q, s.idx_qin, s.idx_q);
        project(p, w.attn.idx_w, s.normed, s.idx_w);
        kern::dsa_select(s.sel, s.scores, s.idx_q, s.idx_w, cache.idx_k, 1, 0, p.pos_dev, a.dsa_heads,
                         a.dsa_dim, a.dsa_top_k, state_->max_ctx, st);
        sel = s.sel;
    }
    project(p, w.attn.q, s.normed, s.q);
    kern::attend(s.o, s.attn_partials, s.q, cache.k, cache.v, sel, 1, 0, p.pos_dev, a.heads, a.kv_heads,
                 a.dsa_top_k, st);
    project(p, w.attn.o, s.o, s.u);
    kern::add(x, s.u, static_cast<std::size_t>(a.hidden), st);
    route_moe(p, w.moe, s.rx);
    float* xn = s.normed;
    kern::rms_norm(xn, x, w.ffn_norm, 1, a.hidden, 0, a.rms_eps, st);
    Scratch moe_scratch = s;
    moe_scratch.u_shared = s.wide;
    const Pass moe_pass{&moe_scratch, 1, 0, p.pos_dev, false};
    run_moe(moe_pass, w.moe, xn);
    kern::add(x, s.u, static_cast<std::size_t>(a.hidden), st);
    kern::add(x, s.wide, static_cast<std::size_t>(a.hidden), st);
    kern::rms_norm(xn, x, w.head_norm, 1, a.hidden, 0, a.rms_eps, st);
    kern::gemv_q8(state_->dev_mtp_logits, weights_->head.q8, xn, 1, a.hidden, a.vocab, st);
}

}  // namespace seppia::models::mistral5
