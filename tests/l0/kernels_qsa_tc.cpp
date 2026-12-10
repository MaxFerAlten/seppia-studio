// L0: the QSA score TC kernels (AMD wave32 WMMA port, phase 3C) —
// qsa_index_append + qsa_index_select, verifying the selected top-k blocks
// against a scalar double reference. The scores are the per-head ReLU dot
// sums, so top-k correctness validates the WMMA score path end-to-end.
// Stops BEFORE gqa_prefill (not ported yet; kernels_gqa_qsa covers that in
// a strata window). Small contexts (a few MB) — runs alongside a live engine.
//
// Path coverage: m >= 64 -> TC prefill kernel, 7 <= m < 64 -> TC decode
// kernel, m < 7 -> scalar baseline. q_heads=4 exercises the resident-Q
// branch; q_heads=8 the double-buffered non-resident decode branch
// (k_score_tc_q_slots = 4, k_max_qsa_heads = 16).
#include "l0_common.h"

#ifdef SEPPIA_HIP_BACKEND
#include "kernels/attn_hip/gqa_qsa.h"
#else
#include "kernels/attn/gqa_qsa.h"
#endif
#include "seppia/kv.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

constexpr int k_qsa_d = attn::k_qsa_head_dim;
constexpr int k_qsa_r = attn::k_qsa_compress_ratio;

// Reference top-k row check (same semantics as kernels_gqa_qsa.cpp):
// score(mi, b) = sum_h relu(dot(q[mi][h], pool[b])) / sqrt(head_dim),
// descending, ties by block index; the got row must match within 2 entries.
void verify_qsa_topk_row(const std::vector<float>& q_idx, int q_heads,
                         const std::vector<std::array<double, k_qsa_d>>& pool_f64, int mi,
                         int n_vis_blocks, const int32_t* got_row, int k_expect) {
    const double inv_sqrt_qsa = 1.0 / std::sqrt(static_cast<double>(k_qsa_d));
    std::vector<std::pair<double, int>> scored;
    scored.reserve(static_cast<std::size_t>(n_vis_blocks));
    for (int b = 0; b < n_vis_blocks; ++b) {
        double total = 0.0;
        for (int h = 0; h < q_heads; ++h) {
            const std::size_t q_off = (static_cast<std::size_t>(mi) * q_heads + h) * k_qsa_d;
            double dot = 0.0;
            for (int d = 0; d < k_qsa_d; ++d) {
                dot += static_cast<double>(q_idx[q_off + d]) *
                       pool_f64[static_cast<std::size_t>(b)][d];
            }
            if (dot > 0.0) total += dot;
        }
        scored.emplace_back(total * inv_sqrt_qsa, b);
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    int exact_matches = 0;
    for (int i = 0; i < k_expect; ++i) {
        const int got_b = got_row[i];
        SEPPIA_TEST_CHECK(got_b >= 0 && got_b < n_vis_blocks);
        if (got_b == scored[static_cast<std::size_t>(i)].second) ++exact_matches;
    }
    if (exact_matches < k_expect - 2) {
        std::printf("  qsa topk row %d: exact=%d/%d FAIL\n", mi, exact_matches, k_expect);
    }
    SEPPIA_TEST_CHECK(exact_matches >= k_expect - 2);
}

void test_qsa_tc(const GpuContext& gpu, int total_ctx, int pos0, int budget, int q_heads,
                 uint64_t seed) {
    Rng rng(seed);
    const int tokens = total_ctx - pos0;
    const int top_blocks = budget / k_qsa_r;
    const int max_blocks = (total_ctx + k_qsa_r - 1) / k_qsa_r;
    constexpr int k_rotary = 64;
    constexpr float k_theta = 10000000.0f;
    constexpr float k_eps = 1e-6f;

    const auto k_idx_raw = randn_bf16(rng, static_cast<std::size_t>(total_ctx) * k_qsa_d, 0.7);
    const auto k_norm_w = randn(rng, k_qsa_d, 0.25, 1.0);
    const auto q_idx =
        randn_bf16(rng, static_cast<std::size_t>(tokens) * q_heads * k_qsa_d, 0.7);

    DeviceArray<uint16_t> d_k_idx_raw(to_bf16(k_idx_raw));
    DeviceArray<float> d_k_norm_w(k_norm_w);
    DeviceArray<float> d_k_tail(static_cast<std::size_t>(k_qsa_r) * k_qsa_d);
    DeviceArray<uint8_t> d_k_pool(static_cast<std::size_t>(max_blocks) * k_qsa_d);

    attn::QsaIndexAppend app{};
    app.k_raw = d_k_idx_raw.get();
    app.k_norm_weight = d_k_norm_w.get();
    app.norm_eps = k_eps;
    app.rotary_dim = k_rotary;
    app.rope_theta = k_theta;
    app.head_dim = k_qsa_d;
    app.compress_ratio = k_qsa_r;
    app.tokens = total_ctx;
    app.pos0 = 0;
    app.k_raw_tail = d_k_tail.get();
    app.k_pool_fp8 = d_k_pool.get();
    attn::qsa_index_append(app, gpu.stream.get());

    DeviceArray<uint16_t> d_q_idx(to_bf16(q_idx));
    const std::size_t sel_scratch_b = attn::qsa_index_select_scratch_bytes(tokens, max_blocks);
    DeviceArray<uint8_t> d_sel_scratch(sel_scratch_b);
    DeviceArray<int32_t> d_sel_blocks(static_cast<std::size_t>(tokens) * top_blocks);
    DeviceArray<int32_t> d_sel_counts(tokens);

    attn::QsaIndexSelect sel{};
    sel.q_idx = d_q_idx.get();
    sel.k_pool_fp8 = d_k_pool.get();
    sel.m = tokens;
    sel.q_heads = q_heads;
    sel.head_dim = k_qsa_d;
    sel.compress_ratio = k_qsa_r;
    sel.budget_tokens = budget;
    sel.pos0 = pos0;
    sel.max_blocks = max_blocks;
    sel.scratch = d_sel_scratch.get();
    sel.scratch_bytes = sel_scratch_b;
    sel.selected_blocks = d_sel_blocks.get();
    sel.selected_counts = d_sel_counts.get();
    attn::qsa_index_select(sel, gpu.stream.get());
    gpu.sync();

    const auto got_pool_fp8 = d_k_pool.download();
    const auto got_sel_blocks = d_sel_blocks.download();
    const auto got_sel_counts = d_sel_counts.download();

    const int full_blocks = total_ctx / k_qsa_r;
    std::vector<std::array<double, k_qsa_d>> pool_f64(static_cast<std::size_t>(full_blocks));
    for (int b = 0; b < full_blocks; ++b) {
        for (int d = 0; d < k_qsa_d; ++d) {
            pool_f64[static_cast<std::size_t>(b)][d] = static_cast<double>(
                fp8_e4m3_to_f32(got_pool_fp8[static_cast<std::size_t>(b) * k_qsa_d + d]));
        }
    }

    for (int mi = 0; mi < tokens; ++mi) {
        const int ctx_mi = pos0 + mi + 1;
        const int n_vis_blocks = ctx_mi / k_qsa_r;
        const int k_expect = std::min(n_vis_blocks, top_blocks);
        SEPPIA_TEST_EQ(got_sel_counts[static_cast<std::size_t>(mi)], k_expect);
        const int32_t* const got_row =
            got_sel_blocks.data() + static_cast<std::size_t>(mi) * top_blocks;
        // Verify EVERY row (cheap at these sizes; sampled verification in
        // kernels_gqa_qsa.cpp leaves position-specific gaps).
        verify_qsa_topk_row(q_idx, q_heads, pool_f64, mi, n_vis_blocks, got_row, k_expect);
    }
    std::printf("  qsa_tc ctx=%d pos0=%d T=%d hq=%d (%s): ok\n", total_ctx, pos0, tokens, q_heads,
                tokens >= 64 ? "TC prefill" : (tokens >= 7 ? "TC decode" : "scalar"));
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_qsa_tc", [] {
        GpuContext gpu;
        // TC prefill path (m >= 64), TC decode path (7 <= m < 64, resident
        // Q heads and double-buffered non-resident), scalar baseline (m < 7).
        test_qsa_tc(gpu, 333, 0, 256, 4, 303);
        test_qsa_tc(gpu, 405, 368, 256, 4, 304);
        test_qsa_tc(gpu, 405, 368, 256, 8, 306);
        test_qsa_tc(gpu, 5, 0, 256, 4, 305);
        return true;
    });
}