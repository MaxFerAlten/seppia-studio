#include "l0_common.h"

#include "kernels/loop_hip/loop_lora.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace loop = seppia::kernels::loop;

namespace {

struct Case {
    const char* name;
    int tokens;
    int in_dim;
    int out_dim;
    int rank;
};

struct Variant {
    const char* name;
    float cd;
    bool use_flag;
};

constexpr double k_max_abs_tol = 2e-4;
constexpr double k_rel_l2_tol = 2e-5;
constexpr int k_runs = 3;

bool run_variant(GpuContext& ctx, const Case& c, const std::vector<float>& x,
                 const std::vector<float>& a, const std::vector<float>& b,
                 const std::vector<float>& y, const std::vector<float>& flag,
                 const Variant& v) {
    std::vector<float> ref = y;
    loop::lora_delta_ref(x.data(), a.data(), b.data(), ref.data(), c.tokens, c.in_dim,
                         c.out_dim, c.rank, v.use_flag ? flag.data() : nullptr, v.cd);
    const std::vector<double> ref64 = to_f64(ref);

    DeviceArray<float> d_x(x);
    DeviceArray<float> d_a(a);
    DeviceArray<float> d_b(b);
    DeviceArray<float> d_y(y);
    DeviceArray<float> d_flag(flag);
    DeviceArray<float> d_tmp(loop::lora_workspace_floats(c.tokens, c.rank));

    std::vector<float> first;
    double worst_abs = 0.0;
    double worst_rel = 0.0;
    bool deterministic = true;
    for (int run = 0; run < k_runs; ++run) {
        d_y.upload(y);
        loop::lora_delta(d_x.get(), d_a.get(), d_b.get(), d_y.get(), c.tokens, c.in_dim,
                         c.out_dim, c.rank, v.use_flag ? d_flag.get() : nullptr, v.cd,
                         d_tmp.get(), ctx.stream.get());
        ctx.sync();
        const std::vector<float> out = d_y.download();
        if (run == 0) {
            first = out;
            worst_abs = max_abs(out, ref64);
            worst_rel = rel_l2(out, ref64);
        } else if (std::memcmp(first.data(), out.data(), first.size() * sizeof(float)) != 0) {
            deterministic = false;
        }
    }

    const bool in_tol = worst_abs <= k_max_abs_tol && worst_rel <= k_rel_l2_tol;
    const bool ok = in_tol && deterministic;
    std::printf("%s lora %-9s %-10s tokens=%d in=%d out=%d rank=%d cd=%.2f flag=%s "
                "max_abs=%.3e rel_l2=%.3e det_x%d=%s\n",
                ok ? "PASS" : "FAIL", c.name, v.name, c.tokens, c.in_dim, c.out_dim, c.rank,
                static_cast<double>(v.cd), v.use_flag ? "yes" : "none", worst_abs, worst_rel,
                k_runs, deterministic ? "yes" : "NO");
    return ok;
}

bool run_case(GpuContext& ctx, Rng& rng, const Case& c) {
    const std::size_t x_elems = static_cast<std::size_t>(c.tokens) * static_cast<std::size_t>(c.in_dim);
    const std::size_t a_elems = static_cast<std::size_t>(c.rank) * static_cast<std::size_t>(c.in_dim);
    const std::size_t b_elems = static_cast<std::size_t>(c.out_dim) * static_cast<std::size_t>(c.rank);
    const std::size_t y_elems = static_cast<std::size_t>(c.tokens) * static_cast<std::size_t>(c.out_dim);

    const std::vector<float> x = randn(rng, x_elems, 1.0);
    const std::vector<float> a = randn(rng, a_elems, 1.0 / std::sqrt(static_cast<double>(c.in_dim)));
    const std::vector<float> b = randn(rng, b_elems, 1.0 / std::sqrt(static_cast<double>(c.rank)));
    const std::vector<float> y = randn(rng, y_elems, 1.0);

    // Mixed flags incl. the strict > 0.5 edge: only t % 4 == 0 scales.
    static const float k_pattern[4] = {1.0f, 0.5f, 0.25f, 0.0f};
    std::vector<float> flag(static_cast<std::size_t>(c.tokens));
    for (int t = 0; t < c.tokens; ++t) flag[static_cast<std::size_t>(t)] = k_pattern[t % 4];

    const Variant variants[] = {
        {"no_scale", 1.0f, true},   // cd == 1: the scale kernel must not run
        {"cd_0.25", 0.25f, true},
        {"no_flag", 0.25f, false},
    };
    bool ok = true;
    for (const Variant& v : variants) {
        ok = run_variant(ctx, c, x, a, b, y, flag, v) && ok;
    }
    return ok;
}

bool test_sticky_gate() {
    std::vector<float> flags(8);
    loop::StickyCloseGate gate;

    const std::vector<int32_t> seq_a = {5, 6, loop::kLoopThinkEndId, 7};
    gate.update(seq_a.data(), 4, 0, flags.data());
    SEPPIA_TEST_EQ(gate.close_pos, int64_t{2});
    for (int t = 0; t < 4; ++t) SEPPIA_TEST_EQ(flags[t], t < 2 ? 0.0f : 1.0f);

    // Continuation past the close position: sticky open, later </think> ignored.
    const std::vector<int32_t> seq_b = {loop::kLoopThinkEndId, 1, 2, 3};
    gate.update(seq_b.data(), 4, 4, flags.data());
    SEPPIA_TEST_EQ(gate.close_pos, int64_t{2});
    for (int t = 0; t < 4; ++t) SEPPIA_TEST_EQ(flags[t], 1.0f);

    // Rewind to <= close_pos re-opens the gate; no </think> in the window -> all zero.
    const std::vector<int32_t> seq_c = {7, 8, 9, 10};
    gate.update(seq_c.data(), 4, 1, flags.data());
    SEPPIA_TEST_EQ(gate.close_pos, loop::StickyCloseGate::k_open);
    for (int t = 0; t < 4; ++t) SEPPIA_TEST_EQ(flags[t], 0.0f);

    // New sequence at pos0 == 0 with </think> first.
    const std::vector<int32_t> seq_d = {loop::kLoopThinkEndId, 3};
    gate.update(seq_d.data(), 2, 0, flags.data());
    SEPPIA_TEST_EQ(gate.close_pos, int64_t{0});
    for (int t = 0; t < 2; ++t) SEPPIA_TEST_EQ(flags[t], 1.0f);

    // Rewind exactly to close_pos also re-opens (reference uses `pos0 <= close_pos_`).
    loop::StickyCloseGate gate2;
    const std::vector<int32_t> seq_e = {1, 2, loop::kLoopThinkEndId, 4};
    gate2.update(seq_e.data(), 4, 0, flags.data());
    SEPPIA_TEST_EQ(gate2.close_pos, int64_t{2});
    const std::vector<int32_t> seq_f = {9, 9, 9};
    gate2.update(seq_f.data(), 3, 2, flags.data());
    SEPPIA_TEST_EQ(gate2.close_pos, loop::StickyCloseGate::k_open);
    for (int t = 0; t < 3; ++t) SEPPIA_TEST_EQ(flags[t], 0.0f);

    std::printf("PASS sticky gate (sticky close / rewind / new sequence)\n");
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_loop_lora", [] {
        GpuContext ctx;
        Rng rng(20261212);
        bool ok = true;
        const Case cases[] = {
            {"decode_1", 1, 2048, 2048, 128},
            {"decode_4", 4, 2048, 2048, 128},
            {"prefill_8", 8, 2048, 2048, 128},
            {"generic", 3, 600, 320, 13},
        };
        for (const Case& c : cases) ok = run_case(ctx, rng, c) && ok;
        ok = test_sticky_gate() && ok;
        SEPPIA_TEST_CHECK(ok);
    });
}
