#include "l0_common.h"

#include "kernels/loop_hip/loop_mixer.h"

#include <algorithm>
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
    int hidden;
    int rank;
};

constexpr double k_max_abs_tol = 2e-4;
constexpr double k_rel_l2_tol = 2e-5;
constexpr int k_runs = 3;

bool run_case(GpuContext& ctx, Rng& rng, const Case& c) {
    const std::size_t rows = static_cast<std::size_t>(c.tokens) * static_cast<std::size_t>(c.hidden);
    const std::size_t a_elems = static_cast<std::size_t>(c.rank) * static_cast<std::size_t>(c.hidden);
    const std::size_t b_elems = static_cast<std::size_t>(c.hidden) * static_cast<std::size_t>(c.rank);

    const std::vector<float> h = randn(rng, rows, 1.0);
    const std::vector<float> m_prev = randn(rng, rows, 1.0);
    std::vector<float> norm(static_cast<std::size_t>(c.hidden));
    for (float& v : norm) v = 1.0f + 0.25f * static_cast<float>(rng.normal());
    std::vector<float> gate(static_cast<std::size_t>(c.hidden));
    for (float& v : gate) v = static_cast<float>(sigmoid_f64(rng.normal()));
    const std::vector<float> mix_a = randn(rng, a_elems, 1.0 / std::sqrt(static_cast<double>(c.hidden)));
    const std::vector<float> mix_b = randn(rng, b_elems, 1.0 / std::sqrt(static_cast<double>(c.rank)));

    std::vector<float> ref(h.size());
    loop::cross_pass_mixer_ref(h.data(), m_prev.data(), norm.data(), gate.data(), mix_a.data(),
                               mix_b.data(), ref.data(), c.tokens, c.hidden, c.rank,
                               loop::kMixerEps);
    const std::vector<double> ref64 = to_f64(ref);

    DeviceArray<float> d_h(h);
    DeviceArray<float> d_m_prev(m_prev);
    DeviceArray<float> d_norm(norm);
    DeviceArray<float> d_gate(gate);
    DeviceArray<float> d_mix_a(mix_a);
    DeviceArray<float> d_mix_b(mix_b);
    DeviceArray<float> d_scratch(
        loop::mixer_workspace_floats(c.tokens, c.hidden, c.rank));

    std::vector<float> first;
    double worst_abs = 0.0;
    double worst_rel = 0.0;
    bool deterministic = true;
    for (int run = 0; run < k_runs; ++run) {
        d_h.upload(h);
        loop::cross_pass_mixer(d_h.get(), d_m_prev.get(), d_norm.get(), d_gate.get(),
                               d_mix_a.get(), d_mix_b.get(), c.tokens, c.hidden, c.rank,
                               loop::kMixerEps, d_scratch.get(), ctx.stream.get());
        ctx.sync();
        const std::vector<float> out = d_h.download();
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
    std::printf("%s mixer %-10s tokens=%d hidden=%d rank=%d max_abs=%.3e rel_l2=%.3e "
                "det_x%d=%s\n",
                ok ? "PASS" : "FAIL", c.name, c.tokens, c.hidden, c.rank, worst_abs, worst_rel,
                k_runs, deterministic ? "yes" : "NO");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_loop_mixer", [] {
        GpuContext ctx;
        Rng rng(20261211);
        bool ok = true;
        const Case cases[] = {
            {"decode_1", 1, loop::kMixerHidden, loop::kMixerRank},
            {"decode_4", 4, loop::kMixerHidden, loop::kMixerRank},
            {"prefill_8", 8, loop::kMixerHidden, loop::kMixerRank},
            {"generic", 2, 600, 13},
        };
        for (const Case& c : cases) ok = run_case(ctx, rng, c) && ok;
        SEPPIA_TEST_CHECK(ok);
    });
}
