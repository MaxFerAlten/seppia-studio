// L0: the generic wgemm body — the decode->bf16->mma path that every MoE
// prefill expert format funnels through on HIP (facts cc=7.5 gates the
// native s8/fp8/q8 launchers off, so wgemm_gate_up/wgemm_down IS the wgemm
// path there). Small hand-routed shapes (a few MB) so this test runs
// alongside a live engine; the full kernels_moe_experts prefill section
// needs several hundred MB and runs in a strata window.
//
// Coverage: gate_up interleaved + split and down; bf16 + nvfp4 expert
// formats; hand-built RouteWork (topk/route/combine have their own
// coverage). Reference: scalar double dot products over the bf16-rounded
// decoded weights; the activation mirrors swiglu_act<false> (plain SiLU*up,
// bf16-rounded gate/up).
//
// Known gap: the kH==0 out-of-range row clamp is not exercised (with
// inter % 64 == 0 the up-side ne = 2*inter divides k_tn exactly). The
// CUDA #else include branch below is speculative until the test is
// registered CUDA-side (HIP-only for now).
#include "l0_common.h"

#ifdef SEPPIA_HIP_BACKEND
#include "kernels/common_hip/quant_blocks.cuh"
#include "kernels/moe_hip/cache.h"
#include "kernels/moe_hip/moe.h"
#else
#include "kernels/common/quant_blocks.cuh"
#include "kernels/moe/cache.h"
#include "kernels/moe/moe.h"
#endif
#include "nn/moe.h"
#include "models/common/nvfp4_reorder.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace seppia;
using namespace seppia::test::l0;
namespace moe = seppia::kernels::moe;

namespace {

constexpr int k_h = 256;                  // hidden = wgemm k for gate_up
constexpr int k_i = 128;                  // inter   = wgemm k for down
constexpr int k_e = 2;                    // experts (hand routing: both per token)
constexpr int k_topk = 2;
constexpr int k_tokens = 8;
constexpr int k_pairs = k_tokens * k_topk;  // 16; tile 0 = pairs 0..7 (e0), tile 1 = 8..15 (e1)

// One expert weight set in kernel code layout: k_e experts, each `rows` x
// `cols`, expert stride = rows (the kernel indexes codes + (e*rows + r)*rb).
struct WMat {
    int rows = 0;
    int cols = 0;
    weights::ExpertFormat fmt = weights::ExpertFormat::nvfp4;
    std::vector<float> decoded;  // k_e*rows*cols, bf16-rounded (reference side)
    std::vector<uint8_t> codes;
    std::vector<uint8_t> scales;
    std::vector<float> factor;
};

WMat make_wmat(Rng& rng, int rows, int cols, weights::ExpertFormat fmt) {
    WMat m;
    m.rows = rows;
    m.cols = cols;
    m.fmt = fmt;
    const std::size_t n = static_cast<std::size_t>(k_e) * rows * cols;
    m.decoded.resize(n);
    const double sd = 0.03;
    if (fmt == weights::ExpertFormat::nvfp4) {
        m.codes.resize(n / 2);
        m.scales.resize(n / 16);
        m.factor.resize(k_e);
        for (uint8_t& c : m.codes) c = static_cast<uint8_t>(rng.next());
        for (uint8_t& s : m.scales) s = f32_to_e4m3(static_cast<float>(rng.uniform(16.0, 448.0)));
        for (int e = 0; e < k_e; ++e) {
            m.factor[e] =
                static_cast<float>(rng.uniform(0.5, 1.5) * (sd / 0.03) * 0.002 / 448.0 * 64.0);
        }
        for (int e = 0; e < k_e; ++e) {
            for (int r = 0; r < rows; ++r) {
                const std::size_t row_idx = static_cast<std::size_t>(e) * rows + r;
                model::dequant_nvfp4_native_row_f32(&m.codes[row_idx * (cols / 2)],
                                                    &m.scales[row_idx * (cols / 16)], cols,
                                                    &m.decoded[row_idx * cols], m.factor[e]);
                for (int c = 0; c < cols; ++c) {
                    m.decoded[row_idx * cols + c] = round_bf16_f32(m.decoded[row_idx * cols + c]);
                }
            }
        }
    } else if (fmt == weights::ExpertFormat::bf16) {
        const std::vector<float> vals = randn_bf16(rng, n, sd);
        m.decoded = vals;
        const std::vector<uint16_t> bf = to_bf16(vals);
        m.codes.resize(bf.size() * 2);
        std::memcpy(m.codes.data(), bf.data(), m.codes.size());
    }
    return m;
}

weights::Expert make_expert(const WMat& w13, const WMat& w2, bool split, DeviceArray<uint8_t>& d13c,
                            DeviceArray<uint8_t>& d13s, DeviceArray<float>& d13f,
                            DeviceArray<uint8_t>& d2c, DeviceArray<uint8_t>& d2s,
                            DeviceArray<float>& d2f) {
    weights::Expert e{};
    e.w13 = d13c.get();
    e.w13_scale = w13.fmt == weights::ExpertFormat::nvfp4
                       ? static_cast<const void*>(d13s.get())
                       : nullptr;
    e.w13_factor = w13.fmt == weights::ExpertFormat::nvfp4 ? d13f.get() : nullptr;
    e.w2 = d2c.get();
    e.w2_scale = w2.fmt == weights::ExpertFormat::nvfp4
                     ? static_cast<const void*>(d2s.get())
                     : nullptr;
    e.w2_factor = w2.fmt == weights::ExpertFormat::nvfp4 ? d2f.get() : nullptr;
    e.w13_format = w13.fmt;
    e.w2_format = w2.fmt;
    e.gate_up = split ? weights::GateUpLayout::split : weights::GateUpLayout::interleaved;
    return e;
}

// swiglu_act<false>: gate/up rounded to bf16, then plain SiLU*up.
double swiglu_ref(double g, double u) {
    const double gg = rbf(static_cast<float>(g));
    const double uu = rbf(static_cast<float>(u));
    const double sig = 1.0 / (1.0 + std::exp(-gg));
    return gg * sig * uu;
}

bool test_wgemm(const GpuContext& ctx, Rng& rng, bool split, weights::ExpertFormat fmt,
                bool mact2 = false) {
    // mact2: one tile with 24 pairs (12 tokens x topk 2, all -> expert 0) so
    // mact = min((24+15)/16, k_tm/16) = 2 — exercises the mt>0 path (mt
    // offsets in staging, A-fragment addressing and the epilogue). Default:
    // two 8-pair tiles (mact=1), 8 tokens.
    const int tokens = mact2 ? 12 : k_tokens;
    const int pairs = tokens * k_topk;
    const WMat w13 = make_wmat(rng, 2 * k_i, k_h, fmt);
    const WMat w2 = make_wmat(rng, k_h, k_i, fmt);

    DeviceArray<uint8_t> d13c(w13.codes), d13s(w13.scales);
    DeviceArray<float> d13f(w13.factor);
    DeviceArray<uint8_t> d2c(w2.codes), d2s(w2.scales);
    DeviceArray<float> d2f(w2.factor);
    const weights::Expert ex = make_expert(w13, w2, split, d13c, d13s, d13f, d2c, d2s, d2f);

    const std::vector<float> x = randn_bf16(rng, static_cast<std::size_t>(tokens) * k_h, 1.0);
    DeviceArray<uint16_t> d_x(to_bf16(x));
    DeviceArray<uint16_t> d_act(static_cast<std::size_t>(pairs) * k_i);
    DeviceArray<uint16_t> d_down(static_cast<std::size_t>(pairs) * k_h);

    // Hand-routed work. Default: pair p -> token p/k_topk, expert (p < pairs/2
    // ? 0 : 1); tiles: expert 0 covers pairs 0..pairs/2-1, expert 1 the rest.
    // mact2: one tile, all pairs -> expert 0.
    std::vector<moe::TileDesc> tiles(mact2 ? 1 : 2);
    if (mact2) {
        tiles[0] = moe::TileDesc{.expert = 0, .pair_begin = 0, .pairs = pairs};
    } else {
        tiles[0] = moe::TileDesc{.expert = 0, .pair_begin = 0, .pairs = pairs / 2};
        tiles[1] = moe::TileDesc{.expert = 1, .pair_begin = pairs / 2, .pairs = pairs / 2};
    }
    std::vector<int32_t> tiles_n(1, static_cast<int32_t>(tiles.size()));
    std::vector<int32_t> ptok(pairs), pdst(pairs);
    for (int p = 0; p < pairs; ++p) {
        ptok[p] = p / k_topk;
        pdst[p] = p;
    }
    DeviceArray<moe::TileDesc> d_tiles(tiles);
    DeviceArray<int32_t> d_tiles_n(tiles_n), d_ptok(ptok), d_pdst(pdst);

    moe::RouteWork work{};
    work.tiles_n = d_tiles_n.get();
    work.tiles = d_tiles.get();
    work.pair_token = d_ptok.get();
    work.pair_dst = d_pdst.get();
    work.shape = moe::Shape{
        .hidden = k_h, .inter = k_i, .experts = k_e, .top_k = k_topk, .softcap_act = false};

    moe::wgemm_gate_up(ex, d_x.get(), tokens, work, d_act.get(), nn::moe_policy(ctx.facts),
                       ctx.stream.get());
    ctx.sync();

    const auto act_g = bf16_download(d_act);
    std::vector<double> ref_a;
    ref_a.reserve(static_cast<std::size_t>(pairs) * k_i);
    for (int p = 0; p < pairs; ++p) {
        const int e = mact2 ? 0 : (p < pairs / 2 ? 0 : 1);
        const int t = ptok[p];
        for (int i = 0; i < k_i; ++i) {
            const int gr = split ? i : 2 * i;
            const int ur = split ? (k_i + i) : (2 * i + 1);
            const float* grow = &w13.decoded[(static_cast<std::size_t>(e) * 2 * k_i + gr) * k_h];
            const float* urow = &w13.decoded[(static_cast<std::size_t>(e) * 2 * k_i + ur) * k_h];
            double g = 0.0, u = 0.0;
            for (int c = 0; c < k_h; ++c) {
                const double xv = x[static_cast<std::size_t>(t) * k_h + c];
                g += static_cast<double>(grow[c]) * xv;
                u += static_cast<double>(urow[c]) * xv;
            }
            ref_a.push_back(swiglu_ref(g, u));
        }
    }
    char what[128];
    std::snprintf(what, sizeof(what), "wgemm gate_up %s/%s T=%d%s", weights::name_of(w13.fmt).data(),
                  split ? "split" : "interleaved", tokens, mact2 ? " mact2" : "");
    bool ok = OracleCheck{what, 1.0 / 64.0, 2e-3, 1.0}(act_g, ref_a);

    moe::wgemm_down(ex, d_act.get(), tokens, work, d_down.get(), nn::moe_policy(ctx.facts),
                    ctx.stream.get());
    ctx.sync();

    const auto down_g = bf16_download(d_down);
    std::vector<double> ref_d;
    ref_d.reserve(static_cast<std::size_t>(pairs) * k_h);
    for (int p = 0; p < pairs; ++p) {
        const int e = mact2 ? 0 : (p < pairs / 2 ? 0 : 1);
        for (int nn = 0; nn < k_h; ++nn) {
            const float* drow = &w2.decoded[(static_cast<std::size_t>(e) * k_h + nn) * k_i];
            double acc = 0.0;
            for (int c = 0; c < k_i; ++c) {
                acc += static_cast<double>(drow[c]) *
                       static_cast<double>(act_g[static_cast<std::size_t>(p) * k_i + c]);
            }
            ref_d.push_back(acc);
        }
    }
    std::snprintf(what, sizeof(what), "wgemm down %s T=%d%s", weights::name_of(w2.fmt).data(),
                  tokens, mact2 ? " mact2" : "");
    ok &= OracleCheck{what, 1.0 / 64.0, 1e-3, 1.0}(down_g, ref_d);
    return ok;
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_wgemm", [] {
        GpuContext ctx;
        Rng rng(31337);
        bool ok = true;
        ok &= test_wgemm(ctx, rng, false, weights::ExpertFormat::bf16);
        ok &= test_wgemm(ctx, rng, false, weights::ExpertFormat::nvfp4);
        ok &= test_wgemm(ctx, rng, true, weights::ExpertFormat::nvfp4);
        ok &= test_wgemm(ctx, rng, true, weights::ExpertFormat::bf16);
        ok &= test_wgemm(ctx, rng, false, weights::ExpertFormat::nvfp4, true);  // mact=2
        ok &= test_wgemm(ctx, rng, false, weights::ExpertFormat::bf16, true);   // mact=2
        SEPPIA_TEST_CHECK(ok);
    });
}