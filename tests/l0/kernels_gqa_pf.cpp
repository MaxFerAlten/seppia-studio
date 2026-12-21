// L0: GQA prefill dense TC kernel (AMD wave32 WMMA port, phase 3C) —
// attn::gqa_prefill on a dense (non-sparse) schedule vs a scalar double
// reference: causal GQA attention O = softmax(Q K^T / sqrt(d)) V across the
// 32-token kv tiles, with causal+bounds masking on partial tiles and the
// online-softmax rescale. Covers the two KV formats the AMD launcher supports
// (bf16, fp8 e4m3 decode); SealKV and the sparse QSA path fail loud until
// phase 4. Small contexts (~1-2 MB) — runs alongside a live engine.
//
// Path coverage (dense): 4 kv tiles + causal masking (tokens=100), pos0
// prefix offset (pos0=1000), fp8 KV staging decode, gqa=1 mapping, and a
// sub-CTA edge case (rows < 64 with a partial last tile).
// Path coverage (sparse): mixed dense+sparse token split by budget, pos0 with
// a sparse-only split, fp8 KV, gqa=1, and multiple q-groups (gqa=16 -> 2 CTAs
// in z). Selections mimic the QSA indexer: per-query visible pool blocks only,
// some blocks skipped (negative entries exercise the validity mask).
#include "l0_common.h"

#ifdef SEPPIA_HIP_BACKEND
#include "kernels/attn_hip/gqa_qsa.h"
#else
#include "kernels/attn/gqa_qsa.h"
#endif
#include "seppia/kv.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

constexpr int k_d = attn::k_gqa_head_dim;  // 256

void test_gqa_pf_dense(const GpuContext& gpu, int tokens, int pos0, int q_heads, int kv_heads,
                       kv::Format fmt, uint64_t seed) {
    Rng rng(seed);
    const int kv_len = pos0 + tokens;
    const int gqa = q_heads / kv_heads;
    const double attn_scale = 1.0 / std::sqrt(static_cast<double>(k_d));
    const std::size_t kv_n = static_cast<std::size_t>(kv_len) * kv_heads * k_d;
    const std::size_t q_n = static_cast<std::size_t>(tokens) * q_heads * k_d;

    const auto q_f = randn_bf16(rng, q_n, 0.7);
    DeviceArray<uint16_t> d_q(to_bf16(q_f));

    // KV caches in their post-quantization values; the reference consumes the
    // SAME quantized values, so the comparison isolates kernel arithmetic.
    std::vector<double> k_ref(kv_n), v_ref(kv_n);
    std::unique_ptr<DeviceArray<uint16_t>> d_k, d_v;
    std::unique_ptr<DeviceArray<uint8_t>> d_k8, d_v8;
    if (fmt == kv::Format::bf16) {
        const auto k_f = randn_bf16(rng, kv_n, 0.7);
        const auto v_f = randn_bf16(rng, kv_n, 0.7);
        for (std::size_t i = 0; i < kv_n; ++i) {
            k_ref[i] = k_f[i];
            v_ref[i] = v_f[i];
        }
        d_k = std::make_unique<DeviceArray<uint16_t>>(to_bf16(k_f));
        d_v = std::make_unique<DeviceArray<uint16_t>>(to_bf16(v_f));
    } else {
        const auto k_f = randn(rng, kv_n, 0.7);
        const auto v_f = randn(rng, kv_n, 0.7);
        std::vector<uint8_t> k8(kv_n), v8(kv_n);
        for (std::size_t i = 0; i < kv_n; ++i) {
            k8[i] = f32_to_e4m3(k_f[i]);
            v8[i] = f32_to_e4m3(v_f[i]);
            k_ref[i] = static_cast<double>(fp8_e4m3_to_f32(k8[i]));
            v_ref[i] = static_cast<double>(fp8_e4m3_to_f32(v8[i]));
        }
        d_k8 = std::make_unique<DeviceArray<uint8_t>>(std::span<const uint8_t>(k8));
        d_v8 = std::make_unique<DeviceArray<uint8_t>>(std::span<const uint8_t>(v8));
    }

    DeviceArray<uint16_t> d_out(q_n);

    attn::GqaPrefill args{};
    args.q = d_q.get();
    args.format = fmt;
    args.k_cache = fmt == kv::Format::bf16 ? static_cast<const void*>(d_k->get())
                                           : static_cast<const void*>(d_k8->get());
    args.v_cache = fmt == kv::Format::bf16 ? static_cast<const void*>(d_v->get())
                                           : static_cast<const void*>(d_v8->get());
    args.tokens = tokens;
    args.pos0 = pos0;
    args.kv_len = kv_len;
    args.out = d_out.get();
    args.shape = attn::GqaShape{q_heads, kv_heads, k_d};
    attn::gqa_prefill(args, gpu.stream.get());
    gpu.sync();

    const auto got = bf16_download(d_out);

    // Scalar double reference: full causal GQA attention, dense schedule.
    std::vector<double> ref(q_n);
    std::vector<double> scores(static_cast<std::size_t>(kv_len));
    for (int t = 0; t < tokens; ++t) {
        const int pos = pos0 + t;
        const int j_end = std::min(pos, kv_len - 1) + 1;
        for (int h = 0; h < q_heads; ++h) {
            const int g = h / gqa;
            const float* const qv = q_f.data() + static_cast<std::size_t>(t) * q_heads * k_d +
                                    static_cast<std::size_t>(h) * k_d;
            double mx = -std::numeric_limits<double>::infinity();
            for (int j = 0; j < j_end; ++j) {
                const double* const kv =
                    k_ref.data() + (static_cast<std::size_t>(j) * kv_heads + g) * k_d;
                double dot = 0.0;
                for (int d = 0; d < k_d; ++d) dot += static_cast<double>(qv[d]) * kv[d];
                scores[static_cast<std::size_t>(j)] = dot * attn_scale;
                mx = std::max(mx, scores[static_cast<std::size_t>(j)]);
            }
            double sum = 0.0;
            for (int j = 0; j < j_end; ++j) {
                const double p = std::exp(scores[static_cast<std::size_t>(j)] - mx);
                scores[static_cast<std::size_t>(j)] = p;
                sum += p;
            }
            double* const orow = ref.data() +
                                 (static_cast<std::size_t>(t) * q_heads + h) * k_d;
            for (int d = 0; d < k_d; ++d) {
                double acc = 0.0;
                for (int j = 0; j < j_end; ++j) {
                    acc += scores[static_cast<std::size_t>(j)] *
                           v_ref[(static_cast<std::size_t>(j) * kv_heads + g) * k_d + d];
                }
                orow[d] = acc / sum;
            }
        }
    }

    const OracleCheck chk{"gqa_pf", 0.05, 0.02, 0.01};
    SEPPIA_TEST_CHECK(chk(got, ref));
    std::printf("  gqa_pf fmt=%s tokens=%d pos0=%d qh=%d kvh=%d rel_l2=%.5f: ok\n",
                fmt == kv::Format::bf16 ? "bf16" : "fp8", tokens, pos0, q_heads, kv_heads,
                rel_l2(got, ref));
}

void test_gqa_pf_sparse(const GpuContext& gpu, int tokens, int pos0, int q_heads, int kv_heads,
                        int top_blocks, int ratio, kv::Format fmt, uint64_t seed) {
    Rng rng(seed);
    const int kv_len = pos0 + tokens;
    const int gqa = q_heads / kv_heads;
    const double attn_scale = 1.0 / std::sqrt(static_cast<double>(k_d));
    const std::size_t kv_n = static_cast<std::size_t>(kv_len) * kv_heads * k_d;
    const std::size_t q_n = static_cast<std::size_t>(tokens) * q_heads * k_d;
    const int budget = top_blocks * ratio;

    const auto q_f = randn_bf16(rng, q_n, 0.7);
    DeviceArray<uint16_t> d_q(to_bf16(q_f));

    std::vector<double> k_ref(kv_n), v_ref(kv_n);
    std::unique_ptr<DeviceArray<uint16_t>> d_k, d_v;
    std::unique_ptr<DeviceArray<uint8_t>> d_k8, d_v8;
    if (fmt == kv::Format::bf16) {
        const auto k_f = randn_bf16(rng, kv_n, 0.7);
        const auto v_f = randn_bf16(rng, kv_n, 0.7);
        for (std::size_t i = 0; i < kv_n; ++i) {
            k_ref[i] = k_f[i];
            v_ref[i] = v_f[i];
        }
        d_k = std::make_unique<DeviceArray<uint16_t>>(to_bf16(k_f));
        d_v = std::make_unique<DeviceArray<uint16_t>>(to_bf16(v_f));
    } else {
        const auto k_f = randn(rng, kv_n, 0.7);
        const auto v_f = randn(rng, kv_n, 0.7);
        std::vector<uint8_t> k8(kv_n), v8(kv_n);
        for (std::size_t i = 0; i < kv_n; ++i) {
            k8[i] = f32_to_e4m3(k_f[i]);
            v8[i] = f32_to_e4m3(v_f[i]);
            k_ref[i] = static_cast<double>(fp8_e4m3_to_f32(k8[i]));
            v_ref[i] = static_cast<double>(fp8_e4m3_to_f32(v8[i]));
        }
        d_k8 = std::make_unique<DeviceArray<uint8_t>>(std::span<const uint8_t>(k8));
        d_v8 = std::make_unique<DeviceArray<uint8_t>>(std::span<const uint8_t>(v8));
    }

    // Deterministic pseudo-QSA selections: query qi sees pool blocks
    // 0..(pos0+qi+1)/ratio-1; block b is selected when (b*13 + qi*7) % 11 < 5
    // (the rest stay -1 -> the kernel's validity mask drops them).
    std::vector<int32_t> sel(static_cast<std::size_t>(tokens) * top_blocks, -1);
    for (int qi = 0; qi < tokens; ++qi) {
        const int n_pool_q = (pos0 + qi + 1) / ratio;
        for (int b = 0; b < top_blocks && b < n_pool_q; ++b) {
            if ((b * 13 + qi * 7) % 11 < 5) sel[static_cast<std::size_t>(qi) * top_blocks + b] = b;
        }
    }
    DeviceArray<int32_t> d_sel(sel);

    DeviceArray<uint16_t> d_out(q_n);

    attn::GqaPrefill args{};
    args.q = d_q.get();
    args.format = fmt;
    args.k_cache = fmt == kv::Format::bf16 ? static_cast<const void*>(d_k->get())
                                           : static_cast<const void*>(d_k8->get());
    args.v_cache = fmt == kv::Format::bf16 ? static_cast<const void*>(d_v->get())
                                           : static_cast<const void*>(d_v8->get());
    args.tokens = tokens;
    args.pos0 = pos0;
    args.kv_len = kv_len;
    args.selected_blocks = d_sel.get();
    args.top_blocks = top_blocks;
    args.compress_ratio = ratio;
    args.budget_tokens = budget;
    args.out = d_out.get();
    args.shape = attn::GqaShape{q_heads, kv_heads, k_d};
    attn::gqa_prefill(args, gpu.stream.get());
    gpu.sync();

    const auto got = bf16_download(d_out);

    // Scalar double reference: the dense prefix is plain causal attention;
    // sparse queries attend to the selected block tokens + the pool tail.
    const int dense_tokens = std::clamp(budget - pos0, 0, tokens);
    std::vector<double> ref(q_n);
    std::vector<double> scores(static_cast<std::size_t>(kv_len));
    std::vector<int> vis;
    for (int t = 0; t < tokens; ++t) {
        const int pos = pos0 + t;
        int j_end;
        vis.clear();
        if (t < dense_tokens) {
            j_end = std::min(pos, kv_len - 1) + 1;
            for (int j = 0; j < j_end; ++j) vis.push_back(j);
        } else {
            const int kv_end = std::min(pos + 1, kv_len);
            const int n_pool = kv_end / ratio;
            const int tail_start = n_pool * ratio;
            for (int b = 0; b < top_blocks; ++b) {
                const int blk = sel[static_cast<std::size_t>(t) * top_blocks + b];
                if (blk >= 0) {
                    for (int rem = 0; rem < ratio; ++rem) vis.push_back(blk * ratio + rem);
                }
            }
            for (int j = tail_start; j < kv_end; ++j) vis.push_back(j);
            j_end = static_cast<int>(vis.size());
        }
        for (int h = 0; h < q_heads; ++h) {
            const int g = h / gqa;
            const float* const qv =
                q_f.data() + static_cast<std::size_t>(t) * q_heads * k_d + static_cast<std::size_t>(h) * k_d;
            double mx = -std::numeric_limits<double>::infinity();
            for (int vi = 0; vi < j_end; ++vi) {
                const int j = vis[static_cast<std::size_t>(vi)];
                const double* const kv = k_ref.data() + (static_cast<std::size_t>(j) * kv_heads + g) * k_d;
                double dot = 0.0;
                for (int d = 0; d < k_d; ++d) dot += static_cast<double>(qv[d]) * kv[d];
                scores[static_cast<std::size_t>(vi)] = dot * attn_scale;
                mx = std::max(mx, scores[static_cast<std::size_t>(vi)]);
            }
            double sum = 0.0;
            for (int vi = 0; vi < j_end; ++vi) {
                const double p = std::exp(scores[static_cast<std::size_t>(vi)] - mx);
                scores[static_cast<std::size_t>(vi)] = p;
                sum += p;
            }
            double* const orow = ref.data() + (static_cast<std::size_t>(t) * q_heads + h) * k_d;
            for (int d = 0; d < k_d; ++d) {
                double acc = 0.0;
                for (int vi = 0; vi < j_end; ++vi) {
                    const int j = vis[static_cast<std::size_t>(vi)];
                    acc += scores[static_cast<std::size_t>(vi)] *
                           v_ref[(static_cast<std::size_t>(j) * kv_heads + g) * k_d + d];
                }
                // Empty attention set (no selected blocks + no tail tokens):
                // the kernel defines this as zero output (invl = 0 when l = 0);
                // mirror it here — acc/sum would be 0/0 = NaN.
                orow[d] = sum > 0.0 ? acc / sum : 0.0;
            }
        }
    }

    const OracleCheck chk{"gqa_pf_sp", 0.05, 0.02, 0.01};
    SEPPIA_TEST_CHECK(chk(got, ref));
    std::printf("  gqa_pf_sp fmt=%s tokens=%d pos0=%d qh=%d kvh=%d top=%d r=%d dense=%d rel_l2=%.5f: ok\n",
                fmt == kv::Format::bf16 ? "bf16" : "fp8", tokens, pos0, q_heads, kv_heads, top_blocks,
                ratio, dense_tokens, rel_l2(got, ref));
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_gqa_pf", [] {
        GpuContext gpu;
        // Multi-tile causal (4 kv tiles), pos0 prefix offset, fp8 KV decode,
        // gqa=1 mapping, sub-CTA edge (rows < 64, partial last tile).
        test_gqa_pf_dense(gpu, 100, 0, 8, 2, kv::Format::bf16, 401);
        test_gqa_pf_dense(gpu, 40, 1000, 8, 2, kv::Format::bf16, 402);
        test_gqa_pf_dense(gpu, 100, 0, 8, 2, kv::Format::fp8, 403);
        test_gqa_pf_dense(gpu, 70, 0, 2, 2, kv::Format::bf16, 404);
        test_gqa_pf_dense(gpu, 5, 0, 8, 2, kv::Format::bf16, 405);
        // Sparse (QSA selected-blocks + tail) mixed with the dense budget
        // prefix: mixed split, sparse-only with a pos0 prefix, fp8 KV, gqa=1,
        // two q-groups (gqa=16 -> grid.z = 2), and a multi-chunk slot loop
        // (total_slots > 64 -> warp0 carries online-softmax state across two
        // 16-slot chunks — the production main path, where Qwen4's
        // indexer_budget=2048 / ratio=4 gives ~32 chunks per warp).
        test_gqa_pf_sparse(gpu, 32, 0, 8, 2, 4, 4, kv::Format::bf16, 411);
        test_gqa_pf_sparse(gpu, 16, 100, 8, 2, 6, 4, kv::Format::bf16, 412);
        test_gqa_pf_sparse(gpu, 32, 0, 8, 2, 4, 4, kv::Format::fp8, 413);
        test_gqa_pf_sparse(gpu, 16, 0, 2, 2, 3, 4, kv::Format::bf16, 414);
        test_gqa_pf_sparse(gpu, 12, 0, 16, 1, 2, 4, kv::Format::bf16, 415);
        test_gqa_pf_sparse(gpu, 8, 64, 8, 2, 17, 4, kv::Format::bf16, 416);
        return true;
    });
}