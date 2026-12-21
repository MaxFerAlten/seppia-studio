// L0: GQA decode scalar kernel (Qwen4 GQA family) — attn::gqa_decode vs a
// scalar double reference. Covers the live scalar path that the HIP interim
// routing (chunk D0b) funnels every decode through until the AMD WMMA TC ports
// land (chunks D1/D2): dense multi-token (MTP width), split-KV with the
// partials reducer, sparse QSA selections (pseudo-indexer blocks + pool tail),
// gqa=12 two-q-group mapping with idle warps, fp8 KV staging, and the empty
// attention-set edge (zero output, no NaN — the kernel defines inv_l = 0 when
// l = 0, in both the main kernel and the reducer). Small contexts (~0.5 MB) —
// runs alongside a live engine.
//
// The reference mirrors the kernel's slot semantics exactly: sparse tokens
// attend to {valid selected-block tokens} U {pool tail} (invalid block ids are
// dropped, not masked); dense tokens attend causally over 0..pos0+mi.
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
#include <limits>
#include <memory>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::test::l0;
namespace attn = seppia::kernels::attn;

constexpr int k_d = attn::k_gqa_head_dim;  // 256

enum class SparseMode { kNone, kPseudoQsa, kAllInvalid };

void test_gqa_dec(const GpuContext& gpu, int m, int pos0, int q_heads, int kv_heads, int top_blocks,
                  int ratio, int budget, kv::Format fmt, SparseMode sparse_mode, uint64_t seed) {
    Rng rng(seed);
    const int kv_len = pos0 + m;
    const int gqa = q_heads / kv_heads;
    const double attn_scale = 1.0 / std::sqrt(static_cast<double>(k_d));
    const std::size_t kv_n = static_cast<std::size_t>(kv_len) * kv_heads * k_d;
    const std::size_t q_n = static_cast<std::size_t>(m) * q_heads * k_d;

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
        std::vector<uint8_t> k8(kv_n), v8(kv_n);
        const auto k_f = randn_bf16(rng, kv_n, 0.7);
        const auto v_f = randn_bf16(rng, kv_n, 0.7);
        for (std::size_t i = 0; i < kv_n; ++i) {
            k8[i] = f32_to_e4m3(k_f[i]);
            v8[i] = f32_to_e4m3(v_f[i]);
            k_ref[i] = static_cast<double>(fp8_e4m3_to_f32(k8[i]));
            v_ref[i] = static_cast<double>(fp8_e4m3_to_f32(v8[i]));
        }
        d_k8 = std::make_unique<DeviceArray<uint8_t>>(std::span<const uint8_t>(k8));
        d_v8 = std::make_unique<DeviceArray<uint8_t>>(std::span<const uint8_t>(v8));
    }

    // Deterministic pseudo-QSA selections (same pattern as the prefill test):
    // query mi sees pool blocks 0..(pos0+mi+1)/ratio-1; block b is selected
    // when (b*13 + mi*7) % 11 < 5 (the rest stay -1 -> dropped by the kernel).
    std::vector<int32_t> sel;
    DeviceArray<int32_t> d_sel;
    if (sparse_mode != SparseMode::kNone) {
        sel.assign(static_cast<std::size_t>(m) * top_blocks, -1);
        if (sparse_mode == SparseMode::kPseudoQsa) {
            for (int mi = 0; mi < m; ++mi) {
                const int n_pool_q = (pos0 + mi + 1) / ratio;
                for (int b = 0; b < top_blocks && b < n_pool_q; ++b) {
                    if ((b * 13 + mi * 7) % 11 < 5) {
                        sel[static_cast<std::size_t>(mi) * top_blocks + b] = b;
                    }
                }
            }
        }
        d_sel = DeviceArray<int32_t>(sel);
    }

    DeviceArray<uint16_t> d_out(q_n);
    const attn::GqaShape shape{q_heads, kv_heads, k_d};
    const std::size_t scratch_bytes = attn::gqa_decode_scratch_bytes(m, shape);
    DeviceArray<float> d_scratch(scratch_bytes / sizeof(float));

    attn::GqaDecode args{};
    args.q = d_q.get();
    args.format = fmt;
    args.k_cache = fmt == kv::Format::bf16 ? static_cast<const void*>(d_k->get())
                                           : static_cast<const void*>(d_k8->get());
    args.v_cache = fmt == kv::Format::bf16 ? static_cast<const void*>(d_v->get())
                                           : static_cast<const void*>(d_v8->get());
    args.m = m;
    args.pos0 = pos0;
    args.max_ctx_tokens = kv_len;
    args.selected_blocks = sparse_mode != SparseMode::kNone ? d_sel.get() : nullptr;
    args.top_blocks = sparse_mode != SparseMode::kNone ? top_blocks : 0;
    args.compress_ratio = ratio;
    args.budget_tokens = budget;
    args.scratch = d_scratch.get();
    args.scratch_bytes = scratch_bytes;
    args.out = d_out.get();
    args.shape = shape;
    attn::gqa_decode(args, gpu.stream.get());
    gpu.sync();

    const auto got = bf16_download(d_out);

    // Scalar double reference.
    std::vector<double> ref(q_n);
    std::vector<int> vis;
    for (int mi = 0; mi < m; ++mi) {
        const int ctx = pos0 + mi + 1;
        vis.clear();
        const bool is_sparse = (sparse_mode != SparseMode::kNone && ctx > budget);
        if (!is_sparse) {
            for (int j = 0; j < ctx; ++j) vis.push_back(j);
        } else {
            const int n_pool = ctx / ratio;
            const int tail_start = n_pool * ratio;
            for (int b = 0; b < top_blocks; ++b) {
                const int blk = sel[static_cast<std::size_t>(mi) * top_blocks + b];
                if (blk >= 0 && blk < n_pool) {
                    for (int r = 0; r < ratio; ++r) {
                        const int j = blk * ratio + r;
                        if (j < ctx) vis.push_back(j);
                    }
                }
            }
            for (int j = tail_start; j < ctx; ++j) vis.push_back(j);
        }
        for (int hq = 0; hq < q_heads; ++hq) {
            const int g = hq / gqa;
            const float* const qv = q_f.data() + static_cast<std::size_t>(mi) * q_heads * k_d +
                                   static_cast<std::size_t>(hq) * k_d;
            double mx = -std::numeric_limits<double>::infinity();
            std::vector<double> sc(vis.size());
            for (std::size_t vi = 0; vi < vis.size(); ++vi) {
                const int j = vis[vi];
                const double* const kv =
                    k_ref.data() + (static_cast<std::size_t>(j) * kv_heads + g) * k_d;
                double dot = 0.0;
                for (int d = 0; d < k_d; ++d) dot += static_cast<double>(qv[d]) * kv[d];
                sc[vi] = dot * attn_scale;
                mx = std::max(mx, sc[vi]);
            }
            double sum = 0.0;
            for (std::size_t vi = 0; vi < vis.size(); ++vi) {
                sc[vi] = std::exp(sc[vi] - mx);
                sum += sc[vi];
            }
            double* const orow =
                ref.data() + (static_cast<std::size_t>(mi) * q_heads + hq) * k_d;
            for (int d = 0; d < k_d; ++d) {
                double acc = 0.0;
                for (std::size_t vi = 0; vi < vis.size(); ++vi) {
                    const int j = vis[vi];
                    acc += sc[vi] * v_ref[(static_cast<std::size_t>(j) * kv_heads + g) * k_d + d];
                }
                // Empty attention set: the kernel defines zero output (inv_l = 0
                // when l = 0, main kernel and reducer alike); mirror it here —
                // acc/sum would be 0/0 = NaN.
                orow[d] = sum > 0.0 ? acc / sum : 0.0;
            }
        }
    }

    const OracleCheck chk{"gqa_dec", 0.05, 0.02, 0.01};
    SEPPIA_TEST_CHECK(chk(got, ref));
    std::printf(
        "  gqa_dec m=%d pos0=%d qh=%d kvh=%d top=%d r=%d budget=%d fmt=%s sparse=%d rel_l2=%.5f: ok\n",
        m, pos0, q_heads, kv_heads, top_blocks, ratio, budget,
        fmt == kv::Format::bf16 ? "bf16" : "fp8", static_cast<int>(sparse_mode), rel_l2(got, ref));
}

}  // namespace

int main() {
    if (skip_without_gpu()) return seppia::test::k_skip_code;
    return seppia::test::run("kernels_gqa_dec", [] {
        GpuContext gpu;
        // Dense + split-KV reducer (eff_keys=301 > 256 -> splits ~19).
        test_gqa_dec(gpu, 1, 300, 8, 2, 0, 4, 4096, kv::Format::bf16, SparseMode::kNone, 421);
        // Dense multi-token (MTP width); host-direct short -> splits = 1.
        test_gqa_dec(gpu, 4, 100, 8, 2, 0, 4, 4096, kv::Format::bf16, SparseMode::kNone, 422);
        // Dense multi-token + splits (the production MTP combination: m>=2,
        // eff_keys > 256 -> scalar splits + reducer).
        test_gqa_dec(gpu, 4, 300, 8, 2, 0, 4, 4096, kv::Format::bf16, SparseMode::kNone, 427);
        // Sparse QSA (ctx > budget) + splits: selected blocks + pool tail.
        test_gqa_dec(gpu, 2, 300, 8, 2, 8, 4, 128, kv::Format::bf16, SparseMode::kPseudoQsa, 423);
        // gqa=12 -> two q-groups with idle warps; short dense -> splits = 1.
        test_gqa_dec(gpu, 1, 50, 24, 2, 0, 4, 4096, kv::Format::bf16, SparseMode::kNone, 424);
        // fp8 KV staging + splits.
        test_gqa_dec(gpu, 1, 300, 8, 2, 0, 4, 4096, kv::Format::fp8, SparseMode::kNone, 425);
        // Empty attention set (all blocks invalid, no tail): zero output, no NaN.
        test_gqa_dec(gpu, 1, 127, 8, 2, 8, 4, 64, kv::Format::bf16, SparseMode::kAllInvalid, 426);
        return true;
    });
}