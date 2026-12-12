// L0 for the HIP port of dflash2::kernels::topk_merge (plan-mtp-and-moe-wmma
// step 2): the kernel must equal the exact global top-k per row, tie-break by
// smaller id (topk_better semantics), with output_multiplier / pre_softcap /
// row_map applied in kernel order (multiply, then softcap, then id map).
//
// Hardware-test stage: compiled here, run on the GPU box later.

#include "l0_common.h"
#include "models/common/dflash2.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using namespace seppia;
using namespace seppia::dflash2;
using namespace seppia::test::l0;

constexpr int32_t k_empty = 0x7FFFFFFF;

struct Pair {
    float v;
    int32_t id;
};

bool pair_better(const Pair& a, const Pair& b) {
    if (a.v != b.v) return a.v > b.v;
    return a.id < b.id;
}

void topk_merge_ref(const std::vector<float>& stage_vals, const std::vector<int32_t>& stage_ids,
                    int rows, int num_chunks, int top_k, float output_multiplier, float pre_softcap,
                    const std::vector<int32_t>& row_map, std::vector<int32_t>& out_ids,
                    std::vector<float>& out_vals) {
    const std::size_t total_out = static_cast<std::size_t>(rows) * top_k;
    out_ids.assign(total_out, k_empty);
    out_vals.assign(total_out, -std::numeric_limits<float>::infinity());
    const int per_row = num_chunks * top_k;
    for (int row = 0; row < rows; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * per_row;
        std::vector<Pair> cands;
        cands.reserve(static_cast<std::size_t>(per_row));
        for (int i = 0; i < per_row; ++i) {
            const int32_t id = stage_ids[base + static_cast<std::size_t>(i)];
            if (id == k_empty) continue;
            cands.push_back({stage_vals[base + static_cast<std::size_t>(i)], id});
        }
        std::sort(cands.begin(), cands.end(), pair_better);
        const int n = static_cast<int>(std::min<std::size_t>(cands.size(), static_cast<std::size_t>(top_k)));
        for (int k = 0; k < n; ++k) {
            float v = cands[static_cast<std::size_t>(k)].v * output_multiplier;
            if (pre_softcap > 0.0f) v = pre_softcap * std::tanh(v / pre_softcap);
            int32_t id = cands[static_cast<std::size_t>(k)].id;
            if (!row_map.empty() && id != k_empty) id = row_map[static_cast<std::size_t>(id)];
            out_ids[static_cast<std::size_t>(row) * top_k + k] = id;
            out_vals[static_cast<std::size_t>(row) * top_k + k] = v;
        }
    }
}

void check_case(GpuContext& ctx, int rows, int num_chunks, int top_k, float output_multiplier,
                float pre_softcap, const std::vector<int32_t>& row_map,
                const std::vector<float>& stage_vals, const std::vector<int32_t>& stage_ids) {
    DeviceArray<float> vals_in(stage_vals);
    DeviceArray<int32_t> ids_in(stage_ids);
    const std::size_t total_out = static_cast<std::size_t>(rows) * top_k;
    DeviceArray<int32_t> ids_out(total_out);
    DeviceArray<float> vals_out(total_out);

    dflash2::kernels::topk_merge(vals_in.get(), ids_in.get(), rows, num_chunks, top_k,
                                 output_multiplier, pre_softcap, ids_out.get(), vals_out.get(),
                                 ctx.stream.get(), row_map.empty() ? nullptr : row_map.data());
    ctx.sync();

    std::vector<int32_t> ref_ids;
    std::vector<float> ref_vals;
    topk_merge_ref(stage_vals, stage_ids, rows, num_chunks, top_k, output_multiplier, pre_softcap,
                   row_map, ref_ids, ref_vals);

    const auto got_ids = ids_out.download();
    const auto got_vals = vals_out.download();
    SEPPIA_TEST_EQ(got_ids.size(), ref_ids.size());
    SEPPIA_TEST_EQ(got_vals.size(), ref_vals.size());
    for (std::size_t i = 0; i < ref_ids.size(); ++i) {
        SEPPIA_TEST_EQ(got_ids[i], ref_ids[i]);
        if (ref_ids[i] == k_empty) {
            SEPPIA_TEST_CHECK(std::isinf(got_vals[i]) && got_vals[i] < 0.0f);
        } else {
            SEPPIA_TEST_NEAR(got_vals[i], ref_vals[i], 1e-5f);
        }
    }
}

std::vector<float> rand_vals(Rng& rng, std::size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = static_cast<float>(rng.uniform(lo, hi));
    return v;
}

std::vector<int32_t> iota_ids(std::size_t n, int32_t off = 0) {
    std::vector<int32_t> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(i) + off;
    return v;
}

void test_basic(GpuContext& ctx) {
    // One chunk == top_k: the fold is a pure sort of a single list.
    Rng rng(11);
    const int rows = 2, top_k = 8, num_chunks = 1;
    const std::size_t n = static_cast<std::size_t>(rows) * num_chunks * top_k;
    check_case(ctx, rows, num_chunks, top_k, 1.0f, 0.0f, {}, rand_vals(rng, n, -1.0f, 1.0f),
               iota_ids(n));
}

void test_multi_chunk(GpuContext& ctx) {
    // num_chunks > 1: cross-chunk fold must pick the global top-k.
    Rng rng(12);
    const int rows = 2, top_k = 8, num_chunks = 4;
    const std::size_t n = static_cast<std::size_t>(rows) * num_chunks * top_k;
    check_case(ctx, rows, num_chunks, top_k, 1.0f, 0.0f, {}, rand_vals(rng, n, -1.0f, 1.0f),
               iota_ids(n));
}

void test_ties(GpuContext& ctx) {
    // Equal values across chunks: tie-break by smaller id decides the order.
    const int rows = 1, top_k = 4, num_chunks = 2;
    const std::vector<float> vals = {5.0f, 5.0f, 5.0f, 2.0f, 1.0f, 0.0f, -1.0f, -2.0f};
    const std::vector<int32_t> ids = {3, 1, 7, 0, 2, 4, 5, 6};
    check_case(ctx, rows, num_chunks, top_k, 1.0f, 0.0f, {}, vals, ids);
}

void test_sparse(GpuContext& ctx) {
    // Fewer valid candidates than top_k: empty slots stay sentinel / -inf.
    const int rows = 1, top_k = 8, num_chunks = 2;
    std::vector<float> vals(16, 0.0f);
    std::vector<int32_t> ids(16, k_empty);
    vals[0] = 3.0f;
    ids[0] = 10;
    vals[5] = 9.0f;
    ids[5] = 2;
    vals[9] = 1.0f;
    ids[9] = 7;
    check_case(ctx, rows, num_chunks, top_k, 1.0f, 0.0f, {}, vals, ids);
}

void test_rowmap_softcap(GpuContext& ctx) {
    // output_multiplier then pre_softcap, then row_map id remap (kernel order).
    Rng rng(14);
    const int rows = 1, top_k = 4, num_chunks = 2;
    const std::size_t n = 8;
    std::vector<int32_t> row_map(64);
    for (std::size_t i = 0; i < row_map.size(); ++i) row_map[i] = static_cast<int32_t>(i) + 100;
    check_case(ctx, rows, num_chunks, top_k, 0.5f, 2.0f, row_map, rand_vals(rng, n, -4.0f, 4.0f),
               iota_ids(n));
}

void test_stress(GpuContext& ctx) {
    // k_max_top_k x k_topk_chunks: total 1024 > 512 exercises the multi-pass
    // warp fold and the full 16-warp shared-memory tree.
    Rng rng(15);
    const int rows = 1, top_k = 32, num_chunks = 32;
    const std::size_t n = 1024;
    check_case(ctx, rows, num_chunks, top_k, 1.0f, 0.0f, {}, rand_vals(rng, n, -1.0f, 1.0f),
               iota_ids(n));
}

}  // namespace

int main() {
    if (skip_without_gpu()) return 77;
    GpuContext ctx;
    return seppia::test::run("dflash2_topk", [&] {
        test_basic(ctx);
        test_multi_chunk(ctx);
        test_ties(ctx);
        test_sparse(ctx);
        test_rowmap_softcap(ctx);
        test_stress(ctx);
    });
}