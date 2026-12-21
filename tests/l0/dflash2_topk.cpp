// L0 for the HIP port of dflash2::kernels::topk_merge (plan-mtp-and-moe-wmma
// step 2): the kernel must equal the exact global top-k per row, tie-break by
// smaller id (topk_better semantics), with output_multiplier / pre_softcap /
// row_map applied in kernel order (multiply, then softcap, then id map).
//
// Empty output slots (fewer valid candidates than top_k) are the sentinel
// (id == 0x7FFFFFFF, val == -INF): the multiplier / pre_softcap transform must
// NOT touch them, so they stay -INF rather than becoming -pre_softcap.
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

// Exact per-row top-k. Ordering uses the pre-map id (topk_better); row_map is a
// post-order id remap. Sentinel slots keep id == k_empty and val == -INF and are
// deliberately excluded from the multiply/softcap transform.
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

struct CaseResult {
    std::vector<int32_t> got_ids;
    std::vector<float> got_vals;
    std::vector<int32_t> ref_ids;
    std::vector<float> ref_vals;
};

CaseResult check_case(GpuContext& ctx, int rows, int num_chunks, int top_k, float output_multiplier,
                      float pre_softcap, const std::vector<int32_t>& row_map,
                      const std::vector<float>& stage_vals, const std::vector<int32_t>& stage_ids) {
    DeviceArray<float> vals_in(stage_vals);
    DeviceArray<int32_t> ids_in(stage_ids);
    // row_map is host memory: the kernel dereferences it on the device, so it
    // needs its own device allocation (the empty-map arm still passes nullptr).
    DeviceArray<int32_t> row_map_dev(row_map);
    const std::size_t total_out = static_cast<std::size_t>(rows) * top_k;
    DeviceArray<int32_t> ids_out(total_out);
    DeviceArray<float> vals_out(total_out);

    dflash2::kernels::topk_merge(vals_in.get(), ids_in.get(), rows, num_chunks, top_k,
                                 output_multiplier, pre_softcap, ids_out.get(), vals_out.get(),
                                 ctx.stream.get(), row_map.empty() ? nullptr : row_map_dev.get());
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
    return {got_ids, got_vals, ref_ids, ref_vals};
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

void test_sentinel_rowmap(GpuContext& ctx) {
    // Sparse row + non-null row_map: empty slots must stay (id == k_empty,
    // val == -INF) -- never the softcap floor -pre_softcap -- and row_map must
    // be applied only to valid ids (never to the 0x7FFFFFFF sentinel id).
    const int rows = 1, top_k = 8, num_chunks = 2;
    const float mult = 1.0f, cap = 3.0f;
    const std::size_t n = static_cast<std::size_t>(rows) * num_chunks * top_k;
    std::vector<float> vals(n, 0.0f);
    std::vector<int32_t> ids(n, k_empty);
    // Three valid candidates only.
    vals[0] = 2.0f;
    ids[0] = 5;
    vals[7] = -1.0f;
    ids[7] = 2;
    vals[9] = 4.0f;
    ids[9] = 11;
    // Non-monotonic id remap over the id space used here.
    std::vector<int32_t> row_map(64);
    for (std::size_t i = 0; i < row_map.size(); ++i)
        row_map[i] = static_cast<int32_t>((i * 37 + 11) % 64);

    const CaseResult r = check_case(ctx, rows, num_chunks, top_k, mult, cap, row_map, vals, ids);

    // Sorted: id 11 (4.0), id 5 (2.0), id 2 (-1.0) -> mapped in that order.
    SEPPIA_TEST_EQ(r.got_ids[0], row_map[11]);
    SEPPIA_TEST_EQ(r.got_ids[1], row_map[5]);
    SEPPIA_TEST_EQ(r.got_ids[2], row_map[2]);
    const int valid = 3;
    for (int k = valid; k < top_k; ++k) {
        SEPPIA_TEST_EQ(r.got_ids[k], k_empty);  // row_map not applied to sentinel
        SEPPIA_TEST_CHECK(std::isinf(r.got_vals[k]) && r.got_vals[k] < 0.0f);
        SEPPIA_TEST_CHECK(r.got_vals[k] != -cap);  // not the pre_softcap floor
    }
}

void test_nonmonotonic_rowmap_ties(GpuContext& ctx) {
    // Non-monotonic row_map with tied values: ties resolve by the smaller mapped
    // id (the map is arranged so the tied ids' mapped values ascend, while the
    // map as a whole is not monotonic), and the winning order is exact.
    const int rows = 1, top_k = 4, num_chunks = 2;
    const std::size_t n = 8;
    std::vector<float> vals(n, 0.0f);
    std::vector<int32_t> ids(n, k_empty);
    // Candidates: 7.0@4, 5.0@6, 5.0@2, 5.0@8, 1.0@0 (top_k = 4 drops the 1.0).
    vals[0] = 5.0f;
    ids[0] = 6;
    vals[1] = 5.0f;
    ids[1] = 2;
    vals[2] = 7.0f;
    ids[2] = 4;
    vals[3] = 1.0f;
    ids[3] = 0;
    vals[4] = 5.0f;
    ids[4] = 8;
    // Non-monotonic overall (map[1] = 48 > map[2] = 21), but the tied ids map
    // ascending: map[2] = 21 < map[6] = 41 < map[8] = 51.
    std::vector<int32_t> row_map(64);
    for (std::size_t i = 0; i < row_map.size(); ++i)
        row_map[i] = static_cast<int32_t>((i * 37 + 11) % 64);

    const CaseResult r = check_case(ctx, rows, num_chunks, top_k, 1.0f, 0.0f, row_map, vals, ids);

    SEPPIA_TEST_EQ(r.got_ids[0], row_map[4]);
    SEPPIA_TEST_EQ(r.got_ids[1], row_map[2]);
    SEPPIA_TEST_EQ(r.got_ids[2], row_map[6]);
    SEPPIA_TEST_EQ(r.got_ids[3], row_map[8]);
    SEPPIA_TEST_NEAR(r.got_vals[0], 7.0f, 1e-6f);
    for (int k = 1; k < 4; ++k) SEPPIA_TEST_NEAR(r.got_vals[k], 5.0f, 1e-6f);
    // Tied slots come out ordered by the smaller mapped id.
    SEPPIA_TEST_CHECK(r.got_ids[1] < r.got_ids[2] && r.got_ids[2] < r.got_ids[3]);
}

void test_top_k1(GpuContext& ctx) {
    // top_k = 1: the single-candidate path (shfl broadcast of lane top_k-1 == 0),
    // including a two-way tie resolved by the smaller id.
    const int rows = 2, top_k = 1, num_chunks = 4;
    const std::vector<float> vals = {3.0f, 9.0f, 9.0f, 2.0f, 1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<int32_t> ids = {10, 4, 7, 1, 0, 1, 2, 3};
    const CaseResult r = check_case(ctx, rows, num_chunks, top_k, 1.0f, 0.0f, {}, vals, ids);
    SEPPIA_TEST_EQ(r.got_ids[0], 4);  // row 0: 9.0 tie between ids 4 and 7 -> 4 wins.
    SEPPIA_TEST_EQ(r.got_ids[1], 3);  // row 1: max 4.0 @ id 3.
    SEPPIA_TEST_NEAR(r.got_vals[0], 9.0f, 1e-6f);
    SEPPIA_TEST_NEAR(r.got_vals[1], 4.0f, 1e-6f);
}

void test_wide_chunks(GpuContext& ctx) {
    // num_chunks = 128 (> the previous num_chunks = 32 max) with top_k = 8 ->
    // 1024 candidates per row, so the fold runs two 512-wide warp passes.
    Rng rng(16);
    const int rows = 1, top_k = 8, num_chunks = 128;
    const std::size_t n = static_cast<std::size_t>(rows) * num_chunks * top_k;
    check_case(ctx, rows, num_chunks, top_k, 1.0f, 0.0f, {}, rand_vals(rng, n, -1.0f, 1.0f),
               iota_ids(n));
}

void test_sparse_softcap(GpuContext& ctx) {
    // Sparse row with pre_softcap > 0: empty slots must be exactly -INF (the
    // pre_softcap guard mirrors the row_map guard and skips them, else they
    // collapse to -pre_softcap), while valid slots take multiplier -> tanh
    // softcap -> row_map in that order.
    const int rows = 1, top_k = 8, num_chunks = 2;
    const float mult = 0.5f, cap = 2.0f;
    const std::size_t n = 16;
    std::vector<float> vals(n, 0.0f);
    std::vector<int32_t> ids(n, k_empty);
    vals[0] = 3.0f;
    ids[0] = 10;
    vals[5] = 9.0f;
    ids[5] = 2;
    std::vector<int32_t> row_map(64);
    for (std::size_t i = 0; i < row_map.size(); ++i) row_map[i] = static_cast<int32_t>(i) + 100;

    const CaseResult r = check_case(ctx, rows, num_chunks, top_k, mult, cap, row_map, vals, ids);

    // Sorted: id 2 (9.0) then id 10 (3.0); the six remaining slots are sentinels.
    const float e0 = cap * std::tanh((9.0f * mult) / cap);
    const float e1 = cap * std::tanh((3.0f * mult) / cap);
    SEPPIA_TEST_EQ(r.got_ids[0], 102);  // row_map[2]
    SEPPIA_TEST_EQ(r.got_ids[1], 110);  // row_map[10]
    SEPPIA_TEST_NEAR(r.got_vals[0], e0, 1e-5f);
    SEPPIA_TEST_NEAR(r.got_vals[1], e1, 1e-5f);
    for (int k = 2; k < top_k; ++k) {
        SEPPIA_TEST_EQ(r.got_ids[k], k_empty);
        SEPPIA_TEST_CHECK(std::isinf(r.got_vals[k]) && r.got_vals[k] < 0.0f);
        SEPPIA_TEST_CHECK(r.got_vals[k] != -cap);  // exactly -INF, not the softcap floor
    }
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
        test_sentinel_rowmap(ctx);
        test_nonmonotonic_rowmap_ties(ctx);
        test_top_k1(ctx);
        test_wide_chunks(ctx);
        test_sparse_softcap(ctx);
    });
}
