// HIP port of the dflash2 top-k kernels (plan-mtp-and-moe-wmma step 2 / task B1).
//
// The CUDA original is src/models/common/dflash2_kernels.cu (topk_stage1_kernel,
// topk_stage2_kernel, warp_topk_insert_ballot; dflash2 is CUDA-only, "P3.2d").
// Two entry points are ported here:
//   - topk_merge (topk_stage2_kernel): folds per-block partial top-k lists;
//   - topk_candidates (topk_stage1_kernel + topk_merge): the generic non-TC
//     top-k over a dense logits row, used by MtpDrafter::emit_head when the lm
//     head is Q8_0 (not int8, so gemv_topk / the CUDA-only q6k path do not apply).
//
// The port is mechanical: every primitive used (__shfl_xor_sync, __shfl_sync,
// __ballot_sync, __syncwarp, __ldg, __shared__, __syncthreads, tanhf,
// topk_better, insert_topk_smem) is available under HIP, and gfx1100 is wave32,
// so the warp orders match CUDA exactly. ROCm requires 64-bit warp masks
// (0xFFFFFFFFull) for the sync/shuffle/ballot primitives. topk_better /
// insert_topk_smem come from kernels/common_hip/topk.cuh (the HIP twin of
// kernels/common/topk.cuh). Numerical validation (L0 vs oracle) is a
// hardware-test item, deferred.
#include "models/common/dflash2.h"  // topk_merge/topk_candidates decls + k_max_top_k/k_topk_chunks
#include "kernels/common_hip/topk.cuh"
#include "core/hip/check.h"   // HIP_CHECK
#include "core/host/check.h"  // SEPPIA_CHECK

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstddef>

namespace seppia::dflash2::kernels {
namespace {

__device__ __forceinline__ void warp_bitonic_merge32_desc(float& v, int32_t& id, int lane) {
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFull, v, j);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFull, id, j);
        const bool swap = ((lane & j) == 0)
                              ? seppia::kernels::common::topk_better(ov, oi, v, id)
                              : seppia::kernels::common::topk_better(v, id, ov, oi);
        if (swap) {
            v = ov;
            id = oi;
        }
    }
}

__device__ __forceinline__ void warp_bitonic_sort32_asc(float& v, int32_t& id, int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFull, v, j);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFull, id, j);
            const bool want_better = ((lane & k) == 0) != ((lane & j) == 0);
            const bool swap = want_better
                                  ? seppia::kernels::common::topk_better(ov, oi, v, id)
                                  : seppia::kernels::common::topk_better(v, id, ov, oi);
            if (swap) {
                v = ov;
                id = oi;
            }
        }
    }
}

__global__ void __launch_bounds__(512)
topk_stage2_kernel(const float* __restrict__ stage_vals, const int32_t* __restrict__ stage_ids,
                   const int32_t* __restrict__ row_map, int num_chunks, int top_k,
                   float output_multiplier, float pre_softcap,
                   int32_t* __restrict__ cand_ids_out, float* __restrict__ unary_logits_out) {
    static_assert(k_max_top_k == 32);
    constexpr int k_warps = 16;
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = num_chunks * top_k;
    const std::size_t row_off = static_cast<std::size_t>(row) * static_cast<std::size_t>(total);

    __shared__ float sm_vals[k_warps][k_max_top_k];
    __shared__ int32_t sm_ids[k_warps][k_max_top_k];

    float cur_v = -INFINITY;
    int32_t cur_id = 0x7FFFFFFF;
    for (int base = warp * 32; base < total; base += k_warps * 32) {
        const int i = base + lane;
        const bool in_bounds = i < total;
        const float in_v =
            in_bounds ? __ldg(stage_vals + row_off + static_cast<std::size_t>(i)) : -INFINITY;
        const int32_t in_id =
            in_bounds ? __ldg(stage_ids + row_off + static_cast<std::size_t>(i)) : 0x7FFFFFFF;
        const float kth_v = __shfl_sync(0xFFFFFFFFull, cur_v, top_k - 1);
        const int32_t kth_id = __shfl_sync(0xFFFFFFFFull, cur_id, top_k - 1);
        const bool pass = in_bounds && (in_id != 0x7FFFFFFF) &&
                          seppia::kernels::common::topk_better(in_v, in_id, kth_v, kth_id);
        if (__ballot_sync(0xFFFFFFFFull, pass) == 0u) continue;
        float cand_v = pass ? in_v : -INFINITY;
        int32_t cand_id = pass ? in_id : 0x7FFFFFFF;
        warp_bitonic_sort32_asc(cand_v, cand_id, lane);
        if (seppia::kernels::common::topk_better(cand_v, cand_id, cur_v, cur_id)) {
            cur_v = cand_v;
            cur_id = cand_id;
        }
        warp_bitonic_merge32_desc(cur_v, cur_id, lane);
        if (lane >= top_k) {
            cur_v = -INFINITY;
            cur_id = 0x7FFFFFFF;
        }
    }
    sm_vals[warp][lane] = cur_v;
    sm_ids[warp][lane] = cur_id;
    __syncthreads();

#pragma unroll
    for (int step = 8; step >= 1; step >>= 1) {
        if (warp < step) {
            const int partner = warp + step;
            float v = sm_vals[warp][lane];
            int32_t id = sm_ids[warp][lane];
            const float pv = sm_vals[partner][31 - lane];
            const int32_t pi = sm_ids[partner][31 - lane];
            if (seppia::kernels::common::topk_better(pv, pi, v, id)) {
                v = pv;
                id = pi;
            }
            warp_bitonic_merge32_desc(v, id, lane);
            sm_vals[warp][lane] = (lane < top_k) ? v : -INFINITY;
            sm_ids[warp][lane] = (lane < top_k) ? id : 0x7FFFFFFF;
        }
        __syncthreads();
    }

    if (tid < top_k) {
        int32_t tok_id = sm_ids[0][tid];
        float v;
        if (tok_id == 0x7FFFFFFF) {
            // Empty slot: topk_merge_ref leaves it at id=0x7FFFFFFF / value=-INF.
            // Applying output_multiplier / pre_softcap here would turn -INF into
            // -pre_softcap (or NaN), diverging from the reference; keep -INF and
            // skip the row_map remap.
            v = -INFINITY;
        } else {
            v = sm_vals[0][tid] * output_multiplier;
            if (pre_softcap > 0.0f) v = pre_softcap * tanhf(v / pre_softcap);
            if (row_map != nullptr) tok_id = __ldg(row_map + tok_id);
        }
        const std::size_t out_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(tid);
        cand_ids_out[out_idx] = tok_id;
        unary_logits_out[out_idx] = v;
    }
}

__device__ __forceinline__ void warp_topk_insert_ballot(bool pass, float v, int32_t id, int lane,
                                                        int top_k, float* warp_vals,
                                                        int32_t* warp_ids, float* cand_vals,
                                                        int32_t* cand_ids, float& kth_val,
                                                        int32_t& kth_id) {
    // HIP: __ballot_sync returns unsigned long long; narrowing is safe (wave32).
    const uint32_t mask = static_cast<uint32_t>(__ballot_sync(0xFFFFFFFFull, pass));
    if (mask == 0u) return;
    if (pass) {
        cand_vals[lane] = v;
        cand_ids[lane] = id;
    }
    __syncwarp(0xFFFFFFFFull);
    if (lane == 0) {
        uint32_t pending = mask;
        while (pending != 0u) {
            const int b = __ffs(static_cast<int>(pending)) - 1;
            pending &= (pending - 1u);
            const float cv = cand_vals[b];
            const int32_t cid = cand_ids[b];
            if (seppia::kernels::common::topk_better(cv, cid, warp_vals[top_k - 1],
                                                     warp_ids[top_k - 1])) {
                seppia::kernels::common::insert_topk_smem(warp_vals, warp_ids, top_k, cv, cid);
            }
        }
    }
    __syncwarp(0xFFFFFFFFull);
    kth_val = warp_vals[top_k - 1];
    kth_id = warp_ids[top_k - 1];
}

__global__ void __launch_bounds__(256)
topk_stage1_kernel(const float* __restrict__ logits, int valid_vocab, int row_stride, int top_k,
                   float* __restrict__ stage_vals, int32_t* __restrict__ stage_ids) {
    constexpr int k_warps = 8;
    const int chunk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk_len = (valid_vocab + k_topk_chunks - 1) / k_topk_chunks;
    const int begin = chunk * chunk_len;
    const int end = (begin + chunk_len < valid_vocab) ? (begin + chunk_len) : valid_vocab;

    __shared__ float sm_vals[k_warps][k_max_top_k];
    __shared__ int32_t sm_ids[k_warps][k_max_top_k];
    __shared__ float sm_cvals[k_warps][32];
    __shared__ int32_t sm_cids[k_warps][32];

    if (lane < top_k) {
        sm_vals[warp][lane] = -INFINITY;
        sm_ids[warp][lane] = 0x7FFFFFFF;
    }
    __syncwarp(0xFFFFFFFFull);

    float kth_val = -INFINITY;
    int32_t kth_id = 0x7FFFFFFF;
    const float* row_ptr =
        logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(row_stride);
    for (int base = begin + warp * 32; base < end; base += k_warps * 32) {
        const int idx = base + lane;
        const bool in_bounds = idx < end;
        const float v = in_bounds ? __ldg(row_ptr + idx) : -INFINITY;
        const bool pass =
            in_bounds && seppia::kernels::common::topk_better(v, idx, kth_val, kth_id);
        warp_topk_insert_ballot(pass, v, idx, lane, top_k, sm_vals[warp], sm_ids[warp],
                                sm_cvals[warp], sm_cids[warp], kth_val, kth_id);
    }
    __syncthreads();

    if (warp == 0 && lane == 0) {
        float kv = sm_vals[0][top_k - 1];
        int32_t ki = sm_ids[0][top_k - 1];
        for (int w = 1; w < k_warps; ++w) {
            for (int pk = 0; pk < top_k; ++pk) {
                const float v = sm_vals[w][pk];
                const int32_t id = sm_ids[w][pk];
                if (!seppia::kernels::common::topk_better(v, id, kv, ki)) break;
                seppia::kernels::common::insert_topk_smem(sm_vals[0], sm_ids[0], top_k, v, id);
                kv = sm_vals[0][top_k - 1];
                ki = sm_ids[0][top_k - 1];
            }
        }
    }
    __syncthreads();

    if (tid < top_k) {
        const std::size_t out_idx =
            (static_cast<std::size_t>(row) * k_topk_chunks + static_cast<std::size_t>(chunk)) *
                static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(tid);
        stage_vals[out_idx] = sm_vals[0][tid];
        stage_ids[out_idx] = sm_ids[0][tid];
    }
}

}  // namespace

void topk_merge(const float* stage_vals, const int32_t* stage_ids, int rows, int num_chunks,
                int top_k, float output_multiplier, float pre_softcap, int32_t* cand_ids_out,
                float* unary_logits_out, Stream stream, const int32_t* row_map) {
    if (rows <= 0) return;
    SEPPIA_CHECK(stage_vals != nullptr && stage_ids != nullptr && cand_ids_out != nullptr &&
                     unary_logits_out != nullptr,
                 "dflash2::topk_merge: null pointer");
    SEPPIA_CHECK(num_chunks >= 1 && top_k >= 1 && top_k <= k_max_top_k,
                 "dflash2::topk_merge: invalid shape");
    topk_stage2_kernel<<<static_cast<unsigned>(rows), 512, 0, stream>>>(
        stage_vals, stage_ids, row_map, num_chunks, top_k, output_multiplier, pre_softcap,
        cand_ids_out, unary_logits_out);
    HIP_CHECK(hipGetLastError());
}

void topk_candidates(const float* logits, int rows, int valid_vocab, int row_stride, int top_k,
                     float output_multiplier, float pre_softcap, float* stage_vals,
                     int32_t* stage_ids, int32_t* cand_ids_out, float* unary_logits_out,
                     Stream stream, const int32_t* row_map) {
    if (rows <= 0) return;
    SEPPIA_CHECK(logits != nullptr && stage_vals != nullptr && stage_ids != nullptr &&
                     cand_ids_out != nullptr && unary_logits_out != nullptr,
                 "dflash2::topk_candidates: null pointer");
    SEPPIA_CHECK(valid_vocab >= top_k && row_stride >= valid_vocab && top_k >= 1 &&
                     top_k <= k_max_top_k,
                 "dflash2::topk_candidates: invalid shape");
    const dim3 grid1(static_cast<unsigned>(k_topk_chunks), static_cast<unsigned>(rows));
    topk_stage1_kernel<<<grid1, 256, 0, stream>>>(logits, valid_vocab, row_stride, top_k,
                                                  stage_vals, stage_ids);
    HIP_CHECK(hipGetLastError());
    topk_merge(stage_vals, stage_ids, rows, k_topk_chunks, top_k, output_multiplier, pre_softcap,
               cand_ids_out, unary_logits_out, stream, row_map);
}

}  // namespace seppia::dflash2::kernels