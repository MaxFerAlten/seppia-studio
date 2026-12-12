// HIP port of the dflash2 top-k merge kernel (plan-mtp-and-moe-wmma step 2).
//
// The CUDA original is src/models/common/dflash2_kernels.cu (topk_stage2_kernel +
// warp_bitonic_* helpers; dflash2 is CUDA-only, "P3.2d"). Only topk_merge is
// needed here: the MTP head (Q8_0 = int8) selects the gemv_topk path in
// MtpDrafter::emit_head, whose staging kernel (kernels::dense::gemv_topk) is
// already on HIP, and topk_merge folds the per-block partial top-k lists.
//
// The port is mechanical: every primitive used (__shfl_xor_sync, __shfl_sync,
// __ballot_sync, __ldg, __shared__, __syncthreads, tanhf, topk_better) is
// available under HIP, and gfx1100 is wave32, so the warp bitonic order matches
// CUDA exactly. topk_better comes from kernels/common_hip/topk.cuh (the HIP
// twin of kernels/common/topk.cuh). Numerical validation (L0 vs oracle) is a
// hardware-test item, deferred.
#include "models/common/dflash2.h"  // seppia::dflash2::kernels::topk_merge decl + k_max_top_k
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
        float v = sm_vals[0][tid] * output_multiplier;
        if (pre_softcap > 0.0f) v = pre_softcap * tanhf(v / pre_softcap);
        int32_t tok_id = sm_ids[0][tid];
        if (row_map != nullptr && tok_id != 0x7FFFFFFF) tok_id = __ldg(row_map + tok_id);
        const std::size_t out_idx =
            static_cast<std::size_t>(row) * static_cast<std::size_t>(top_k) +
            static_cast<std::size_t>(tid);
        cand_ids_out[out_idx] = tok_id;
        unary_logits_out[out_idx] = v;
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

}  // namespace seppia::dflash2::kernels