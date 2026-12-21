#include "hip/hip_runtime.h"
#include "kernels/attn_hip/gqa_common.cuh"

#include "core/hip/memory.h"

// HIP phase 3 (WMMA port): GQA prefill TC kernels on AMD wave32 WMMA
// (common_hip/mma.cuh). Pattern proven by dflash2 hy4flash k_attend_wmma
// (gfx11 branch): Q@K^T with both fragments as row-chunk loads (Bt = K rows),
// online softmax on fv8 accumulators with width-16 shfl reductions, P through
// a per-warp LDS round-trip, and P@V with V transposed 16x16 into wave-private
// LDS (the RDNA3 answer to ldmatrix.trans / movmatrix, which have no AMD
// analog). Gate is per-family (like SEPPIA_HIP_QSA_WMMA / SEPPIA_WGMM_WMMA):
// defined here => the AMD dense kernel + launcher below are live; the CUDA/PTX
// bodies under SEPPIA_HIP_ENABLE_TC stay as non-compiled reference. SealKV
// (Tag::k_is_seal) and the sparse (QSA selected-blocks) path are NOT ported
// yet and fail loud at the launcher (phase 4).
#define SEPPIA_HIP_GQA_PF_WMMA 1

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace seppia::kernels::attn {
namespace {

using namespace detail;

constexpr int k_pf_nw = 4;
constexpr int k_pf_nt = k_pf_nw * 32;
constexpr int k_pf_br = k_pf_nw * 16;
constexpr int k_pf_bc = 32;
constexpr int k_pf_dch = k_gqa_d / 8;

template <bool IsSeal>
struct GqaDenseSmem {
    static constexpr int k_q_off = 0;
    static constexpr int k_q_bytes = k_pf_br * k_gqa_d * 2;
    static constexpr int k_kv_off = k_q_off + k_q_bytes;
    static constexpr int k_kv_bytes = k_pf_bc * k_gqa_d * 2;
    static constexpr int k_lut_off = k_kv_off + k_kv_bytes;
    static constexpr int k_lut_bytes = IsSeal ? seal_lut_bytes<0>() : 0;
    static constexpr int k_bytes = k_lut_off + k_lut_bytes;
};

static_assert(GqaDenseSmem<false>::k_bytes == 49152);
static_assert(GqaDenseSmem<false>::k_q_bytes == k_pf_nw * 8 * k_gqa_d * 4);

template <bool IsSeal>
struct GqaSparseSmem {
    static constexpr int k_q_off = 0;
    static constexpr int k_q_bytes = 8 * k_gqa_d * 2;
    static constexpr int k_kv_off = k_q_off + k_q_bytes;
    static constexpr int k_kv_bytes = k_pf_nw * 16 * k_gqa_d * 2;
    static constexpr int k_tok_off = k_kv_off + k_kv_bytes;
    static constexpr int k_tok_bytes = k_pf_nw * 16 * 4;
    static constexpr int k_lut_off = k_tok_off + k_tok_bytes;
    static constexpr int k_lut_bytes = IsSeal ? seal_lut_bytes<0>() : 0;
    static constexpr int k_bytes = k_lut_off + k_lut_bytes;
};

static_assert(GqaSparseSmem<true>::k_bytes <= 49152);
static_assert(GqaSparseSmem<false>::k_kv_bytes == k_pf_nw * 8 * k_gqa_d * 4);

__device__ __forceinline__ void store_swizzled_f32x8_as_bf16(uint16_t* dst, int row,
                                                             const float (&v0)[4],
                                                             const float (&v1)[4], int lane) {
    const int c0 = lane >> 1;
    const int h0 = (lane & 1) << 2;
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, c0) + h0) =
        make_uint2(pack_bf16x2(v0[0], v0[1]), pack_bf16x2(v0[2], v0[3]));
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, 16 + c0) + h0) =
        make_uint2(pack_bf16x2(v1[0], v1[1]), pack_bf16x2(v1[2], v1[3]));
}

__device__ __forceinline__ void store_swizzled_zero_row(uint16_t* dst, int row, int lane) {
    const int c0 = lane >> 1;
    const int h0 = (lane & 1) << 2;
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, c0) + h0) = make_uint2(0u, 0u);
    *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, 16 + c0) + h0) =
        make_uint2(0u, 0u);
}

__device__ __forceinline__ void stage_seal_q_row(uint16_t* dst, int row,
                                                 const uint16_t* __restrict__ src, int lane) {
    float q0[4];
    float q1[4];
    load_bf16x4(src + 4 * lane, q0);
    load_bf16x4(src + 128 + 4 * lane, q1);
    rotate_seal(q0, lane);
    rotate_seal(q1, lane);
    store_swizzled_f32x8_as_bf16(dst, row, q0, q1, lane);
}

__device__ __forceinline__ void store_swizzled_fp8x16_as_bf16(uint16_t* dst, int row, int c,
                                                              const uint4& raw) {
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_pf_dch>(row, 2 * c)) =
        make_uint4(fp8x::e4m3x2_to_bf16x2(raw.x & 0xFFFFu),
                   fp8x::e4m3x2_to_bf16x2(raw.x >> 16),
                   fp8x::e4m3x2_to_bf16x2(raw.y & 0xFFFFu),
                   fp8x::e4m3x2_to_bf16x2(raw.y >> 16));
    *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_pf_dch>(row, 2 * c + 1)) =
        make_uint4(fp8x::e4m3x2_to_bf16x2(raw.z & 0xFFFFu),
                   fp8x::e4m3x2_to_bf16x2(raw.z >> 16),
                   fp8x::e4m3x2_to_bf16x2(raw.w & 0xFFFFu),
                   fp8x::e4m3x2_to_bf16x2(raw.w >> 16));
}

template <class Tag, bool IsV>
__device__ __forceinline__ void load_seal_single_to_smem(
    uint16_t* dst, int row, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int tok,
    int boundary, const uint16_t* __restrict__ lut, int lane) {
    if (tok < k_seal_sink || tok >= boundary) {
        const int c0 = lane >> 1;
        const int h0 = (lane & 1) << 2;
        const bool is_sink = tok < k_seal_sink;
        const std::size_t base =
            is_sink ? (static_cast<std::size_t>(g) * k_seal_sink + tok) * k_gqa_d
                    : (static_cast<std::size_t>(g) * k_seal_ring +
                       ((tok - k_seal_sink) & (k_seal_ring - 1))) *
                          k_gqa_d;
        const auto* const src = static_cast<const uint16_t*>(is_sink ? sink : win) + base;
        *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, c0) + h0) =
            __ldg(reinterpret_cast<const uint2*>(src + 4 * lane));
        *reinterpret_cast<uint2*>(dst + swizzle_chunk<k_pf_dch>(row, 16 + c0) + h0) =
            __ldg(reinterpret_cast<const uint2*>(src + 128 + 4 * lane));
        return;
    }
    constexpr int k_bits = IsV ? Tag::k_bv : Tag::k_bk;
    constexpr int k_kv_slot = IsV ? 1 : 0;
    constexpr std::size_t k_blk_bytes = static_cast<std::size_t>(k_bits * 256 + 32);
    const int bi = tok >> 4;
    const int slot = tok & 15;
    const std::size_t hb0 = (static_cast<std::size_t>(bi) * kv_heads + g) * k_gqa_halves;
    const std::size_t hb1 = hb0 + 1;
    const auto* const cptr = static_cast<const char*>(cache);
    const auto* const aptr = static_cast<const char*>(aux_cache);
    float x0[4];
    float x1[4];
    decode_seal_half_token<k_bits, 0>(cptr + hb0 * k_blk_bytes, aptr + hb0 * k_seal_aux_bytes,
                                      k_kv_slot, slot, lut, lane, x0);
    decode_seal_half_token<k_bits, 0>(cptr + hb1 * k_blk_bytes, aptr + hb1 * k_seal_aux_bytes,
                                      k_kv_slot, slot, lut, lane, x1);
    store_swizzled_f32x8_as_bf16(dst, row, x0, x1, lane);
}

template <class Tag, bool IsV>
__device__ __forceinline__ void stage_dense_kv_tile(
    uint16_t* dst, const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int j0,
    int kv_end, int boundary, const uint16_t* __restrict__ lut, int tid, int warp, int lane) {
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)lut;
        (void)warp;
        (void)lane;
        const auto* const ptr = static_cast<const uint16_t*>(cache);
#pragma unroll
        for (int u = 0; u < (k_pf_bc * k_pf_dch) / k_pf_nt; ++u) {
            const int id = tid + u * k_pf_nt;
            const int row = id >> 5;
            const int c = id & 31;
            const int j = j0 + row;
            const int bytes = (j < kv_end) ? 16 : 0;
            const int j_clamped = j < kv_end ? j : (kv_end - 1);
            const uint16_t* const src =
                ptr + (static_cast<std::size_t>(j_clamped) * kv_heads + g) * k_gqa_d + c * 8;
            cp_async16(dst + swizzle_chunk<k_pf_dch>(row, c), src, bytes);
        }
        cp_async_commit();
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)lut;
        (void)warp;
        (void)lane;
        const auto* const ptr = static_cast<const uint8_t*>(cache);
#pragma unroll
        for (int u = 0; u < (k_pf_bc * (k_gqa_d / 16)) / k_pf_nt; ++u) {
            const int id = tid + u * k_pf_nt;
            const int row = id >> 4;
            const int c = id & 15;
            const int j = j0 + row;
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (j < kv_end) {
                raw = __ldg(reinterpret_cast<const uint4*>(
                    ptr + (static_cast<std::size_t>(j) * kv_heads + g) * k_gqa_d + c * 16));
            }
            store_swizzled_fp8x16_as_bf16(dst, row, c, raw);
        }
    } else {
        (void)tid;
        for (int step = 0; step < k_pf_bc / k_pf_nw; ++step) {
            const int row = step * k_pf_nw + warp;
            const int tok = j0 + row;
            if (tok < kv_end) {
                load_seal_single_to_smem<Tag, IsV>(dst, row, cache, aux_cache, sink, win, kv_heads,
                                                   g, tok, boundary, lut, lane);
            } else {
                store_swizzled_zero_row(dst, row, lane);
            }
        }
    }
}

template <class Tag, bool IsV>
__device__ __forceinline__ void stage_sparse_kv_warp(
    uint16_t* dst, const int* __restrict__ s_tok_w, const void* __restrict__ cache,
    const void* __restrict__ aux_cache, const void* __restrict__ sink,
    const void* __restrict__ win, int kv_heads, int g, int boundary,
    const uint16_t* __restrict__ lut, int lane) {
    if constexpr (Tag::k_kind == GqaKvKind::bf16) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)lut;
        const auto* const ptr = static_cast<const uint16_t*>(cache);
#pragma unroll
        for (int row = 0; row < 16; ++row) {
            const int tok = s_tok_w[row];
            const int bytes = tok >= 0 ? 16 : 0;
            const int t_safe = tok >= 0 ? tok : 0;
            const uint16_t* const src =
                ptr + (static_cast<std::size_t>(t_safe) * kv_heads + g) * k_gqa_d + lane * 8;
            cp_async16(dst + swizzle_chunk<k_pf_dch>(row, lane), src, bytes);
        }
        cp_async_commit();
    } else if constexpr (Tag::k_kind == GqaKvKind::fp8) {
        (void)aux_cache;
        (void)sink;
        (void)win;
        (void)boundary;
        (void)lut;
        const auto* const ptr = static_cast<const uint8_t*>(cache);
        const int c = lane & 15;
        const int r_half = lane >> 4;
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int row = step * 2 + r_half;
            const int tok = s_tok_w[row];
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (tok >= 0) {
                raw = __ldg(reinterpret_cast<const uint4*>(
                    ptr + (static_cast<std::size_t>(tok) * kv_heads + g) * k_gqa_d + c * 16));
            }
            store_swizzled_fp8x16_as_bf16(dst, row, c, raw);
        }
    } else {
        for (int row = 0; row < 16; ++row) {
            const int tok = s_tok_w[row];
            if (tok >= 0) {
                load_seal_single_to_smem<Tag, IsV>(dst, row, cache, aux_cache, sink, win, kv_heads,
                                                   g, tok, boundary, lut, lane);
            } else {
                store_swizzled_zero_row(dst, row, lane);
            }
        }
    }
}

template <class Tag, bool IsV, bool Wait>
__device__ __forceinline__ bool stage_sparse_kv_warp_cached(
    uint16_t* dst, const int* __restrict__ s_tok_w, const uint16_t* __restrict__ unpacked,
    const void* __restrict__ cache, const void* __restrict__ aux_cache,
    const void* __restrict__ sink, const void* __restrict__ win, int kv_heads, int g, int boundary,
    const uint16_t* __restrict__ lut, int lane) {
    const int tok_lane = lane < 16 ? s_tok_w[lane] : -1;
    if (__all_sync(0xFFFFFFFFull, tok_lane >= -1)) {
#pragma unroll
        for (int row = 0; row < 16; ++row) {
            const int tok = s_tok_w[row];
            const int bytes = tok >= 0 ? 16 : 0;
            const int t_safe = tok >= 0 ? tok : 0;
            const uint16_t* const src = unpacked + static_cast<std::size_t>(t_safe) * k_gqa_d + lane * 8;
            cp_async16(dst + swizzle_chunk<k_pf_dch>(row, lane), src, bytes);
        }
        cp_async_commit();
        if constexpr (Wait) cp_async_wait<0>();
        return true;
    }
    for (int row = 0; row < 16; ++row) {
        const int tok = s_tok_w[row];
        if (tok >= 0) {
            const uint16_t* const src = unpacked + static_cast<std::size_t>(tok) * k_gqa_d + lane * 8;
            *reinterpret_cast<uint4*>(dst + swizzle_chunk<k_pf_dch>(row, lane)) =
                __ldg(reinterpret_cast<const uint4*>(src));
        } else if (tok <= -2) {
            load_seal_single_to_smem<Tag, IsV>(dst, row, cache, aux_cache, sink, win, kv_heads, g,
                                               -(tok + 2), boundary, lut, lane);
        } else {
            store_swizzled_zero_row(dst, row, lane);
        }
    }
    return false;
}

// HIP phase 2 note (superseded by SEPPIA_HIP_GQA_PF_WMMA below): the CUDA/PTX
// gqa_prefill_dense_tc_kernel / gqa_prefill_sparse_tc_kernel bodies (ldmatrix,
// movmatrix, mma.sync) compile only under SEPPIA_HIP_ENABLE_TC and are kept as
// a non-compiled reference. The AMD WMMA port of the DENSE kernel lives in the
// SEPPIA_HIP_GQA_PF_WMMA section below; the sparse kernel is still pending
// (phase 4) and run_gqa_prefill fails loud for it. The seal-unpack path
// (run_seal_unpack_prefill, non-TC) is unaffected.

#if defined(SEPPIA_HIP_GQA_PF_WMMA)
// ---- AMD wave32 WMMA port of gqa_prefill_dense_tc_kernel ----------------
// Non-seal formats only (bf16 / fp8); the launcher fails loud for seal.
//
// LDS layout (bytes; GqaDenseSmem<false> keeps s_q/s_kv at the reference
// offsets, the WMMA path appends its own regions):
//   s_q    [0,      32768)  64 rows x 256 halves, swizzle_chunk<k_pf_dch>
//   s_kv   [32768,  49152)  32 rows x 256 halves, swizzle_chunk<k_pf_dch>
//   s_p    [49152,  54272)  per-warp P round-trip: 16 rows x 40 halves
//   s_vt   [54272,  57344)  per-warp V^T scratch: 16 rows x 24 halves (dflash2)
//   s_invl [57344,  57600)  per-warp 16 floats (epilogue readback)
//   total 57600 <= 65536 (gfx1100 workgroup LDS limit)
namespace {
constexpr int k_pf_p_pitch = 40;  // s_p row pitch (halves): 32 kv + 8 pad
constexpr int k_pf_vt_pitch = 24;  // s_vt row pitch (halves): 16 kv + 8 pad
constexpr std::size_t k_pf_smem_amd = 57600;
// Sparse path (non-seal): per-warp P tile 8 q x 24 halves and V^T scratch
// 16 x 24 appended past GqaSparseSmem<false>; the epilogue reuses s_kv as the
// per-warp partial-O scratch ([d][q] pitch 8) and s_q for the merge weights.
constexpr int k_pf_sp_pitch = 24;  // s_p row pitch (halves): 16 slots + 8 pad
constexpr std::size_t k_pf_smem_amd_sparse =
    static_cast<std::size_t>(GqaSparseSmem<false>::k_bytes) + 4 * (8 * k_pf_sp_pitch) * 2 +
    4 * (16 * k_pf_vt_pitch) * 2;
}  // namespace

template <class Tag, bool RotateQOut = Tag::k_is_seal>
__global__ void __launch_bounds__(k_pf_nt, 2)
    gqa_prefill_dense_tc_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                                int gate_head_stride, int gate_row_stride,
                                const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                                const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                                const void* __restrict__ v_sink, const void* __restrict__ k_win,
                                const void* __restrict__ v_win, int q_heads, int kv_heads,
                                int dense_tokens, int pos0, int kv_len, float scale_log2e,
                                uint16_t* __restrict__ out) {
    using S = GqaDenseSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int g = static_cast<int>(blockIdx.y);
    const int gqa = q_heads / kv_heads;
    const int rows = dense_tokens * gqa;
    const int r0 = (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * k_pf_br;

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_kv = reinterpret_cast<uint16_t*>(smc + S::k_kv_off);
    auto* const s_p = reinterpret_cast<uint16_t*>(smc + 49152) + warp * (16 * k_pf_p_pitch);
    auto* const s_vt = reinterpret_cast<uint16_t*>(smc + 54272) + warp * (16 * k_pf_vt_pitch);
    auto* const s_invl = reinterpret_cast<float*>(smc + 57344) + warp * 16;

    // Q staging: identical cp_async path to the reference body (non-seal).
#pragma unroll
    for (int u = 0; u < (k_pf_br * k_pf_dch) / k_pf_nt; ++u) {
        const int id = tid + u * k_pf_nt;
        const int r = id >> 5;
        const int c = id & 31;
        const int row_idx = r0 + r < rows ? (r0 + r) : (rows - 1);
        const int t = row_idx / gqa;
        const int h = g * gqa + (row_idx - t * gqa);
        cp_async16(s_q + swizzle_chunk<k_pf_dch>(r, c),
                   q + (static_cast<std::size_t>(t) * q_heads + h) * k_gqa_d + c * 8);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int row_hi = r0 + k_pf_br - 1 < rows ? (r0 + k_pf_br - 1) : (rows - 1);
    const int kv_cta_end = min(pos0 + row_hi / gqa + 1, kv_len);
    const int qpos_cta_min = pos0 + r0 / gqa;
    const int boundary = 0;  // non-seal

    // Absolute query position of each of this lane's 8 accumulator rows
    // (row = 2r + hi; hi is fixed per lane).
    int qpos[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int row_idx = min(r0 + warp * 16 + 2 * r + hi, rows - 1);
        qpos[r] = pos0 + row_idx / gqa;
    }

    fv8 o[16];  // 256 d = 16 n-tiles of 16
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt] = wmma_fv8_zero();
    float m[8], l[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        m[r] = -INFINITY;
        l[r] = 0.0f;
    }

#pragma unroll 1
    for (int j0 = 0; j0 < kv_cta_end; j0 += k_pf_bc) {
        stage_dense_kv_tile<Tag, false>(s_kv, k_cache, aux_cache, k_sink, k_win, kv_heads, g, j0,
                                        kv_cta_end, boundary, nullptr, tid, warp, lane);
        if constexpr (Tag::k_kind == GqaKvKind::bf16) cp_async_wait<0>();
        __syncthreads();

        // S = Q @ K^T over this tile: sc[nt][r] = C[row=2r+hi, col=nt*16+l16],
        // kv index j0 + nt*16 + l16. Both fragments are row-chunk loads from
        // the swizzled LDS tiles (Bt = K rows — the verified wmma layout).
        fv8 sc[2] = {wmma_fv8_zero(), wmma_fv8_zero()};
#pragma unroll 2
        for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
            const uint32_t qa0 =
                static_cast<uint32_t>(swizzle_chunk<k_pf_dch>(warp * 16 + l16, kk * 2));
            const uint32_t qa1 =
                static_cast<uint32_t>(swizzle_chunk<k_pf_dch>(warp * 16 + l16, kk * 2 + 1));
            const bv16 af = wmma_ld_bv16_chunks(s_q + qa0, s_q + qa1);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t kb0 =
                    static_cast<uint32_t>(swizzle_chunk<k_pf_dch>(nt * 16 + l16, kk * 2));
                const uint32_t kb1 =
                    static_cast<uint32_t>(swizzle_chunk<k_pf_dch>(nt * 16 + l16, kk * 2 + 1));
                const bv16 bf = wmma_ld_bv16_chunks(s_kv + kb0, s_kv + kb1);
                sc[nt] = wmma_bf16_16x16x16(af, bf, sc[nt]);
            }
        }
        __syncthreads();

        // bf16: stage V now (a synchronous copy on HIP; the placement mirrors
        // the CUDA async pipeline) — s_kv is overwritten only after every warp
        // finished reading the K tile (the sync above).
        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            stage_dense_kv_tile<Tag, true>(s_kv, v_cache, aux_cache, v_sink, v_win, kv_heads, g,
                                           j0, kv_cta_end, boundary, nullptr, tid, warp, lane);
        }

        // Causal + bounds mask, row max over the tile, online-softmax rescale.
        const bool need_mask = (j0 + k_pf_bc - 1 > qpos_cta_min) || (j0 + k_pf_bc > kv_len);
        float mref[8], alpha[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float rm = m[r];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int k_tok = j0 + nt * 16 + l16;
                const bool ok = !need_mask || ((k_tok <= qpos[r]) && (k_tok < kv_len));
                float x = sc[nt][r] * scale_log2e;
                if (!ok) x = -INFINITY;
                sc[nt][r] = x;
                rm = fmaxf(rm, x);
            }
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFull, rm, off, 16));
            }
            mref[r] = (rm == -INFINITY) ? 0.0f : rm;
            alpha[r] = (m[r] == -INFINITY) ? 0.0f : ex2_approx_ftz(m[r] - mref[r]);
            m[r] = rm;
            l[r] *= alpha[r];
        }
        {
            bool any_alpha = false;
#pragma unroll
            for (int r = 0; r < 8; ++r) any_alpha = any_alpha || (alpha[r] != 1.0f);
            if (__any_sync(0xFFFFFFFFull, any_alpha)) {
#pragma unroll
                for (int nt = 0; nt < 16; ++nt)
#pragma unroll
                    for (int r = 0; r < 8; ++r) o[nt][r] *= alpha[r];
            }
        }

        // P = exp2(S - mref); accumulate row sums; round-trip P through the
        // per-warp LDS tile (bf16) so the P@V A-fragments can load rows.
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float p0 = ex2_approx_ftz(sc[0][r] - mref[r]);
            const float p1 = ex2_approx_ftz(sc[1][r] - mref[r]);
            l[r] += p0 + p1;
            *reinterpret_cast<__hip_bfloat16*>(s_p + (2 * r + hi) * k_pf_p_pitch + l16) =
                __float2bfloat16(p0);
            *reinterpret_cast<__hip_bfloat16*>(s_p + (2 * r + hi) * k_pf_p_pitch + 16 + l16) =
                __float2bfloat16(p1);
        }
        __builtin_amdgcn_wave_barrier();  // s_p store -> A-fragment load (same wave)

        // Wait for / stage V into s_kv, then the whole block must see it.
        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            cp_async_wait<0>();
        } else {
            stage_dense_kv_tile<Tag, true>(s_kv, v_cache, aux_cache, v_sink, v_win, kv_heads, g,
                                           j0, kv_cta_end, boundary, nullptr, tid, warp, lane);
        }
        __syncthreads();

        // P @ V: O[q,d] += P[q,kv] * V[kv,d]. AMD has no ldmatrix.trans, so V
        // is transposed 16x16 into the wave-private s_vt scratch (dflash2
        // gfx11 pattern): each lane holds 8 halves of one kv row and scatters
        // them into s_vt[col][kv]; the B-fragment then loads V^T rows.
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const bv16 pf = wmma_ld_bv16_chunks(s_p + l16 * k_pf_p_pitch + ks * 16,
                                                s_p + l16 * k_pf_p_pitch + ks * 16 + 8);
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const uint32_t vaddr =
                    static_cast<uint32_t>(swizzle_chunk<k_pf_dch>(ks * 16 + l16, 2 * nt + hi));
                const uint4 v = *reinterpret_cast<const uint4*>(s_kv + vaddr);
                // RAW BITS: s_vt holds bf16 bit patterns; assigning through
                // __hip_bfloat16* would convert value->uint16 (truncation).
                const uint16_t* const vh = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
                for (int j = 0; j < 8; ++j) s_vt[(hi * 8 + j) * k_pf_vt_pitch + l16] = vh[j];
                __builtin_amdgcn_wave_barrier();
                const bv16 bf = wmma_ld_bv16(s_vt + l16 * k_pf_vt_pitch);
                o[nt] = wmma_bf16_16x16x16(pf, bf, o[nt]);
                __builtin_amdgcn_wave_barrier();  // s_vt load done before next overwrite
            }
        }
        __syncthreads();  // next tile overwrites s_kv
    }

    // Row sums live per-lane (each lane holds one column of its rows); reduce
    // across the 16 lanes sharing a row (same hi) before normalizing.
#pragma unroll
    for (int r = 0; r < 8; ++r) {
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            l[r] += __shfl_xor_sync(0xFFFFFFFFull, l[r], off, 16);
        }
    }

    // Epilogue: normalize by the row sums, write O through the s_q region
    // (Q is dead), then the row-parallel gate/store readback of the reference
    // body (inv_l comes from LDS — the accumulator lane mapping differs).
    float inv_l[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) inv_l[r] = l[r] > 0.0f ? (1.0f / l[r]) : 0.0f;
    if (l16 == 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) s_invl[2 * r + hi] = inv_l[r];
    }

    auto* const s_out_w = reinterpret_cast<float*>(s_q) + warp * 8 * k_gqa_d;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (hi == h) {
#pragma unroll
            for (int nt = 0; nt < 16; ++nt)
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    s_out_w[r * k_gqa_d + nt * 16 + l16] = o[nt][r];
        }
        __builtin_amdgcn_wave_barrier();
        for (int rr = 0; rr < 8; ++rr) {
            const int row_idx = r0 + warp * 16 + 2 * rr + h;
            if (row_idx >= rows) break;
            const float inv_l_row = s_invl[2 * rr + h];
            const float4 f0 = *reinterpret_cast<const float4*>(s_out_w + rr * k_gqa_d + 4 * lane);
            const float4 f1 =
                *reinterpret_cast<const float4*>(s_out_w + rr * k_gqa_d + 128 + 4 * lane);
            float o0[4] = {f0.x, f0.y, f0.z, f0.w};
            float o1[4] = {f1.x, f1.y, f1.z, f1.w};
            const int t = row_idx / gqa;
            const int hh = g * gqa + (row_idx - t * gqa);
            const uint16_t* const gate_ptr =
                gate != nullptr
                    ? (gate + static_cast<std::size_t>(t) * gate_row_stride +
                       static_cast<std::size_t>(hh) * gate_head_stride)
                    : nullptr;
            uint16_t* const out_ptr =
                out + (static_cast<std::size_t>(t) * q_heads + hh) * k_gqa_d;
            gqa_store_out<RotateQOut>(o0, o1, inv_l_row, gate_ptr, out_ptr, lane);
        }
        __builtin_amdgcn_wave_barrier();  // s_out_w read done before next round
    }
}

// ---- AMD wave32 WMMA port of gqa_prefill_sparse_tc_kernel ----------------
// Non-seal formats only (bf16 / fp8); the launcher fails loud for seal.
//
// Split-KV flash attention: the CTA covers ONE query token x 8 q-heads x one
// kv head; the 4 warps split the selected slots 16-at-a-time and merge at the
// end. S is computed TRANSPOSED (S^T[slot, q] = K @ Q^T maps directly onto the
// wmma row-chunk layout), so the softmax runs over the accumulator rows per
// q column (local max over r + one shfl_xor(16) with the parity partner),
// P^T round-trips through a per-warp q-major LDS tile, and P@V is computed as
// O^T[d, q] += V^T[d, slot] * P^T[slot, q] with V^T transposed 16x16 into the
// wave-private s_vt scratch (dense-port pattern). The NVIDIA movmatrix step
// (P^T C-layout -> B operand) has no AMD analog and is not needed here: the
// s_p q-major round-trip feeds the B fragment directly.
//
// LDS layout (bytes; GqaSparseSmem<false> keeps s_q/s_kv/s_tok, the WMMA path
// appends its own regions; the epilogue reuses s_kv/s_q once the slot loop is
// done):
//   s_q    [0,      4096)   8 rows x 256 halves, swizzle_chunk<k_pf_dch>
//   s_kv   [4096,   36864)  per-warp 16 slots x 256 halves (K, then V)
//   s_tok  [36864,  37120)  per-warp 16 slot->token ids
//   s_p    [37120,  38656)  per-warp P tile: 8 q x 24 halves (q-major)
//   s_vt   [38656,  41728)  per-warp V^T scratch: 16 x 24 halves
//   total 41728 <= 49152 (<= 64KB gfx1100 workgroup limit)
//   epilogue: s_oT on s_kv ([d][q] pitch 8 floats per warp, 8KB), merge
//   weights (s_m/s_l/s_aw/s_invl, 104 floats) on s_q.
//
// The wmma N dimension is 16 but a CTA owns 8 q rows: B-fragment rows 8..15
// read past s_q into the (finite) K tile and P rows 8..15 read the s_vt
// region — both are invalid-q columns whose outputs are never stored; wmma
// elements are column-independent, so the garbage cannot reach valid columns.

template <class Tag, bool RotateQOut = Tag::k_is_seal>
__global__ void __launch_bounds__(k_pf_nt, 2)
    gqa_prefill_sparse_tc_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                                 int gate_head_stride, int gate_row_stride,
                                 const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                                 const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                                 const void* __restrict__ v_sink, const void* __restrict__ k_win,
                                 const void* __restrict__ v_win, int q_heads, int kv_heads,
                                 int qi_offset, int pos0, int kv_len,
                                 const int32_t* __restrict__ selected_blocks, int top_blocks,
                                 int compress_ratio, float scale_log2e, uint16_t* __restrict__ out,
                                 const uint16_t* __restrict__ k_unpacked,
                                 const uint16_t* __restrict__ v_unpacked,
                                 const int32_t* __restrict__ remapped_blocks,
                                 int kv_head_offset) {
    using S = GqaSparseSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int qi = qi_offset + static_cast<int>(blockIdx.x);
    const int g = kv_head_offset + static_cast<int>(blockIdx.y);
    const int qg = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_kv = reinterpret_cast<uint16_t*>(smc + S::k_kv_off);
    auto* const s_tok = reinterpret_cast<int*>(smc + S::k_tok_off);
    auto* const s_p = reinterpret_cast<uint16_t*>(smc + S::k_bytes) + warp * (8 * k_pf_sp_pitch);
    auto* const s_vt = reinterpret_cast<uint16_t*>(smc + S::k_bytes) +
                         4 * (8 * k_pf_sp_pitch) + warp * (16 * k_pf_vt_pitch);

    // Q staging: identical cp_async path to the reference body (non-seal).
    for (int step = 0; step < 2; ++step) {
        const int r = step * k_pf_nw + warp;
        const int q_local = qg * 8 + r;
        if (q_local < gqa) {
            const int hq = g * gqa + q_local;
            const std::size_t q_off = (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
            cp_async16(s_q + swizzle_chunk<k_pf_dch>(r, lane), q + q_off + lane * 8);
        } else {
            store_swizzled_zero_row(s_q, r, lane);
        }
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();
    const int ctx_len = pos0 + qi + 1;
    const int kv_end = ctx_len < kv_len ? ctx_len : kv_len;
    const int boundary = 0;  // non-seal
    const int n_pool_blocks = kv_end / compress_ratio;
    const int tail_start = n_pool_blocks * compress_ratio;
    const int tail_len = kv_end - tail_start;
    const int sel_tokens = top_blocks * compress_ratio;
    const int total_slots = sel_tokens + tail_len;

    uint16_t* const s_kv_w = s_kv + warp * 16 * k_gqa_d;
    int* const s_tok_w = s_tok + warp * 16;

    // Per-lane online-softmax state for q column l16 (cols 8..15 are invalid
    // and never stored); o[nt][r] = O^T[d = nt*16 + 2r + hi, q = l16].
    fv8 o[16];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt] = wmma_fv8_zero();
    float m = -INFINITY;
    float l = 0.0f;

#pragma unroll 1
    for (int slot_base = warp * 16; slot_base < total_slots; slot_base += k_pf_nw * 16) {
        // Slot -> token mapping (identical to the reference non-seal branch).
        if (lane < 16) {
            const int slot = slot_base + lane;
            int tok = -1;
            if (slot < total_slots) {
                if (slot < sel_tokens) {
                    const int b_ord = slot / compress_ratio;
                    const int b_rem = slot - b_ord * compress_ratio;
                    const int blk =
                        selected_blocks[static_cast<std::size_t>(qi) * top_blocks + b_ord];
                    tok = blk >= 0 ? (blk * compress_ratio + b_rem) : -1;
                } else {
                    tok = tail_start + (slot - sel_tokens);
                }
            }
            s_tok_w[lane] = tok;
        }
        __syncwarp();

        stage_sparse_kv_warp<Tag, false>(s_kv_w, s_tok_w, k_cache, aux_cache, k_sink, k_win,
                                         kv_heads, g, boundary, nullptr, lane);
        if constexpr (Tag::k_kind == GqaKvKind::bf16) cp_async_wait<0>();
        // HIP: the K fragment loads below are flat_load (vmcnt); the staging
        // stores above are ds_store (lgkmcnt). __syncwarp lowers to s_barrier only
        // — it waits on NEITHER counter, so a flat_load can read stale LDS while
        // the ds_store is still in flight (dense uses __syncthreads here). Drain both.
        __builtin_amdgcn_s_waitcnt(0);
        __syncwarp();

        // S^T[slot, q] = K[slot, :] . Q[q, :] over this warp's 16 slots:
        // sc[r] = C[slot = 2r + hi, q = l16]. Both fragments are row-chunk
        // loads (A = K rows from s_kv_w, Bt = Q rows from s_q).
        fv8 sc = wmma_fv8_zero();
#pragma unroll 2
        for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
            const uint32_t ka0 = static_cast<uint32_t>(swizzle_chunk<k_pf_dch>(l16, kk * 2));
            const uint32_t ka1 = static_cast<uint32_t>(swizzle_chunk<k_pf_dch>(l16, kk * 2 + 1));
            const uint32_t qa0 = static_cast<uint32_t>(swizzle_chunk<k_pf_dch>(l16, kk * 2));
            const uint32_t qa1 = static_cast<uint32_t>(swizzle_chunk<k_pf_dch>(l16, kk * 2 + 1));
            const bv16 af = wmma_ld_bv16_chunks(s_kv_w + ka0, s_kv_w + ka1);
            const bv16 bf = wmma_ld_bv16_chunks(s_q + qa0, s_q + qa1);
            sc = wmma_bf16_16x16x16(af, bf, sc);
        }
        __builtin_amdgcn_s_waitcnt(0);  // drain K flat_loads before the V ds_store overwrite
        __syncwarp();                   // all lanes done reading K before the V overwrite

        // bf16: stage V now (a synchronous copy on HIP) — s_kv_w is overwritten
        // only after every lane finished reading the K tile.
        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            stage_sparse_kv_warp<Tag, true>(s_kv_w, s_tok_w, v_cache, aux_cache, v_sink, v_win,
                                            kv_heads, g, boundary, nullptr, lane);
        }

        // Mask invalid slots, column max over the 16 slots, online-softmax
        // rescale. The softmax runs over slots (accumulator rows) per q
        // column: local max over r + one shfl_xor(16) merges the slot-parity
        // partner lane holding the other half of the rows.
        float rm = m;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const bool ok = s_tok_w[2 * r + hi] != -1;
            float x = sc[r] * scale_log2e;
            if (!ok) x = -INFINITY;
            sc[r] = x;
            rm = fmaxf(rm, x);
        }
        rm = fmaxf(rm, __shfl_xor_sync(0xFFFFFFFFull, rm, 16));
        const float mref = (rm == -INFINITY) ? 0.0f : rm;
        const float alpha = (m == -INFINITY) ? 0.0f : ex2_approx_ftz(m - mref);
        m = rm;
        l *= alpha;
        if (__any_sync(0xFFFFFFFFull, alpha != 1.0f)) {
#pragma unroll
            for (int nt = 0; nt < 16; ++nt)
#pragma unroll
                for (int r = 0; r < 8; ++r) o[nt][r] *= alpha;
        }

        // P^T -> s_p (q-major rows) round-trip; the B fragment then loads P
        // rows directly (no movmatrix analog needed). Accumulate the full
        // 16-slot sum per q column.
        float psum = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float p = ex2_approx_ftz(sc[r] - mref);
            psum += p;
            // Invalid q columns (l16 >= 8) must NOT be stored: the per-warp s_p
            // region is only 8 rows, so rows 8..15 land in the NEXT warp's region
            // and would clobber its valid P rows (no cross-warp barrier here ->
            // per-CTA race -> wrong warp P -> wrong O). The B-fragment load of
            // rows 8..15 still reads garbage; that is fine — wmma columns are
            // independent and those outputs are never stored.
            if (l16 < 8) {
                *reinterpret_cast<__hip_bfloat16*>(s_p + l16 * k_pf_sp_pitch + 2 * r + hi) =
                    __float2bfloat16(p);
            }
        }
        psum += __shfl_xor_sync(0xFFFFFFFFull, psum, 16);
        l += psum;
        __builtin_amdgcn_wave_barrier();  // s_p store -> B-fragment load (same wave)

        // Wait for / stage V, then P @ V as O^T[d, q] += V^T[d, slot] * P^T[slot, q].
        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            cp_async_wait<0>();
        } else {
            stage_sparse_kv_warp<Tag, true>(s_kv_w, s_tok_w, v_cache, aux_cache, v_sink, v_win,
                                            kv_heads, g, boundary, nullptr, lane);
        }
        // Drain the V (bf16: staged above) and P ds_stores before the P@V flat_loads
        // read s_kv_w / s_p — same flat(vmcnt)/ds(lgkmcnt) ordering as the K boundary.
        __builtin_amdgcn_s_waitcnt(0);
        __syncwarp();

#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            // Transpose V[slot = l16][d = nt*16 + hi*8 .. +7] into s_vt[col][slot].
            const uint32_t vaddr =
                static_cast<uint32_t>(swizzle_chunk<k_pf_dch>(l16, 2 * nt + hi));
            const uint4 v = *reinterpret_cast<const uint4*>(s_kv_w + vaddr);
            // RAW BITS: s_vt holds bf16 bit patterns (see the dense port).
            const uint16_t* const vh = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
            for (int j = 0; j < 8; ++j) s_vt[(hi * 8 + j) * k_pf_vt_pitch + l16] = vh[j];
            __builtin_amdgcn_wave_barrier();
            const bv16 vt = wmma_ld_bv16(s_vt + l16 * k_pf_vt_pitch);    // A = V^T row d
            const bv16 pf = wmma_ld_bv16(s_p + l16 * k_pf_sp_pitch);     // B = P row q
            o[nt] = wmma_bf16_16x16x16(vt, pf, o[nt]);
            __builtin_amdgcn_wave_barrier();  // s_vt load done before next overwrite
        }
        __syncwarp();  // all lanes done reading V/s_p before the next chunk
    }

    // The epilogue reuses s_q row 0 for the cross-warp merge weights (s_m/s_l/
    // s_aw/s_invl). Every warp must finish reading the shared Q tile before ANY
    // warp overwrites row 0 — without this barrier a warp with a lighter slot
    // chunk races ahead and clobbers s_q row 0 while slower warps are still in
    // the slot loop reading it (corrupts q column 0 -> NaN).
    __syncthreads();

    // ---- Cross-warp merge ----
    // Each warp covered a different 16-slot chunk with its own (m, l); combine
    // with the online-softmax weights aw = exp2(m_w - m_all). s_oT reuses s_kv
    // ([d][q] pitch 8 floats per warp); the merge weights reuse s_q.
    float* const s_oT = reinterpret_cast<float*>(s_kv) + warp * (256 * 8);
    float* const s_m = reinterpret_cast<float*>(s_q);
    float* const s_l = s_m + 32;
    float* const s_aw = s_l + 32;
    float* const s_invl = s_aw + 32;

    // Invalid q columns (l16 >= 8) must NOT be stored: the [d][q] pitch-8 rows
    // would let them clobber the next d row's valid entries.
#pragma unroll
    for (int nt = 0; nt < 16; ++nt)
#pragma unroll
        for (int r = 0; r < 8; ++r)
            if (l16 < 8) s_oT[(nt * 16 + 2 * r + hi) * 8 + l16] = o[nt][r];
    if (hi == 0 && l16 < 8) {
        s_m[warp * 8 + l16] = m;
        s_l[warp * 8 + l16] = l;
    }
    __syncthreads();

    if (tid < 8) {
        float m_all = -INFINITY;
        for (int w = 0; w < 4; ++w) m_all = fmaxf(m_all, s_m[w * 8 + tid]);
        float l_all = 0.0f;
        for (int w = 0; w < 4; ++w) {
            const float mw = s_m[w * 8 + tid];
            const float aw = (mw == -INFINITY) ? 0.0f : ex2_approx_ftz(mw - m_all);
            s_aw[w * 8 + tid] = aw;
            l_all += s_l[w * 8 + tid] * aw;
        }
        s_invl[tid] = l_all > 0.0f ? (1.0f / l_all) : 0.0f;
    }
    __syncthreads();

    // Row-parallel readback: each lane owns d = 4*lane..+3 (o0) and
    // 128 + 4*lane..+3 (o1) for every valid q row of this CTA.
    for (int q_idx = 0; q_idx < 8; ++q_idx) {
        const int q_local = qg * 8 + q_idx;
        if (q_local >= gqa) break;
        const float inv_l_row = s_invl[q_idx];
        float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d0 = 4 * lane + i;
            float a0 = 0.0f;
            float a1 = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float aw = s_aw[w * 8 + q_idx];
                const float* const ow = reinterpret_cast<float*>(s_kv) + w * (256 * 8);
                a0 += aw * ow[d0 * 8 + q_idx];
                a1 += aw * ow[(d0 + 128) * 8 + q_idx];
            }
            o0[i] = a0;
            o1[i] = a1;
        }
        const int t = qi;
        const int hh = g * gqa + q_local;
        const uint16_t* const gate_ptr =
            gate != nullptr
                ? (gate + static_cast<std::size_t>(t) * gate_row_stride +
                   static_cast<std::size_t>(hh) * gate_head_stride)
                : nullptr;
        uint16_t* const out_ptr = out + (static_cast<std::size_t>(t) * q_heads + hh) * k_gqa_d;
        gqa_store_out<RotateQOut>(o0, o1, inv_l_row, gate_ptr, out_ptr, lane);
    }
}
#endif  // SEPPIA_HIP_GQA_PF_WMMA

#if defined(SEPPIA_HIP_ENABLE_TC)
template <class Tag, bool RotateQOut = Tag::k_is_seal>
__global__ void __launch_bounds__(k_pf_nt, Tag::k_is_seal ? 1 : 2)
gqa_prefill_dense_tc_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                            int gate_head_stride, int gate_row_stride,
                            const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                            const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                            const void* __restrict__ v_sink, const void* __restrict__ k_win,
                            const void* __restrict__ v_win, int q_heads, int kv_heads,
                            int dense_tokens, int pos0, int kv_len, float scale_log2e,
                            uint16_t* __restrict__ out) {
    using S = GqaDenseSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int g = static_cast<int>(blockIdx.y);
    const int gqa = q_heads / kv_heads;
    const int rows = dense_tokens * gqa;
    const int r0 = (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * k_pf_br;

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_kv = reinterpret_cast<uint16_t*>(smc + S::k_kv_off);
    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + S::k_lut_off);

    if constexpr (Tag::k_is_seal) {
        fill_seal_lut<0>(s_lut, tid, k_pf_nt);
        __syncthreads();
    }
    if constexpr (RotateQOut) {
        for (int rr = 0; rr < 16; ++rr) {
            const int r = warp * 16 + rr;
            const int row_idx = r0 + r < rows ? (r0 + r) : (rows - 1);
            const int t = row_idx / gqa;
            const int h = g * gqa + (row_idx - t * gqa);
            const std::size_t q_off = (static_cast<std::size_t>(t) * q_heads + h) * k_gqa_d;
            stage_seal_q_row(s_q, r, q + q_off, lane);
        }
        __syncthreads();
    } else {
#pragma unroll
        for (int u = 0; u < (k_pf_br * k_pf_dch) / k_pf_nt; ++u) {
            const int id = tid + u * k_pf_nt;
            const int r = id >> 5;
            const int c = id & 31;
            const int row_idx = r0 + r < rows ? (r0 + r) : (rows - 1);
            const int t = row_idx / gqa;
            const int h = g * gqa + (row_idx - t * gqa);
            cp_async16(s_q + swizzle_chunk<k_pf_dch>(r, c),
                       q + (static_cast<std::size_t>(t) * q_heads + h) * k_gqa_d + c * 8);
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    const int row_hi = r0 + k_pf_br - 1 < rows ? (r0 + k_pf_br - 1) : (rows - 1);
    const int kv_cta_end = min(pos0 + row_hi / gqa + 1, kv_len);
    const int qpos_cta_min = pos0 + r0 / gqa;
    const int boundary = Tag::k_is_seal ? seal_boundary_dev(kv_len) : 0;

    int qpos[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row_idx = min(r0 + warp * 16 + gid + r * 8, rows - 1);
        qpos[r] = pos0 + row_idx / gqa;
    }

    // Keep Q in SMEM so O[32][4] (128 regs) fits within 255 regs/thread with 0 spills at D=256.
    float o[k_gqa_d / 8][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 8; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};

#pragma unroll 1
    for (int j0 = 0; j0 < kv_cta_end; j0 += k_pf_bc) {
        stage_dense_kv_tile<Tag, false>(s_kv, k_cache, aux_cache, k_sink, k_win, kv_heads, g, j0,
                                        kv_cta_end, boundary, s_lut, tid, warp, lane);
        if constexpr (Tag::k_kind == GqaKvKind::bf16) cp_async_wait<0>();
        __syncthreads();

        float sc[k_pf_bc / 8][4];
#pragma unroll
        for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
        }
#pragma unroll 2
        for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
            uint32_t qa[4];
            ldmatrix_x4(qa, s_q + swizzle_chunk<k_pf_dch>(warp * 16 + (lane & 15),
                                                          kk * 2 + (lane >> 4)));
            uint32_t kb[2][4];
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                ldmatrix_x4(kb[np], s_kv + swizzle_chunk<k_pf_dch>(
                                               np * 16 + (lane & 7) + ((lane >> 4) << 3),
                                               kk * 2 + ((lane >> 3) & 1)));
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                mma_m16n8k16_bf16(sc[2 * np], qa, kb[np][0], kb[np][1]);
                mma_m16n8k16_bf16(sc[2 * np + 1], qa, kb[np][2], kb[np][3]);
            }
        }
        __syncthreads();

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            stage_dense_kv_tile<Tag, true>(s_kv, v_cache, aux_cache, v_sink, v_win, kv_heads, g, j0,
                                           kv_cta_end, boundary, s_lut, tid, warp, lane);
        }

        float rmax[2] = {m[0], m[1]};
        const bool need_mask = (j0 + k_pf_bc - 1 > qpos_cta_min) || (j0 + k_pf_bc > kv_len);
        if (!need_mask) {
#pragma unroll
            for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float x = sc[nt][e] * scale_log2e;
                    sc[nt][e] = x;
                    rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < k_pf_bc / 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = e >> 1;
                    const int k_tok = j0 + nt * 8 + t4 * 2 + (e & 1);
                    const bool ok = (k_tok <= qpos[r]) && (k_tok < kv_len);
                    const float x = ok ? (sc[nt][e] * scale_log2e) : -INFINITY;
                    sc[nt][e] = x;
                    rmax[r] = fmaxf(rmax[r], x);
                }
            }
        }

        float mref[2];
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFull, rmax[r], 1));
            rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xFFFFFFFFull, rmax[r], 2));
            mref[r] = (rmax[r] == -INFINITY) ? 0.0f : rmax[r];
            alpha[r] = (m[r] == -INFINITY) ? 0.0f : ex2_approx_ftz(m[r] - mref[r]);
            m[r] = rmax[r];
            l[r] *= alpha[r];
        }
        if (__any_sync(0xFFFFFFFFull, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < k_gqa_d / 8; ++dt) {
                o[dt][0] *= alpha[0];
                o[dt][1] *= alpha[0];
                o[dt][2] *= alpha[1];
                o[dt][3] *= alpha[1];
            }
        }

        uint32_t pa[k_pf_bc / 16][4];
#pragma unroll
        for (int kk = 0; kk < k_pf_bc / 16; ++kk) {
            const float p00 = ex2_approx_ftz(sc[2 * kk][0] - mref[0]);
            const float p01 = ex2_approx_ftz(sc[2 * kk][1] - mref[0]);
            const float p02 = ex2_approx_ftz(sc[2 * kk][2] - mref[1]);
            const float p03 = ex2_approx_ftz(sc[2 * kk][3] - mref[1]);
            const float p10 = ex2_approx_ftz(sc[2 * kk + 1][0] - mref[0]);
            const float p11 = ex2_approx_ftz(sc[2 * kk + 1][1] - mref[0]);
            const float p12 = ex2_approx_ftz(sc[2 * kk + 1][2] - mref[1]);
            const float p13 = ex2_approx_ftz(sc[2 * kk + 1][3] - mref[1]);
            l[0] += p00 + p01 + p10 + p11;
            l[1] += p02 + p03 + p12 + p13;
            pa[kk][0] = pack_bf16x2(p00, p01);
            pa[kk][1] = pack_bf16x2(p02, p03);
            pa[kk][2] = pack_bf16x2(p10, p11);
            pa[kk][3] = pack_bf16x2(p12, p13);
        }

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            cp_async_wait<0>();
        } else {
            stage_dense_kv_tile<Tag, true>(s_kv, v_cache, aux_cache, v_sink, v_win, kv_heads, g, j0,
                                           kv_cta_end, boundary, s_lut, tid, warp, lane);
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < k_pf_bc / 16; ++kk) {
#pragma unroll
            for (int dp = 0; dp < k_gqa_d / 16; ++dp) {
                uint32_t vb[4];
                ldmatrix_x4_trans(
                    vb, s_kv + swizzle_chunk<k_pf_dch>(
                                   kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                   dp * 2 + (lane >> 4)));
                mma_m16n8k16_bf16(o[2 * dp], pa[kk], vb[0], vb[1]);
                mma_m16n8k16_bf16(o[2 * dp + 1], pa[kk], vb[2], vb[3]);
            }
        }
        __syncthreads();
    }

    float inv_l[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        l[r] += __shfl_xor_sync(0xFFFFFFFFull, l[r], 1);
        l[r] += __shfl_xor_sync(0xFFFFFFFFull, l[r], 2);
        inv_l[r] = l[r] > 0.0f ? (1.0f / l[r]) : 0.0f;  // HIP: plain division.
    }

    auto* const s_out_w = reinterpret_cast<float*>(s_q) + warp * 8 * k_gqa_d;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int dt = 0; dt < k_gqa_d / 8; ++dt) {
            s_out_w[gid * k_gqa_d + dt * 8 + t4 * 2 + 0] = o[dt][r * 2 + 0];
            s_out_w[gid * k_gqa_d + dt * 8 + t4 * 2 + 1] = o[dt][r * 2 + 1];
        }
        __syncwarp();
        for (int rr = 0; rr < 8; ++rr) {
            const int row_idx = r0 + warp * 16 + r * 8 + rr;
            if (row_idx >= rows) break;
            const float inv_l_row = __shfl_sync(0xFFFFFFFFull, inv_l[r], rr * 4);
            const float4 f0 = *reinterpret_cast<const float4*>(s_out_w + rr * k_gqa_d + 4 * lane);
            const float4 f1 =
                *reinterpret_cast<const float4*>(s_out_w + rr * k_gqa_d + 128 + 4 * lane);
            float o0[4] = {f0.x, f0.y, f0.z, f0.w};
            float o1[4] = {f1.x, f1.y, f1.z, f1.w};
            const int t = row_idx / gqa;
            const int h = g * gqa + (row_idx - t * gqa);
            const uint16_t* const gate_ptr =
                gate != nullptr
                    ? (gate + static_cast<std::size_t>(t) * gate_row_stride +
                       static_cast<std::size_t>(h) * gate_head_stride)
                    : nullptr;
            uint16_t* const out_ptr = out + (static_cast<std::size_t>(t) * q_heads + h) * k_gqa_d;
            gqa_store_out<RotateQOut>(o0, o1, inv_l_row, gate_ptr, out_ptr, lane);
        }
        __syncwarp();
    }
}

template <class Tag, bool RotateQOut = Tag::k_is_seal>
__global__ void __launch_bounds__(k_pf_nt, 2)
gqa_prefill_sparse_tc_kernel(const uint16_t* __restrict__ q, const uint16_t* __restrict__ gate,
                             int gate_head_stride, int gate_row_stride,
                             const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                             const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                             const void* __restrict__ v_sink, const void* __restrict__ k_win,
                             const void* __restrict__ v_win, int q_heads, int kv_heads,
                             int qi_offset, int pos0, int kv_len,
                             const int32_t* __restrict__ selected_blocks, int top_blocks,
                             int compress_ratio, float scale_log2e, uint16_t* __restrict__ out,
                             const uint16_t* __restrict__ k_unpacked,
                             const uint16_t* __restrict__ v_unpacked,
                             const int32_t* __restrict__ remapped_blocks,
                             int kv_head_offset) {
    using S = GqaSparseSmem<Tag::k_is_seal>;
    extern __shared__ __align__(128) char smc[];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;

    const int qi = qi_offset + static_cast<int>(blockIdx.x);
    const int g = kv_head_offset + static_cast<int>(blockIdx.y);
    const int qg = static_cast<int>(blockIdx.z);
    const int gqa = q_heads / kv_heads;

    auto* const s_q = reinterpret_cast<uint16_t*>(smc + S::k_q_off);
    auto* const s_kv = reinterpret_cast<uint16_t*>(smc + S::k_kv_off);
    auto* const s_tok = reinterpret_cast<int*>(smc + S::k_tok_off);
    auto* const s_lut = reinterpret_cast<uint16_t*>(smc + S::k_lut_off);

    if constexpr (Tag::k_is_seal) {
        fill_seal_lut<0>(s_lut, tid, k_pf_nt);
        __syncthreads();
    }

    for (int step = 0; step < 2; ++step) {
        const int r = step * k_pf_nw + warp;
        const int q_local = qg * 8 + r;
        if (q_local < gqa) {
            const int hq = g * gqa + q_local;
            const std::size_t q_off = (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
            if constexpr (RotateQOut) {
                stage_seal_q_row(s_q, r, q + q_off, lane);
            } else {
                cp_async16(s_q + swizzle_chunk<k_pf_dch>(r, lane), q + q_off + lane * 8);
            }
        } else {
            store_swizzled_zero_row(s_q, r, lane);
        }
    }
    if constexpr (!RotateQOut) {
        cp_async_commit();
        cp_async_wait<0>();
    }
    __syncthreads();

    const int ctx_len = pos0 + qi + 1;
    const int kv_end = ctx_len < kv_len ? ctx_len : kv_len;
    const int boundary = Tag::k_is_seal ? seal_boundary_dev(kv_len) : 0;
    const int n_pool_blocks = kv_end / compress_ratio;
    const int tail_start = n_pool_blocks * compress_ratio;
    const int tail_len = kv_end - tail_start;
    const int sel_tokens = top_blocks * compress_ratio;
    const int total_slots = sel_tokens + tail_len;

    uint16_t* const s_kv_w = s_kv + warp * 16 * k_gqa_d;
    int* const s_tok_w = s_tok + warp * 16;

    float o[k_gqa_d / 16][4];
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.0f;
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.0f;
    float l1 = 0.0f;

#pragma unroll 1
    for (int slot_base = warp * 16; slot_base < total_slots; slot_base += k_pf_nw * 16) {
        if (lane < 16) {
            const int slot = slot_base + lane;
            int tok = -1;
            if (slot < total_slots) {
                if constexpr (Tag::k_is_seal) {
                    if (remapped_blocks != nullptr) {
                        if (slot < sel_tokens) {
                            const int b_ord = slot / compress_ratio;
                            const int b_rem = slot - b_ord * compress_ratio;
                            const int rblk = remapped_blocks
                                [static_cast<std::size_t>(blockIdx.x) * top_blocks + b_ord];
                            if (rblk >= 0) {
                                tok = rblk * compress_ratio + b_rem;
                            } else if (rblk <= -2) {
                                tok = -((-(rblk + 2)) * compress_ratio + b_rem) - 2;
                            }
                        } else {
                            tok = -(tail_start + (slot - sel_tokens)) - 2;
                        }
                    } else if (slot < sel_tokens) {
                        const int b_ord = slot / compress_ratio;
                        const int b_rem = slot - b_ord * compress_ratio;
                        const int blk =
                            selected_blocks[static_cast<std::size_t>(qi) * top_blocks + b_ord];
                        tok = blk >= 0 ? (blk * compress_ratio + b_rem) : -1;
                    } else {
                        tok = tail_start + (slot - sel_tokens);
                    }
                } else {
                    if (slot < sel_tokens) {
                        const int b_ord = slot / compress_ratio;
                        const int b_rem = slot - b_ord * compress_ratio;
                        const int blk =
                            selected_blocks[static_cast<std::size_t>(qi) * top_blocks + b_ord];
                        tok = blk >= 0 ? (blk * compress_ratio + b_rem) : -1;
                    } else {
                        tok = tail_start + (slot - sel_tokens);
                    }
                }
            }
            s_tok_w[lane] = tok;
        }
        __syncwarp();

        if constexpr (Tag::k_is_seal) {
            if (remapped_blocks != nullptr) {
                stage_sparse_kv_warp_cached<Tag, false, true>(s_kv_w, s_tok_w, k_unpacked, k_cache,
                                                              aux_cache, k_sink, k_win, kv_heads, g,
                                                              boundary, s_lut, lane);
            } else {
                stage_sparse_kv_warp<Tag, false>(s_kv_w, s_tok_w, k_cache, aux_cache, k_sink, k_win,
                                                 kv_heads, g, boundary, s_lut, lane);
            }
        } else {
            stage_sparse_kv_warp<Tag, false>(s_kv_w, s_tok_w, k_cache, aux_cache, k_sink, k_win,
                                             kv_heads, g, boundary, s_lut, lane);
            if constexpr (Tag::k_kind == GqaKvKind::bf16) cp_async_wait<0>();
        }
        __syncwarp();

        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
        for (int kk = 0; kk < k_pf_dch / 2; ++kk) {
            uint32_t ka[4];
            ldmatrix_x4(ka, s_kv_w + swizzle_chunk<k_pf_dch>(lane & 15, kk * 2 + (lane >> 4)));
            uint32_t qb[2];
            ldmatrix_x2(qb, s_q + swizzle_chunk<k_pf_dch>(lane & 7, kk * 2 + ((lane >> 3) & 1)));
            mma_m16n8k16_bf16(s, ka, qb[0], qb[1]);
        }
        __syncwarp();

        bool v_async_seal = false;
        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            stage_sparse_kv_warp<Tag, true>(s_kv_w, s_tok_w, v_cache, aux_cache, v_sink, v_win,
                                            kv_heads, g, boundary, s_lut, lane);
        } else if constexpr (Tag::k_is_seal) {
            if (remapped_blocks != nullptr) {
                __syncwarp();
                v_async_seal = stage_sparse_kv_warp_cached<Tag, true, false>(
                    s_kv_w, s_tok_w, v_unpacked, v_cache, aux_cache, v_sink, v_win, kv_heads, g,
                    boundary, s_lut, lane);
            }
        }

        const bool v0 = s_tok_w[gid] != -1;
        const bool v1 = s_tok_w[gid + 8] != -1;
        s[0] = v0 ? (s[0] * scale_log2e) : -INFINITY;
        s[1] = v0 ? (s[1] * scale_log2e) : -INFINITY;
        s[2] = v1 ? (s[2] * scale_log2e) : -INFINITY;
        s[3] = v1 ? (s[3] * scale_log2e) : -INFINITY;

        float rm0 = fmaxf(m0, fmaxf(s[0], s[2]));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFull, rm0, 4));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFull, rm0, 8));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFull, rm0, 16));
        float rm1 = fmaxf(m1, fmaxf(s[1], s[3]));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFull, rm1, 4));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFull, rm1, 8));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFull, rm1, 16));

        const float mref0 = (rm0 == -INFINITY) ? 0.0f : rm0;
        const float mref1 = (rm1 == -INFINITY) ? 0.0f : rm1;
        const float a0 = (m0 == -INFINITY) ? 0.0f : ex2_approx_ftz(m0 - mref0);
        const float a1 = (m1 == -INFINITY) ? 0.0f : ex2_approx_ftz(m1 - mref1);
        m0 = rm0;
        m1 = rm1;
        l0 *= a0;
        l1 *= a1;
        if (__any_sync(0xFFFFFFFFull, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
                o[dt][0] *= a0;
                o[dt][2] *= a0;
                o[dt][1] *= a1;
                o[dt][3] *= a1;
            }
        }

        const float p0 = ex2_approx_ftz(s[0] - mref0);
        const float p1 = ex2_approx_ftz(s[1] - mref1);
        const float p2 = ex2_approx_ftz(s[2] - mref0);
        const float p3 = ex2_approx_ftz(s[3] - mref1);
        l0 += p0 + p2;
        l1 += p1 + p3;
        const uint32_t pb0 = movmatrix_x1(pack_bf16x2(p0, p1));
        const uint32_t pb1 = movmatrix_x1(pack_bf16x2(p2, p3));

        if constexpr (Tag::k_kind == GqaKvKind::bf16) {
            cp_async_wait<0>();
        } else if constexpr (Tag::k_is_seal) {
            if (remapped_blocks != nullptr) {
                if (v_async_seal) cp_async_wait<0>();
            } else {
                stage_sparse_kv_warp<Tag, true>(s_kv_w, s_tok_w, v_cache, aux_cache, v_sink, v_win,
                                                kv_heads, g, boundary, s_lut, lane);
            }
        } else {
            stage_sparse_kv_warp<Tag, true>(s_kv_w, s_tok_w, v_cache, aux_cache, v_sink, v_win,
                                            kv_heads, g, boundary, s_lut, lane);
        }
        __syncwarp();

#pragma unroll
        for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
            uint32_t va[4];
            ldmatrix_x4_trans(
                va, s_kv_w + swizzle_chunk<k_pf_dch>((lane & 7) + ((lane >> 4) << 3),
                                                     dt * 2 + ((lane >> 3) & 1)));
            mma_m16n8k16_bf16(o[dt], va, pb0, pb1);
        }
        __syncwarp();
    }

    l0 += __shfl_xor_sync(0xFFFFFFFFull, l0, 4);
    l0 += __shfl_xor_sync(0xFFFFFFFFull, l0, 8);
    l0 += __shfl_xor_sync(0xFFFFFFFFull, l0, 16);
    l1 += __shfl_xor_sync(0xFFFFFFFFull, l1, 4);
    l1 += __shfl_xor_sync(0xFFFFFFFFull, l1, 8);
    l1 += __shfl_xor_sync(0xFFFFFFFFull, l1, 16);

    __syncthreads();

    auto* const s_m = reinterpret_cast<float*>(s_q);
    auto* const s_l = s_m + k_pf_nw * 8;
    auto* const s_o = reinterpret_cast<float*>(s_kv);
    if (gid == 0) {
        s_m[warp * 8 + t4 * 2 + 0] = m0;
        s_m[warp * 8 + t4 * 2 + 1] = m1;
        s_l[warp * 8 + t4 * 2 + 0] = l0;
        s_l[warp * 8 + t4 * 2 + 1] = l1;
    }
    float* const s_o_w = s_o + warp * 8 * k_gqa_d;
#pragma unroll
    for (int dt = 0; dt < k_gqa_d / 16; ++dt) {
        s_o_w[(t4 * 2 + 0) * k_gqa_d + dt * 16 + gid] = o[dt][0];
        s_o_w[(t4 * 2 + 1) * k_gqa_d + dt * 16 + gid] = o[dt][1];
        s_o_w[(t4 * 2 + 0) * k_gqa_d + dt * 16 + gid + 8] = o[dt][2];
        s_o_w[(t4 * 2 + 1) * k_gqa_d + dt * 16 + gid + 8] = o[dt][3];
    }
    __syncthreads();

    for (int sub = 0; sub < 2; ++sub) {
        const int r = warp * 2 + sub;
        const int q_local = qg * 8 + r;
        if (q_local >= gqa) continue;

        float m_all = -INFINITY;
#pragma unroll
        for (int w = 0; w < k_pf_nw; ++w) m_all = fmaxf(m_all, s_m[w * 8 + r]);

        float l_all = 0.0f;
        float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < k_pf_nw; ++w) {
            const float mw = s_m[w * 8 + r];
            const float aw = (mw == -INFINITY) ? 0.0f : ex2_approx_ftz(mw - m_all);
            l_all += s_l[w * 8 + r] * aw;
            const float* const pw = s_o + (w * 8 + r) * k_gqa_d;
            const float4 f0 = *reinterpret_cast<const float4*>(pw + 4 * lane);
            const float4 f1 = *reinterpret_cast<const float4*>(pw + 128 + 4 * lane);
            o0[0] = fmaf(aw, f0.x, o0[0]);
            o0[1] = fmaf(aw, f0.y, o0[1]);
            o0[2] = fmaf(aw, f0.z, o0[2]);
            o0[3] = fmaf(aw, f0.w, o0[3]);
            o1[0] = fmaf(aw, f1.x, o1[0]);
            o1[1] = fmaf(aw, f1.y, o1[1]);
            o1[2] = fmaf(aw, f1.z, o1[2]);
            o1[3] = fmaf(aw, f1.w, o1[3]);
        }

        const float inv_l = l_all > 0.0f ? (1.0f / l_all) : 0.0f;  // HIP: plain division.
        const int hq = g * gqa + q_local;
        const uint16_t* const gate_ptr =
            gate != nullptr
                ? (gate + static_cast<std::size_t>(qi) * gate_row_stride +
                   static_cast<std::size_t>(hq) * gate_head_stride)
                : nullptr;
        uint16_t* const out_ptr =
            out + (static_cast<std::size_t>(qi) * q_heads + hq) * k_gqa_d;
        gqa_store_out<RotateQOut>(o0, o1, inv_l, gate_ptr, out_ptr, lane);
    }
}
#endif  // SEPPIA_HIP_ENABLE_TC

template <class Tag, bool RotateQOut = Tag::k_is_seal>
void run_gqa_prefill(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                     float scale_log2e, hipStream_t stream) {
#if defined(SEPPIA_HIP_GQA_PF_WMMA)
    if constexpr (Tag::k_is_seal) {
        SEPPIA_CHECK(false,
                     "attn::gqa_prefill: SealKV formats are pending the AMD WMMA port (phase 4); "
                     "use kv=bf16 or kv=fp8");
    } else {
        const int gqa = args.shape.gqa();
        const bool has_sparse = (args.selected_blocks != nullptr && args.top_blocks > 0);
        const int dense_tokens =
            has_sparse ? std::clamp(args.budget_tokens - args.pos0, 0, args.tokens) : args.tokens;
        const int sparse_tokens = args.tokens - dense_tokens;

        if (dense_tokens > 0) {
            constexpr std::size_t k_smem = k_pf_smem_amd;
            set_dynamic_smem_once(gqa_prefill_dense_tc_kernel<Tag, RotateQOut>, k_smem, true);
            const int rows = dense_tokens * gqa;
            const dim3 grid(static_cast<unsigned>((rows + k_pf_br - 1) / k_pf_br),
                            static_cast<unsigned>(args.shape.kv_heads));
            gqa_prefill_dense_tc_kernel<Tag, RotateQOut><<<grid, k_pf_nt, k_smem, stream>>>(
                static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                gate_hs, gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink,
                args.v_sink, args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads,
                dense_tokens, args.pos0, kv_len, scale_log2e, static_cast<uint16_t*>(args.out));
            HIP_CHECK(hipGetLastError());
        }

        if (sparse_tokens > 0) {
            constexpr std::size_t k_smem = k_pf_smem_amd_sparse;
            set_dynamic_smem_once(gqa_prefill_sparse_tc_kernel<Tag, RotateQOut>, k_smem, true);
            const int q_groups = (gqa + 7) / 8;
            const dim3 grid(static_cast<unsigned>(sparse_tokens),
                            static_cast<unsigned>(args.shape.kv_heads),
                            static_cast<unsigned>(q_groups));
            gqa_prefill_sparse_tc_kernel<Tag, RotateQOut><<<grid, k_pf_nt, k_smem, stream>>>(
                static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                gate_hs, gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink,
                args.v_sink, args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads,
                dense_tokens, args.pos0, kv_len, args.selected_blocks, args.top_blocks,
                args.compress_ratio, scale_log2e, static_cast<uint16_t*>(args.out), nullptr,
                nullptr, nullptr, 0);
            HIP_CHECK(hipGetLastError());
        }
    }
#else
#if defined(SEPPIA_HIP_ENABLE_TC)
    const int gqa = args.shape.gqa();
    const bool has_sparse = (args.selected_blocks != nullptr && args.top_blocks > 0);
    const int dense_tokens =
        has_sparse ? std::clamp(args.budget_tokens - args.pos0, 0, args.tokens) : args.tokens;
    const int sparse_tokens = args.tokens - dense_tokens;

    if (dense_tokens > 0) {
        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaDenseSmem<Tag::k_is_seal>::k_bytes);
        if constexpr (k_smem > 49152) {
            set_dynamic_smem_once(gqa_prefill_dense_tc_kernel<Tag, RotateQOut>, k_smem, true);
        }
        const int rows = dense_tokens * gqa;
        const dim3 grid(static_cast<unsigned>((rows + k_pf_br - 1) / k_pf_br),
                        static_cast<unsigned>(args.shape.kv_heads));
        gqa_prefill_dense_tc_kernel<Tag, RotateQOut><<<grid, k_pf_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, dense_tokens,
            args.pos0, kv_len, scale_log2e, static_cast<uint16_t*>(args.out));
        HIP_CHECK(hipGetLastError());
    }

    if (sparse_tokens > 0) {
        constexpr std::size_t k_smem =
            static_cast<std::size_t>(GqaSparseSmem<Tag::k_is_seal>::k_bytes);
        set_dynamic_smem_once(gqa_prefill_sparse_tc_kernel<Tag, RotateQOut>, k_smem, true);
        const int q_groups = (gqa + 7) / 8;
        const dim3 grid(static_cast<unsigned>(sparse_tokens),
                        static_cast<unsigned>(args.shape.kv_heads),
                        static_cast<unsigned>(q_groups));
        gqa_prefill_sparse_tc_kernel<Tag, RotateQOut><<<grid, k_pf_nt, k_smem, stream>>>(
            static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate), gate_hs,
            gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink,
            args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, dense_tokens,
            args.pos0, kv_len, args.selected_blocks, args.top_blocks, args.compress_ratio,
            scale_log2e, static_cast<uint16_t*>(args.out), nullptr, nullptr, nullptr, 0);
        HIP_CHECK(hipGetLastError());
    }
#else
    (void)args;
    (void)kv_len;
    (void)gate_hs;
    (void)gate_rs;
    (void)scale_log2e;
    (void)stream;
    // HIP phase 2: TC off — the GQA prefill attention kernels have no software
    // equivalent in this module; fail loudly instead of emitting zeros.
    SEPPIA_CHECK(false, "attn::gqa_prefill requires tensor cores (HIP phase 2: TC off)");
#endif
#endif
}

constexpr int k_unpack_nw = 4;
constexpr int k_unpack_nt = k_unpack_nw * 32;
constexpr std::size_t k_unpack_default_cap_bytes = std::size_t{32} << 20;
constexpr std::size_t k_unpack_sparse_cap_bytes = std::size_t{96} << 20;
constexpr std::size_t k_unpack_min_headroom_bytes = std::size_t{64} << 20;

template <class Tag>
__global__ void __launch_bounds__(k_unpack_nt, 4)
seal_unpack_to_bf16_kernel(const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                           const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                           const void* __restrict__ v_sink, const void* __restrict__ k_win,
                           const void* __restrict__ v_win, int kv_heads, int kv_len, int boundary,
                           uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out) {
    __shared__ uint16_t s_lut[1024];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int idx = static_cast<int>(blockIdx.x);
    const int h = idx % k_gqa_halves;
    const int tmp = idx / k_gqa_halves;
    const int g = tmp % kv_heads;
    const int bi = tmp / kv_heads;
    const int t0 = bi * k_seal_blk;
    if (t0 >= kv_len) return;

    if (t0 < k_seal_sink) {
        const auto* const ks = static_cast<const uint16_t*>(k_sink) +
                               static_cast<std::size_t>(g) * k_seal_sink * k_gqa_d + h * 128;
        const auto* const vs = static_cast<const uint16_t*>(v_sink) +
                               static_cast<std::size_t>(g) * k_seal_sink * k_gqa_d + h * 128;
        for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
            const int t = t0 + slot;
            if (t >= kv_len) break;
            const std::size_t dst_off =
                (static_cast<std::size_t>(t) * kv_heads + g) * k_gqa_d + h * 128 + 4 * lane;
            *reinterpret_cast<uint2*>(k_out + dst_off) = __ldg(
                reinterpret_cast<const uint2*>(ks + static_cast<std::size_t>(t) * k_gqa_d + 4 * lane));
            *reinterpret_cast<uint2*>(v_out + dst_off) = __ldg(
                reinterpret_cast<const uint2*>(vs + static_cast<std::size_t>(t) * k_gqa_d + 4 * lane));
        }
        return;
    }

    if (t0 >= boundary) {
        const auto* const kw = static_cast<const uint16_t*>(k_win) +
                               static_cast<std::size_t>(g) * k_seal_ring * k_gqa_d + h * 128;
        const auto* const vw = static_cast<const uint16_t*>(v_win) +
                               static_cast<std::size_t>(g) * k_seal_ring * k_gqa_d + h * 128;
        for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
            const int t = t0 + slot;
            if (t >= kv_len) break;
            const std::size_t rslot =
                static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
            const std::size_t dst_off =
                (static_cast<std::size_t>(t) * kv_heads + g) * k_gqa_d + h * 128 + 4 * lane;
            *reinterpret_cast<uint2*>(k_out + dst_off) =
                __ldg(reinterpret_cast<const uint2*>(kw + rslot * k_gqa_d + 4 * lane));
            *reinterpret_cast<uint2*>(v_out + dst_off) =
                __ldg(reinterpret_cast<const uint2*>(vw + rslot * k_gqa_d + 4 * lane));
        }
        return;
    }

    fill_seal_lut<0>(s_lut, tid, k_unpack_nt);
    __syncthreads();

    constexpr std::size_t k_kblk_bytes = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
    constexpr std::size_t k_vblk_bytes = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
    const std::size_t hb = (static_cast<std::size_t>(bi) * kv_heads + g) * k_gqa_halves + h;
    const char* const k_blk = static_cast<const char*>(k_cache) + hb * k_kblk_bytes;
    const char* const v_blk = static_cast<const char*>(v_cache) + hb * k_vblk_bytes;
    const char* const a_blk = static_cast<const char*>(aux_cache) + hb * k_seal_aux_bytes;

    for (int slot = warp; slot < k_seal_blk; slot += k_unpack_nw) {
        const int t = t0 + slot;
        float xk[4], xv[4];
        decode_seal_half_token<Tag::k_bk, 0>(k_blk, a_blk, 0, slot, s_lut, lane, xk);
        decode_seal_half_token<Tag::k_bv, 0>(v_blk, a_blk, 1, slot, s_lut, lane, xv);
        const std::size_t dst_off =
            (static_cast<std::size_t>(t) * kv_heads + g) * k_gqa_d + h * 128 + 4 * lane;
        store_bf16x4(k_out + dst_off, xk);
        store_bf16x4(v_out + dst_off, xv);
    }
}

void* seal_unpack_scratch(std::size_t need_bytes, hipStream_t stream) {
    static std::mutex mu;
    static std::array<hip::DeviceBuffer, k_max_cuda_devices> bufs;

    int dev = 0;
    HIP_CHECK(hipGetDevice(&dev));
    if (dev < 0 || dev >= static_cast<int>(bufs.size())) return nullptr;
    const auto d = static_cast<std::size_t>(dev);

    std::lock_guard<std::mutex> lock(mu);
    const std::size_t cur_cap = bufs[d].bytes();
    if (bufs[d] && cur_cap >= need_bytes) return bufs[d].data();

    std::size_t free_b = 0;
    std::size_t total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) return nullptr;
    if (free_b + cur_cap <= need_bytes + k_unpack_min_headroom_bytes) return nullptr;
    const std::size_t max_b = free_b + cur_cap - k_unpack_min_headroom_bytes;
    const std::size_t alloc_b = std::max(need_bytes, std::min(k_unpack_default_cap_bytes, max_b));

    hipStreamCaptureMode prev_mode = hipStreamCaptureModeRelaxed;
    const bool swapped = (hipThreadExchangeStreamCaptureMode(&prev_mode) == hipSuccess);
    struct RestoreCaptureMode {
        hipStreamCaptureMode mode;
        bool active;
        ~RestoreCaptureMode() noexcept {
            if (active) (void)hipThreadExchangeStreamCaptureMode(&mode);
        }
    } restore{prev_mode, swapped};

    if (bufs[d]) {
        hip::sync_setup(stream);
        bufs[d].reset();
    }
    bufs[d] = hip::DeviceBuffer(alloc_b);
    return bufs[d].data();
}

template <class Tag>
void run_seal_unpack_prefill(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                             float scale_log2e, void* scratch, hipStream_t stream) {
    const std::size_t half_elems =
        static_cast<std::size_t>(kv_len) * static_cast<std::size_t>(args.shape.kv_heads) * k_gqa_d;
    auto* const k_bf16 = static_cast<uint16_t*>(scratch);
    auto* const v_bf16 = k_bf16 + half_elems;
    const int n_blocks = (kv_len + k_seal_blk - 1) / k_seal_blk;
    const unsigned grid =
        static_cast<unsigned>(n_blocks * args.shape.kv_heads * k_gqa_halves);
    const int boundary = kv::seal_boundary(kv_len);
    seal_unpack_to_bf16_kernel<Tag><<<grid, k_unpack_nt, 0, stream>>>(
        args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
        args.v_win, args.shape.kv_heads, kv_len, boundary, k_bf16, v_bf16);
    HIP_CHECK(hipGetLastError());

    GqaPrefill bf16_args = args;
    bf16_args.format = kv::Format::bf16;
    bf16_args.k_cache = k_bf16;
    bf16_args.v_cache = v_bf16;
    run_gqa_prefill<GqaFmtTag<GqaKvKind::bf16>, true>(bf16_args, kv_len, gate_hs, gate_rs,
                                                      scale_log2e, stream);
}

__global__ void __launch_bounds__(256)
seal_sparse_collect_kernel(const int32_t* __restrict__ selected_blocks, int n_entries,
                           int n_qsa_blocks, int max_slots, int32_t* __restrict__ blk_to_slot,
                           int32_t* __restrict__ slot_to_blk, uint32_t* __restrict__ slot_count) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= n_entries) return;
    const int blk = selected_blocks[idx];
    if (blk < 0 || blk >= n_qsa_blocks) return;
    if (atomicCAS(blk_to_slot + blk, -1, -2) == -1) {
        const uint32_t slot = atomicAdd(slot_count, 1u);
        if (slot < static_cast<uint32_t>(max_slots)) {
            blk_to_slot[blk] = static_cast<int32_t>(slot);
            slot_to_blk[slot] = blk;
        } else {
            blk_to_slot[blk] = -3;
        }
    }
}

__global__ void __launch_bounds__(256)
seal_sparse_remap_kernel(const int32_t* __restrict__ selected_blocks, int n_entries,
                         int n_qsa_blocks, const int32_t* __restrict__ blk_to_slot,
                         int32_t* __restrict__ remapped_blocks) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (idx >= n_entries) return;
    const int blk = selected_blocks[idx];
    if (blk < 0 || blk >= n_qsa_blocks) {
        remapped_blocks[idx] = -1;
        return;
    }
    const int slot = blk_to_slot[blk];
    remapped_blocks[idx] = slot >= 0 ? slot : -(blk + 2);
}

template <class Tag>
__global__ void __launch_bounds__(k_unpack_nt, 4)
seal_unpack_sparse_slots_kernel(const void* __restrict__ k_cache, const void* __restrict__ v_cache,
                                const void* __restrict__ aux_cache, const void* __restrict__ k_sink,
                                const void* __restrict__ v_sink, const void* __restrict__ k_win,
                                const void* __restrict__ v_win, int kv_heads, int g, int kv_len,
                                int boundary, int compress_ratio, int max_slots,
                                const int32_t* __restrict__ slot_to_blk,
                                const uint32_t* __restrict__ slot_count,
                                uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out) {
    __shared__ uint16_t s_lut[1024];

    const uint32_t raw_cnt = *slot_count;
    const uint32_t valid_slots =
        raw_cnt < static_cast<uint32_t>(max_slots) ? raw_cnt : static_cast<uint32_t>(max_slots);
    const int slot_base = static_cast<int>(blockIdx.x) * 4;
    if (static_cast<uint32_t>(slot_base) >= valid_slots) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = static_cast<int>(blockIdx.y);

    fill_seal_lut<0>(s_lut, tid, k_unpack_nt);
    __syncthreads();

    constexpr std::size_t k_kblk_bytes = static_cast<std::size_t>(Tag::k_bk * 256 + 32);
    constexpr std::size_t k_vblk_bytes = static_cast<std::size_t>(Tag::k_bv * 256 + 32);
    const auto* const ks = static_cast<const uint16_t*>(k_sink) +
                           static_cast<std::size_t>(g) * k_seal_sink * k_gqa_d + h * 128;
    const auto* const vs = static_cast<const uint16_t*>(v_sink) +
                           static_cast<std::size_t>(g) * k_seal_sink * k_gqa_d + h * 128;
    const auto* const kw = static_cast<const uint16_t*>(k_win) +
                           static_cast<std::size_t>(g) * k_seal_ring * k_gqa_d + h * 128;
    const auto* const vw = static_cast<const uint16_t*>(v_win) +
                           static_cast<std::size_t>(g) * k_seal_ring * k_gqa_d + h * 128;

    const int slot = slot_base + warp;
    if (static_cast<uint32_t>(slot) >= valid_slots) return;
    const int blk = slot_to_blk[slot];
    const int t0 = blk * compress_ratio;
    if (t0 >= kv_len) return;

    for (int sub = 0; sub < compress_ratio; ++sub) {
        const int t = t0 + sub;
        if (t >= kv_len) break;
        const std::size_t dst_off =
            static_cast<std::size_t>(slot * compress_ratio + sub) * k_gqa_d + h * 128 + 4 * lane;
        if (t < k_seal_sink) {
            *reinterpret_cast<uint2*>(k_out + dst_off) = __ldg(
                reinterpret_cast<const uint2*>(ks + static_cast<std::size_t>(t) * k_gqa_d + 4 * lane));
            *reinterpret_cast<uint2*>(v_out + dst_off) = __ldg(
                reinterpret_cast<const uint2*>(vs + static_cast<std::size_t>(t) * k_gqa_d + 4 * lane));
        } else if (t >= boundary) {
            const std::size_t rslot =
                static_cast<std::size_t>((t - k_seal_sink) & (k_seal_ring - 1));
            *reinterpret_cast<uint2*>(k_out + dst_off) =
                __ldg(reinterpret_cast<const uint2*>(kw + rslot * k_gqa_d + 4 * lane));
            *reinterpret_cast<uint2*>(v_out + dst_off) =
                __ldg(reinterpret_cast<const uint2*>(vw + rslot * k_gqa_d + 4 * lane));
        } else {
            const int bi = t >> 4;
            const int s_in = t & 15;
            const std::size_t hb = (static_cast<std::size_t>(bi) * kv_heads + g) * k_gqa_halves + h;
            const char* const k_blk = static_cast<const char*>(k_cache) + hb * k_kblk_bytes;
            const char* const v_blk = static_cast<const char*>(v_cache) + hb * k_vblk_bytes;
            const char* const a_blk = static_cast<const char*>(aux_cache) + hb * k_seal_aux_bytes;
            float xk[4], xv[4];
            decode_seal_half_token<Tag::k_bk, 0>(k_blk, a_blk, 0, s_in, s_lut, lane, xk);
            decode_seal_half_token<Tag::k_bv, 0>(v_blk, a_blk, 1, s_in, s_lut, lane, xv);
            store_bf16x4(k_out + dst_off, xk);
            store_bf16x4(v_out + dst_off, xv);
        }
    }
}

template <class Tag>
bool run_seal_sparse_unpack_prefill(const GqaPrefill& args, int kv_len, int gate_hs, int gate_rs,
                                    float scale_log2e, void* scratch, std::size_t scratch_bytes,
                                    hipStream_t stream) {
#if defined(SEPPIA_HIP_ENABLE_TC)
    const int n_qsa_blocks = (kv_len + args.compress_ratio - 1) / args.compress_ratio;
    constexpr int k_q_batch = 512;
    auto align256 = [](std::size_t v) noexcept { return (v + 255u) & ~std::size_t{255}; };

    const std::size_t count_b = 256u;
    const std::size_t b2s_b = align256(static_cast<std::size_t>(n_qsa_blocks) * sizeof(int32_t));
    const std::size_t remap_b =
        align256(static_cast<std::size_t>(k_q_batch) * args.top_blocks * sizeof(int32_t));
    const std::size_t kv_per_slot = std::size_t{2} * static_cast<std::size_t>(args.compress_ratio) *
                                    k_gqa_d * sizeof(uint16_t);
    const std::size_t overhead = count_b + b2s_b + remap_b + 256u;
    if (scratch_bytes <= overhead + kv_per_slot * 512u) return false;

    const std::size_t avail = scratch_bytes - overhead;
    const int max_slots = static_cast<int>(avail / (kv_per_slot + sizeof(int32_t)));
    if (max_slots < args.top_blocks) return false;

    auto* const base = static_cast<char*>(scratch);
    std::size_t off = 0;
    auto* const d_count = reinterpret_cast<uint32_t*>(base + off);
    off += count_b;
    auto* const d_b2s = reinterpret_cast<int32_t*>(base + off);
    off += b2s_b;
    auto* const d_remap = reinterpret_cast<int32_t*>(base + off);
    off += remap_b;
    auto* const d_s2b = reinterpret_cast<int32_t*>(base + off);
    off += align256(static_cast<std::size_t>(max_slots) * sizeof(int32_t));
    const std::size_t half_elems = static_cast<std::size_t>(max_slots) *
                                   static_cast<std::size_t>(args.compress_ratio) * k_gqa_d;
    auto* const d_k_bf16 = reinterpret_cast<uint16_t*>(base + off);
    auto* const d_v_bf16 = d_k_bf16 + half_elems;

    constexpr std::size_t k_smem = static_cast<std::size_t>(GqaSparseSmem<true>::k_bytes);
    set_dynamic_smem_once(gqa_prefill_sparse_tc_kernel<Tag, true>, k_smem, true);

    const int boundary = kv::seal_boundary(kv_len);
    const int gqa = args.shape.gqa();
    const int q_groups = (gqa + 7) / 8;

    for (int qb0 = 0; qb0 < args.tokens; qb0 += k_q_batch) {
        const int qb_n = std::min(k_q_batch, args.tokens - qb0);
        const int n_entries = qb_n * args.top_blocks;
        const int32_t* const sel_sub =
            args.selected_blocks + static_cast<std::size_t>(qb0) * args.top_blocks;

        HIP_CHECK(hipMemsetAsync(d_count, 0, sizeof(uint32_t), stream));
        HIP_CHECK(hipMemsetAsync(d_b2s, 0xFF,
                                   static_cast<std::size_t>(n_qsa_blocks) * sizeof(int32_t),
                                   stream));

        const unsigned rgrid = static_cast<unsigned>((n_entries + 255) / 256);
        seal_sparse_collect_kernel<<<rgrid, 256, 0, stream>>>(sel_sub, n_entries, n_qsa_blocks,
                                                              max_slots, d_b2s, d_s2b, d_count);
        HIP_CHECK(hipGetLastError());

        seal_sparse_remap_kernel<<<rgrid, 256, 0, stream>>>(sel_sub, n_entries, n_qsa_blocks,
                                                            d_b2s, d_remap);
        HIP_CHECK(hipGetLastError());

        const int u_slots = std::min(n_entries, max_slots);
        const dim3 ugrid(static_cast<unsigned>((u_slots + 3) / 4),
                         static_cast<unsigned>(k_gqa_halves));
        const dim3 sgrid(static_cast<unsigned>(qb_n), 1u, static_cast<unsigned>(q_groups));

        for (int g = 0; g < args.shape.kv_heads; ++g) {
            seal_unpack_sparse_slots_kernel<Tag><<<ugrid, k_unpack_nt, 0, stream>>>(
                args.k_cache, args.v_cache, args.aux_cache, args.k_sink, args.v_sink, args.k_win,
                args.v_win, args.shape.kv_heads, g, kv_len, boundary, args.compress_ratio,
                max_slots, d_s2b, d_count, d_k_bf16, d_v_bf16);
            HIP_CHECK(hipGetLastError());

            gqa_prefill_sparse_tc_kernel<Tag, true><<<sgrid, k_pf_nt, k_smem, stream>>>(
                static_cast<const uint16_t*>(args.q), static_cast<const uint16_t*>(args.gate),
                gate_hs, gate_rs, args.k_cache, args.v_cache, args.aux_cache, args.k_sink,
                args.v_sink, args.k_win, args.v_win, args.shape.q_heads, args.shape.kv_heads, qb0,
                args.pos0, kv_len, args.selected_blocks, args.top_blocks, args.compress_ratio,
                scale_log2e, static_cast<uint16_t*>(args.out), d_k_bf16, d_v_bf16, d_remap, g);
            HIP_CHECK(hipGetLastError());
        }
    }
    return true;
#else
    (void)args;
    (void)kv_len;
    (void)gate_hs;
    (void)gate_rs;
    (void)scale_log2e;
    (void)scratch;
    (void)scratch_bytes;
    (void)stream;
    // HIP phase 2: TC off — the sparse path runs through
    // gqa_prefill_sparse_tc_kernel (gated above); report "not handled" so the
    // caller falls through to run_gqa_prefill, which loud-fails.
    return false;
#endif
}

}  // namespace

std::size_t gqa_prefill_scratch_bytes(kv::Format format, int kv_len,
                                      const GqaShape& shape) noexcept {
    if (!kv::is_sealed(format) || kv_len <= 0 || kv_len > k_gqa_prefill_unpack_max_kv ||
        shape.kv_heads <= 0 || shape.head_dim != k_gqa_head_dim) {
        return 0;
    }
    return std::size_t{2} * static_cast<std::size_t>(kv_len) *
           static_cast<std::size_t>(shape.kv_heads) * k_gqa_head_dim * sizeof(uint16_t);
}

void gqa_prefill(const GqaPrefill& args, Stream stream) {
    if (args.tokens <= 0) return;
    validate_gqa_shape(args.shape, "gqa_prefill: invalid shape");
    SEPPIA_CHECK(args.pos0 >= 0, "gqa_prefill: negative pos0");
    SEPPIA_CHECK(args.q != nullptr && args.out != nullptr, "gqa_prefill: null q/out");
    if (kv::is_sealed(args.format)) {
        SEPPIA_CHECK(args.k_sink != nullptr && args.v_sink != nullptr && args.k_win != nullptr &&
                         args.v_win != nullptr,
                     "gqa_prefill: null seal sink/win");
    } else {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr,
                     "gqa_prefill: null kv cache");
    }

    if (args.selected_blocks != nullptr && args.top_blocks > 0) {
        SEPPIA_CHECK(args.compress_ratio > 0 &&
                         args.budget_tokens >= args.top_blocks * args.compress_ratio,
                     "gqa_prefill: invalid sparse QSA parameters");
    }
    const int kv_len = args.kv_len > 0 ? args.kv_len : (args.pos0 + args.tokens);
    SEPPIA_CHECK(kv_len >= args.pos0 + args.tokens, "gqa_prefill: kv_len < pos0 + tokens");
    if (kv::is_sealed(args.format) && kv_len > k_seal_sink + k_seal_ring) {
        SEPPIA_CHECK(args.k_cache != nullptr && args.v_cache != nullptr &&
                         args.aux_cache != nullptr,
                     "gqa_prefill: null seal cache");
    }

    const int gate_hs = args.gate_head_stride > 0 ? args.gate_head_stride : args.shape.head_dim;
    const int gate_rs =
        args.gate_row_stride > 0 ? args.gate_row_stride : args.shape.q_heads * gate_hs;
    const float attn_scale =
        args.scale > 0.0f ? args.scale : (1.0f / std::sqrt(static_cast<float>(args.shape.head_dim)));
    const float scale_log2e = attn_scale * k_log2e;

    auto s = static_cast<hipStream_t>(stream);
    if (kv::is_sealed(args.format)) {
#if defined(SEPPIA_HIP_GQA_PF_WMMA)
        // The seal-unpack route below hands a ROTATED seal-domain KV cache to
        // run_gqa_prefill<GqaFmtTag<bf16>, /*RotateQOut=*/true>; the AMD WMMA
        // dense kernel has no input-rotation branch yet (SealKV is phase 4),
        // so it would silently compute scores between mismatched domains and
        // then unrotate the output. Fail loud here to preserve the
        // no-silent-zeros/garbage guarantee (run_gqa_prefill's own seal check
        // cannot fire on this route — the tag it receives is bf16).
        SEPPIA_CHECK(false,
                     "attn::gqa_prefill: SealKV formats are pending the AMD WMMA port "
                     "(phase 4); use kv=bf16 or kv=fp8");
#endif
        const std::size_t need_bytes = gqa_prefill_scratch_bytes(args.format, kv_len, args.shape);
        void* scratch_ptr = nullptr;
        if (need_bytes > 0) {
            if (args.scratch != nullptr && args.scratch_bytes >= need_bytes) {
                scratch_ptr = args.scratch;
            } else {
                scratch_ptr = seal_unpack_scratch(need_bytes, s);
            }
        }
        if (scratch_ptr != nullptr) {
            dispatch_gqa_format(args.format, [&](auto tag) {
                if constexpr (decltype(tag)::k_is_seal) {
                    run_seal_unpack_prefill<decltype(tag)>(args, kv_len, gate_hs, gate_rs,
                                                           scale_log2e, scratch_ptr, s);
                }
            });
            return;
        }
        if (args.selected_blocks != nullptr && args.top_blocks > 0 &&
            args.pos0 >= args.budget_tokens && args.tokens >= 8) {
            void* sp_scratch = nullptr;
            std::size_t sp_bytes = 0;
            for (const std::size_t cap : {k_unpack_sparse_cap_bytes, k_unpack_default_cap_bytes}) {
                if (args.scratch != nullptr && args.scratch_bytes >= cap) {
                    sp_scratch = args.scratch;
                    sp_bytes = args.scratch_bytes;
                    break;
                }
                if ((sp_scratch = seal_unpack_scratch(cap, s)) != nullptr) {
                    sp_bytes = cap;
                    break;
                }
            }
            if (sp_scratch != nullptr) {
                bool ran = false;
                dispatch_gqa_format(args.format, [&](auto tag) {
                    if constexpr (decltype(tag)::k_is_seal) {
                        ran = run_seal_sparse_unpack_prefill<decltype(tag)>(
                            args, kv_len, gate_hs, gate_rs, scale_log2e, sp_scratch, sp_bytes, s);
                    }
                });
                if (ran) return;
            }
        }
    }
    dispatch_gqa_format(args.format, [&](auto tag) {
        run_gqa_prefill<decltype(tag)>(args, kv_len, gate_hs, gate_rs, scale_log2e, s);
    });
}

}  // namespace seppia::kernels::attn
