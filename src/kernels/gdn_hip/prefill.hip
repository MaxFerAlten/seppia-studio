#include "hip/hip_runtime.h"
#include "kernels/common_hip/mma.cuh"
#include "kernels/gdn_hip/gdn_device.cuh"

#include "core/hip/check.h"

#include <hip/hip_fp16.h>

#include <cstdint>
#include <type_traits>

namespace seppia::kernels::gdn {
namespace {

constexpr int k_head_dim = 128;
constexpr int k_chunk = 32;
constexpr int k_v_tile = 32;
constexpr int k_threads = 128;
constexpr int k_kp = k_head_dim + 8;
constexpr int k_pp = k_chunk + 8;
constexpr int k_k_exp = 14;
constexpr int k_q_exp = 17;
constexpr int k_two_stage_min_tokens = 128;

struct alignas(16) ChunkWy {
    uint16_t t_hi[k_chunk][k_chunk];
    uint16_t t_lo[k_chunk][k_chunk];
    uint16_t p_hi[k_chunk][k_chunk];
    uint16_t p_lo[k_chunk][k_chunk];
    float beta[k_chunk];
    float exp_cg[k_chunk];
    float exp_dec[k_chunk];
    float k_inv[k_chunk];
    float q_inv[k_chunk];
    float inv_st;
    float inv_sp;
    float chunk_decay;
    float pad;
};

static_assert((sizeof(ChunkWy) & 15u) == 0u);

struct alignas(16) PrefillSmem {
    uint16_t k_hi[k_chunk][k_kp];
    uint16_t k_lo[k_chunk][k_kp];
    float v[k_chunk][k_v_tile + 1];
    union {
        struct {
            float a_mat[k_chunk][k_chunk + 1];
            float p_mat[k_chunk][k_chunk + 1];
        } gram;
        struct {
            uint16_t hi[k_v_tile][k_pp];
            uint16_t lo[k_v_tile][k_pp];
        } dd;
    } g;
    float cg[k_chunk];
    float beta[k_chunk];
    float exp_cg[k_chunk];
    float exp_dec[k_chunk];
    float inv_st;
    float inv_sp;
    float inv_sdd[2];
    union {
        struct {
            uint16_t hi[k_chunk][k_kp];
            uint16_t lo[k_chunk][k_kp];
        } q;
        struct {
            float x_red[k_v_tile][k_chunk];
            float qs_red[k_v_tile][k_chunk];
            uint16_t t_hi[k_chunk][k_pp];
            uint16_t t_lo[k_chunk][k_pp];
            uint16_t p_hi[k_chunk][k_pp];
            uint16_t p_lo[k_chunk][k_pp];
        } p2;
    } u;
    // Per-warp WMMA staging (state A for site 1; yt/dt A for the epilogue):
    // row-major 16x64 split-f16 hi/lo, ~4 KB per warp (4 warps = 16 KB).
    alignas(16) uint16_t mma_hi[4][16][64];
    alignas(16) uint16_t mma_lo[4][16][64];
};

static_assert(sizeof(PrefillSmem) <= 64 * 1024);

struct alignas(16) PrepWySmem {
    uint16_t k_hi[k_chunk][k_kp];
    uint16_t k_lo[k_chunk][k_kp];
    uint16_t q_hi[k_chunk][k_kp];
    uint16_t q_lo[k_chunk][k_kp];
    float raw_kk[k_chunk][k_chunk + 1];
    float raw_qk[k_chunk][k_chunk + 1];
    float k_inv[k_chunk];
    float q_inv[k_chunk];
};

static_assert(sizeof(PrepWySmem) <= 48 * 1024);

struct alignas(16) ScanWySmem {
    uint16_t k_hi[k_chunk][k_kp];
    uint16_t k_lo[k_chunk][k_kp];
    __hip_bfloat16 v[k_chunk][k_v_tile + 1];
    uint16_t dd_hi[k_v_tile][k_pp];
    uint16_t dd_lo[k_v_tile][k_pp];
    float beta[k_chunk];
    float exp_cg[k_chunk];
    float exp_dec[k_chunk];
    float k_inv[k_chunk];
    float q_inv[k_chunk];
    float inv_st;
    float inv_sp;
    float chunk_decay;
    float inv_sdd[2];
    alignas(16) union {
        struct {
            uint16_t hi[k_chunk][k_kp];
            uint16_t lo[k_chunk][k_kp];
        } q;
        struct {
            float x_red[k_v_tile][k_chunk];
            float qs_red[k_v_tile][k_chunk];
            uint16_t t_hi[k_chunk][k_pp];
            uint16_t t_lo[k_chunk][k_pp];
            uint16_t p_hi[k_chunk][k_pp];
            uint16_t p_lo[k_chunk][k_pp];
        } p2;
    } u;
    // Per-warp WMMA staging (state A for site 1; yt/dt A for the epilogue).
    alignas(16) uint16_t mma_hi[4][16][64];
    alignas(16) uint16_t mma_lo[4][16][64];
};

static_assert(sizeof(ScanWySmem) <= 64 * 1024);

// HIP phase 2: TC off — the entire chunked-prefill pipeline below was hipified
// from CUDA/PTX tensor-core code (mma.sync m16n8k16 f16, ldmatrix/ldmatrix.trans).
// The AMD wave32 WMMA restatement of those helpers/wrappers now lives in the
// BEGIN/END_GDN_WMMA_LAYER block right below; the per-site call sites inside
// the kernels still use the CUDA m16n8k16 spellings (2-arg ldmatrix_x4, the
// 7-arg mma3_f16) and must be migrated onto the AMD layer before this section
// compiles. The whole section, from the scalar helpers through
// dispatch_prefill_kernel, stays behind SEPPIA_HIP_ENABLE_TC;
// launch_prefill loud-fails for head_dim==128 otherwise, while the head_dim!=128
// recurrent fallback is TC-free and stays live.
#if defined(SEPPIA_HIP_ENABLE_TC)

// ---- BEGIN_GDN_WMMA_LAYER -------------------------------------------------
// Portable scalar helpers (the reference used CUDA-only intrinsics: __float_as_uint
// / __uint_as_float have no HIP equivalent, so use __builtin_bit_cast — the
// bit-preserving spelling also used by common_hip/mma.cuh. __floats2half2_rn /
// __half22float2 exist in hip_fp16.h).
__device__ __forceinline__ int fp16_scale_exp(float amax) {
    if (!(amax > 1e-30f)) return 0;
    const int e = static_cast<int>((__builtin_bit_cast(uint32_t, amax) >> 23) & 0xFFu) - 127;
    return max(-110, min(110, 14 - e));
}

__device__ __forceinline__ float pow2_f32(int e) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(e + 127) << 23);
}

__device__ __forceinline__ void split_f16x2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    const float2 r = __half22float2(h);
    const __half2 l = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}

// AMD wave32 WMMA restatement of the CUDA m16n8k16 layer used by the hipified
// body below (kernels/gdn/prefill.cu). common_hip/mma.cuh provides a 16x16x16
// f16 WMMA: one wave32 op, fv8 (8 f32/lane) accumulator, A operand a row-major
// A[i][k] tile, B operand stored TRANSPOSED Bt[j][k] = B[k][j]; each lane loads
// 16 contiguous halves from row (lane & 15), lanes 16..31 duplicating rows
// 0..15 (part of the oracle-verified layout — do not "optimize" it away).
// There is no ldmatrix/movmatrix on AMD. For sites 1/2/3 the mma B operand is
// the *transpose* of the source (K^T, Q^T, T^T, P^T), so Bt == the existing
// row-major buffer (k_hi / t_hi / p_hi) and a plain row load (ldmatrix_x4) is
// correct. Site 4 (update_state_tile) is the exception: there upd = dd @ K with
// the mma B operand K itself (not K^T), so Bt = K^T = k_hi^T — a gathered
// column load (ldmatrix_x4_trans), used there only.
//
// Migration map (the per-site phase rewrites call sites; the CUDA spellings
// still present in the body are the template, not live code):
//   mma_m16n8k16_f16(c[4], a[4], b0, b1) -> mma_f16_16x16x16(c_fv8, a, b)
//       (an m16n8k16 *pair* collapses into one 16x16x16 op / one fv8 tile)
//   mma3_f16(c[4], ah[4], al[4], bh0,bh1, bl0,bl1)
//                                        -> mma3_f16(c_fv8, ah, al, bh, bl)
//   ldmatrix_x4(r[4], &tile[ld_row][ld_col])
//                                        -> ldmatrix_x4(tile, stride, lane)
//   register A, CUDA m16n8 tile           -> stage_reg_tile_a<NB>(...)
//   accumulator A, AMD fv8 layout         -> stage_acc_fv8<NB>(...)
//
// This block is extracted verbatim by the groundwork scratch-TU compile check
// (hipcc --offload-arch=gfx1100); keep the BEGIN/END markers.

// Single f16 WMMA op: c += a @ b (16x16x16). Replaces the CUDA m16n8k16 op; the
// accumulator is the 8-float fv8 tile, not a float[4].
__device__ __forceinline__ void mma_f16_16x16x16(fv8& c, hv16 a, hv16 b) {
    c = wmma_f16_16x16x16(a, b, c);
}

// 3-pass split-FP16 (al*bh + ah*bl + ah*bh) emulates a 22-bit mantissa on the
// f16 WMMA; same accumulation order (lowest terms first) as the CUDA original.
__device__ __forceinline__ void mma3_f16(fv8& c, hv16 ah, hv16 al, hv16 bh, hv16 bl) {
    c = wmma_f16_16x16x16(al, bh, c);
    c = wmma_f16_16x16x16(ah, bl, c);
    c = wmma_f16_16x16x16(ah, bh, c);
}

// A operand, or a B operand whose source is already Bt[j][k]: lane L reads row
// (L & 15) of a row-major 16x16 tile. `tile` points at column 0 of the k/n
// block; rows are `stride` halves apart. Requires `tile` 16B-aligned and
// `stride % 8 == 0`, so every row start is 16B-aligned (wmma_ld_hv16 loads
// 32 bytes as two uint4).
__device__ __forceinline__ hv16 ldmatrix_x4(const uint16_t* tile, int stride, int lane) {
    return wmma_ld_hv16(reinterpret_cast<const _Float16*>(tile + (lane & 15) * stride));
}

// Drain the LDS/gmem counters and wave-barrier so fragment loads after a staging
// spill see every lane's ds_store. ds_store and flat_load sit on different
// counters, so a bare s_barrier orders neither (cf. the sparse boundary in
// attn_hip/gqa_prefill.hip).
__device__ __forceinline__ void lds_stage_fence() {
    __builtin_amdgcn_s_waitcnt(0);
    __syncwarp();
}

// Gathered column load (B operand whose Bt is the TRANSPOSE of the source): lane
// L assembles column (L & 15) of a row-major 16x16 source block with 16 manual
// LDS reads into Bt[L][0..15]. Needed ONLY by site 4 (update_state_tile): there
// the mma B operand is K itself (Bt = k_hi^T). `tile` = &k_hi[16*kk][k0+16*np],
// `stride` = k_kp. No extra LDS; mirrors the CUDA ldmatrix.trans semantics.
typedef unsigned short uv16 __attribute__((ext_vector_type(16)));  // f16 bits
__device__ __forceinline__ hv16 ldmatrix_x4_trans(const uint16_t* tile, int stride, int lane) {
    uv16 bits;
    const int j = lane & 15;
#pragma unroll
    for (int k = 0; k < 16; ++k) bits[k] = tile[k * stride + j];
    return __builtin_bit_cast(hv16, bits);
}

// F1 staging (register-A, CUDA m16n8 layout): spill a per-lane 16x(NB*8) tile
// held as `s[NB][4]` — s[j][0..3] = (row gid or gid+8, columns 8*j + 2*tig +
// {0,1}), gid = lane>>2, tig = lane&3 (the layout load_state_tile / yt use) —
// into a row-major 16x(NB*8) LDS tile as split f16 hi/lo, scaled by `scale`.
// NB=8 -> 16x64 (state), NB=4 -> 16x32 (yt). Read back as an A operand with
// ldmatrix_x4 (lane L reads row L&15). `hi`/`lo` are this wave's [16][Stride]
// region (Stride % 8 == 0, alignas(16)); `lane` is wave32. Whole wave; ends
// with the store->load fence.
template <int NB, int Stride>
__device__ __forceinline__ void stage_reg_tile_a(const float (&s)[NB][4], float scale,
                                                 uint16_t (&hi)[16][Stride],
                                                 uint16_t (&lo)[16][Stride], int lane) {
    static_assert(NB == 4 || NB == 8, "stage_reg_tile_a: NB must be 4 or 8");
    const int gid = lane >> 2;
    const int tig = lane & 3;
#pragma unroll
    for (int j = 0; j < NB; ++j) {
        const int col = 8 * j + 2 * tig;
        uint32_t h0, l0, h1, l1;
        split_f16x2(s[j][0] * scale, s[j][1] * scale, h0, l0);
        split_f16x2(s[j][2] * scale, s[j][3] * scale, h1, l1);
        *reinterpret_cast<uint32_t*>(&hi[gid][col]) = h0;
        *reinterpret_cast<uint32_t*>(&lo[gid][col]) = l0;
        *reinterpret_cast<uint32_t*>(&hi[gid + 8][col]) = h1;
        *reinterpret_cast<uint32_t*>(&lo[gid + 8][col]) = l1;
    }
    lds_stage_fence();
}

// F1 staging (accumulator-A, AMD fv8 layout): spill NB accumulator tiles c[np]
// — element (row, col) = (2*r + (lane>>4), 16*np + (lane&15)), r in 0..7 — into
// a row-major 16x(NB*16) LDS tile as split f16 hi/lo, scaled by `scale`. Used to
// re-stage a prod result (dt, NB=2) before the next prod; a fv8-native state
// tile is the same shape (NB=4). Same fence contract as stage_reg_tile_a.
template <int NB, int Stride>
__device__ __forceinline__ void stage_acc_fv8(const fv8 (&c)[NB], float scale,
                                              uint16_t (&hi)[16][Stride],
                                              uint16_t (&lo)[16][Stride], int lane) {
    const int hi_row = lane >> 4;
    const int col = lane & 15;
#pragma unroll
    for (int np = 0; np < NB; ++np) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = 2 * r + hi_row;
            const int gcol = 16 * np + col;
            const float x = c[np][r] * scale;
            const __half h = __float2half_rn(x);
            hi[row][gcol] = __half_as_ushort(h);
            lo[row][gcol] = __half_as_ushort(__float2half_rn(x - __half2float(h)));
        }
    }
    lds_stage_fence();
}
// ---- END_GDN_WMMA_LAYER ---------------------------------------------------

// (load_state_pair / store_state_pair removed: the fv8 state tile is loaded and
// stored scalar per element below.)

__device__ __forceinline__ void split_store8(uint16_t* hi, uint16_t* lo, uint4 u, float scale) {
    uint32_t h0, l0, h1, l1, h2, l2, h3, l3;
    split_f16x2(bf16_lo_to_f32(u.x) * scale, bf16_hi_to_f32(u.x) * scale, h0, l0);
    split_f16x2(bf16_lo_to_f32(u.y) * scale, bf16_hi_to_f32(u.y) * scale, h1, l1);
    split_f16x2(bf16_lo_to_f32(u.z) * scale, bf16_hi_to_f32(u.z) * scale, h2, l2);
    split_f16x2(bf16_lo_to_f32(u.w) * scale, bf16_hi_to_f32(u.w) * scale, h3, l3);
    *reinterpret_cast<uint4*>(hi) = make_uint4(h0, h1, h2, h3);
    *reinterpret_cast<uint4*>(lo) = make_uint4(l0, l1, l2, l3);
}

__device__ __forceinline__ void split_store4(uint16_t* hi, uint16_t* lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    split_f16x2(v.x * scale, v.y * scale, h0, l0);
    split_f16x2(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}

__device__ __forceinline__ void load_norm_split_chunk(uint16_t (&dst_hi)[k_chunk][k_kp],
                                                      uint16_t (&dst_lo)[k_chunk][k_kp],
                                                      const __hip_bfloat16* __restrict__ src,
                                                      int stride, int hk, int chunk_start,
                                                      int valid, float eps, float extra_scale,
                                                      int hw, int hl, float* inv_out = nullptr) {
    const uint2 zero2 = make_uint2(0u, 0u);
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        const int r = hw + rep * 8;
        if (r < valid) {
            const __hip_bfloat16* row = src + static_cast<std::size_t>(chunk_start + r) * stride +
                                       static_cast<std::size_t>(hk) * k_head_dim;
            const float4 v0 = load_bf16x4(row + hl * 4);
            const float4 v1 = load_bf16x4(row + 64 + hl * 4);
            const float ss = half_warp_reduce_sum(dot4(v0, v0) + dot4(v1, v1));
            const float inv = rsqrtf(ss + eps) * extra_scale;
            if (inv_out && hl == 0) inv_out[r] = inv;
            split_store4(&dst_hi[r][hl * 4], &dst_lo[r][hl * 4], v0, inv);
            split_store4(&dst_hi[r][64 + hl * 4], &dst_lo[r][64 + hl * 4], v1, inv);
        } else {
            if (inv_out && hl == 0) inv_out[r] = 0.0f;
            *reinterpret_cast<uint2*>(&dst_hi[r][hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_lo[r][hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_hi[r][64 + hl * 4]) = zero2;
            *reinterpret_cast<uint2*>(&dst_lo[r][64 + hl * 4]) = zero2;
        }
    }
}

__device__ __forceinline__ void load_split_chunk_prescaled(
    uint16_t (&dst_hi)[k_chunk][k_kp], uint16_t (&dst_lo)[k_chunk][k_kp],
    const __hip_bfloat16* __restrict__ src, int stride, int hk, int chunk_start, int valid,
    const float (&inv_arr)[k_chunk], int hw, int hl) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u) &&
                           ((stride & 7) == 0);
#pragma unroll
    for (int rep = 0; rep < 4; ++rep) {
        const int r = hw + rep * 8;
        if (r < valid) {
            const __hip_bfloat16* row = src + static_cast<std::size_t>(chunk_start + r) * stride +
                                       static_cast<std::size_t>(hk) * k_head_dim + hl * 8;
            uint4 u;
            if (aligned16) {
                u = *reinterpret_cast<const uint4*>(row);
            } else {
                const uint2 u0 = *reinterpret_cast<const uint2*>(row);
                const uint2 u1 = *reinterpret_cast<const uint2*>(row + 4);
                u = make_uint4(u0.x, u0.y, u1.x, u1.y);
            }
            split_store8(&dst_hi[r][hl * 8], &dst_lo[r][hl * 8], u, inv_arr[r]);
        } else {
            *reinterpret_cast<uint4*>(&dst_hi[r][hl * 8]) = zero4;
            *reinterpret_cast<uint4*>(&dst_lo[r][hl * 8]) = zero4;
        }
    }
}

// ---- BEGIN_GDN_SITE3_PROD -------------------------------------------------
// Site 3: dt = yt @ T^T (lower-triangular), intra = dt @ P^T. A is a PRE-STAGED
// row-major 16x32 LDS tile (stage_reg_tile_a<4> for yt, stage_acc_fv8<2> for the
// re-staged dt); B is t_hi/p_hi, which is already Bt (plain ldmatrix_x4). K=32 =
// 2 blocks; N=32 = two 16-wide fv8 halves c[0] (cols 0..15) / c[1] (16..31); the
// np >= kk range preserves the block-triangular structure (correctness).
template <int Stride>
__device__ __forceinline__ void prod_reg16x32_tril(const uint16_t (&ahi)[16][Stride],
                                                   const uint16_t (&alo)[16][Stride],
                                                   const uint16_t (&bh_m)[k_chunk][k_pp],
                                                   const uint16_t (&bl_m)[k_chunk][k_pp], int lane,
                                                   fv8 (&c)[2]) {
    c[0] = wmma_fv8_zero();
    c[1] = wmma_fv8_zero();
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        const hv16 ah = ldmatrix_x4(&ahi[0][16 * kk], Stride, lane);
        const hv16 al = ldmatrix_x4(&alo[0][16 * kk], Stride, lane);
#pragma unroll
        for (int np = kk; np < 2; ++np) {
            const hv16 bh = ldmatrix_x4(&bh_m[16 * np][16 * kk], k_pp, lane);
            const hv16 bl = ldmatrix_x4(&bl_m[16 * np][16 * kk], k_pp, lane);
            mma3_f16(c[np], ah, al, bh, bl);
        }
    }
}
// ---- END_GDN_SITE3_PROD ---------------------------------------------------

template <class StateT>
__device__ __forceinline__ void load_state_tile(const StateT* state_in,
                                                std::size_t state_head_off, int j0, int v0, int k0,
                                                int lane, fv8 (&s)[4]) {
    const int hi_row = lane >> 4;
    const int col0 = lane & 15;
#pragma unroll
    for (int np = 0; np < 4; ++np) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = 2 * r + hi_row;
            if (state_in) {
                const std::size_t idx =
                    state_head_off + static_cast<std::size_t>(j0 + v0 + row) * k_head_dim + k0 +
                    16 * np + col0;
                if constexpr (std::is_same_v<StateT, __half>) {
                    s[np][r] = __half2float(state_in[idx]);
                } else {
                    s[np][r] = state_in[idx];
                }
            } else {
                s[np][r] = 0.0f;
            }
        }
    }
}

template <class StateT>
__device__ __forceinline__ void store_state_tile(StateT* state_out, std::size_t state_head_off,
                                                 int j0, int v0, int k0, int lane,
                                                 const fv8 (&s)[4]) {
    if (!state_out) return;
    const int hi_row = lane >> 4;
    const int col0 = lane & 15;
#pragma unroll
    for (int np = 0; np < 4; ++np) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = 2 * r + hi_row;
            const std::size_t idx = state_head_off +
                                    static_cast<std::size_t>(j0 + v0 + row) * k_head_dim + k0 +
                                    16 * np + col0;
            if constexpr (std::is_same_v<StateT, __half>) {
                state_out[idx] = __float2half_rn(s[np][r]);
            } else {
                state_out[idx] = s[np][r];
            }
        }
    }
}

template <int Stride>
__device__ __forceinline__ float split_store_col32(const float (&v)[k_chunk],
                                                   const float (&m4)[4],
                                                   uint16_t (&hi_dst)[k_chunk][Stride],
                                                   uint16_t (&lo_dst)[k_chunk][Stride], int lane) {
    const int e =
        fp16_scale_exp(warp_reduce_max(fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]))));
    const float sc = pow2_f32(e);
#pragma unroll
    for (int t = 0; t < k_chunk; ++t) {
        const float x = v[t] * sc;
        const __half hi = __float2half_rn(x);
        hi_dst[t][lane] = __half_as_ushort(hi);
        lo_dst[t][lane] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    return pow2_f32(-e);
}

template <int Stride>
__device__ __forceinline__ void mma_state_kq(
    const fv8 (&s)[4], const uint16_t (&k_hi)[k_chunk][k_kp],
    const uint16_t (&k_lo)[k_chunk][k_kp], const uint16_t (&q_hi)[k_chunk][k_kp],
    const uint16_t (&q_lo)[k_chunk][k_kp], int k0, uint16_t (&shi)[16][Stride],
    uint16_t (&slo)[16][Stride], int lane, fv8 (&xt)[2], fv8 (&qs)[2]) {
    // A = state (fv8[4], 16x64). Scale it once into row-major f16 hi/lo LDS, then
    // run K=64 = 4 blocks x N=32 = 2 blocks of the 16x16 WMMA.
    float ms = 0.0f;
#pragma unroll
    for (int np = 0; np < 4; ++np)
#pragma unroll
        for (int r = 0; r < 8; ++r) ms = fmaxf(ms, fabsf(s[np][r]));
    const int es = fp16_scale_exp(warp_reduce_max(ms));
    stage_acc_fv8<4>(s, pow2_f32(es), shi, slo, lane);
    xt[0] = wmma_fv8_zero();
    xt[1] = wmma_fv8_zero();
    qs[0] = wmma_fv8_zero();
    qs[1] = wmma_fv8_zero();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const hv16 ah = ldmatrix_x4(&shi[0][16 * kk], Stride, lane);
        const hv16 al = ldmatrix_x4(&slo[0][16 * kk], Stride, lane);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            hv16 bh = ldmatrix_x4(&k_hi[16 * np][k0 + 16 * kk], k_kp, lane);
            hv16 bl = ldmatrix_x4(&k_lo[16 * np][k0 + 16 * kk], k_kp, lane);
            mma3_f16(xt[np], ah, al, bh, bl);
            bh = ldmatrix_x4(&q_hi[16 * np][k0 + 16 * kk], k_kp, lane);
            bl = ldmatrix_x4(&q_lo[16 * np][k0 + 16 * kk], k_kp, lane);
            mma3_f16(qs[np], ah, al, bh, bl);
        }
    }
    const float descale_x = pow2_f32(-(k_k_exp + es));
    const float descale_q = pow2_f32(-(k_q_exp + es));
#pragma unroll
    for (int np = 0; np < 2; ++np)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            xt[np][r] *= descale_x;
            qs[np][r] *= descale_q;
        }
}

template <class SmemVT>
__device__ __forceinline__ float smem_v_to_f32(SmemVT val) {
    if constexpr (std::is_same_v<SmemVT, __hip_bfloat16>) return __bfloat162float(val);
    else return val;
}

template <class OutT, class SmemVT>
__device__ __forceinline__ void emit_chunk_outputs(
    int valid, int chunk_start, int h, int v_heads, int j0, int v0, int lane,
    const fv8 (&xt)[2], fv8 (&qs)[2], const float (&x_red)[k_v_tile][k_chunk],
    const float (&qs_red)[k_v_tile][k_chunk], const SmemVT (&v)[k_chunk][k_v_tile + 1],
    const float (&beta)[k_chunk], const float (&exp_cg)[k_chunk],
    const float (&exp_dec)[k_chunk], const uint16_t (&t_hi)[k_chunk][k_pp],
    const uint16_t (&t_lo)[k_chunk][k_pp], const uint16_t (&p_hi)[k_chunk][k_pp],
    const uint16_t (&p_lo)[k_chunk][k_pp], float inv_st, float inv_sp, OutT* __restrict__ out,
    uint16_t (&dd_hi)[k_v_tile][k_pp], uint16_t (&dd_lo)[k_v_tile][k_pp], float& inv_sdd,
    uint16_t (&stage_hi)[16][64], uint16_t (&stage_lo)[16][64]) {
    // yt = beta * (v - exp_cg*(xt + x_red)), in the AMD accumulator layout
    // (row = value = acc_m, col = token = 16*np + acc_n). Same for qs += qs_red.
    fv8 yt[2];
    float my = 0.0f;
#pragma unroll
    for (int np = 0; np < 2; ++np) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = wmma_acc_m(r, lane);
            const int col = 16 * np + wmma_acc_n(r, lane);
            const float x = xt[np][r] + x_red[v0 + row][col];
            qs[np][r] += qs_red[v0 + row][col];
            const float y = beta[col] * fmaf(-exp_cg[col], x, smem_v_to_f32(v[col][v0 + row]));
            yt[np][r] = y;
            my = fmaxf(my, fabsf(y));
        }
    }

    const int ey = fp16_scale_exp(warp_reduce_max(my));
    stage_acc_fv8<2>(yt, pow2_f32(ey), stage_hi, stage_lo, lane);
    fv8 dt[2];
    prod_reg16x32_tril(stage_hi, stage_lo, t_hi, t_lo, lane, dt);
    lds_stage_fence();  // prod reads done before re-staging dt over the same scratch
    const float s_yt = pow2_f32(-ey) * inv_st;
    float md = 0.0f;
#pragma unroll
    for (int np = 0; np < 2; ++np)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            dt[np][r] *= s_yt;
            md = fmaxf(md, fabsf(dt[np][r]));
        }

    const int ed = fp16_scale_exp(warp_reduce_max(md));
    stage_acc_fv8<2>(dt, pow2_f32(ed), stage_hi, stage_lo, lane);
    fv8 intra[2];
    prod_reg16x32_tril(stage_hi, stage_lo, p_hi, p_lo, lane, intra);
    const float s_dp = pow2_f32(-ed) * inv_sp;

    fv8 dd[2];
    float mdd = 0.0f;
#pragma unroll
    for (int np = 0; np < 2; ++np) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = wmma_acc_m(r, lane);
            const int col = 16 * np + wmma_acc_n(r, lane);
            if (col < valid) {
                const std::size_t base =
                    (static_cast<std::size_t>(chunk_start + col) * v_heads + h) * k_head_dim +
                    j0 + v0 + row;
                detail::store_out<OutT>(out + base,
                                        fmaf(intra[np][r], s_dp, exp_cg[col] * qs[np][r]));
            }
            const float d = dt[np][r] * exp_dec[col];
            dd[np][r] = d;
            mdd = fmaxf(mdd, fabsf(d));
        }
    }

    const int edd = fp16_scale_exp(warp_reduce_max(mdd));
    const float s_dd = pow2_f32(edd);
    if (lane == 0) inv_sdd = pow2_f32(-edd);
#pragma unroll
    for (int np = 0; np < 2; ++np) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = wmma_acc_m(r, lane);
            const int col = 16 * np + wmma_acc_n(r, lane);
            const float x = dd[np][r] * s_dd;
            const __half hi = __float2half_rn(x);
            dd_hi[v0 + row][col] = __half_as_ushort(hi);
            dd_lo[v0 + row][col] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
        }
    }
}

__device__ __forceinline__ void update_state_tile(
    const uint16_t (&dd_hi)[k_v_tile][k_pp], const uint16_t (&dd_lo)[k_v_tile][k_pp],
    const uint16_t (&k_hi)[k_chunk][k_kp], const uint16_t (&k_lo)[k_chunk][k_kp], int v0, int k0,
    int lane, float inv_sdd, float chunk_decay, fv8 (&s)[4]) {
    // upd = dd @ K (K row-major [token][dim]): A = dd (row-major [value][token],
    // stride k_pp), B = K^T = k_hi^T gathered (ldmatrix_x4_trans, stride k_kp).
    // K = 32 = 2 blocks, N = 64 = 4.
    fv8 upd[4];
#pragma unroll
    for (int np = 0; np < 4; ++np) upd[np] = wmma_fv8_zero();
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        const hv16 ah = ldmatrix_x4(&dd_hi[v0][16 * kk], k_pp, lane);
        const hv16 al = ldmatrix_x4(&dd_lo[v0][16 * kk], k_pp, lane);
#pragma unroll
        for (int np = 0; np < 4; ++np) {
            // Site 4 is the only non-plain B: gather k_hi^T (see the layer note).
            const hv16 bh = ldmatrix_x4_trans(&k_hi[16 * kk][k0 + 16 * np], k_kp, lane);
            const hv16 bl = ldmatrix_x4_trans(&k_lo[16 * kk][k0 + 16 * np], k_kp, lane);
            mma3_f16(upd[np], ah, al, bh, bl);
        }
    }
    const float s_upd = inv_sdd * pow2_f32(-k_k_exp);
#pragma unroll
    for (int np = 0; np < 4; ++np)
#pragma unroll
        for (int r = 0; r < 8; ++r)
            s[np][r] = fmaf(upd[np][r], s_upd, s[np][r] * chunk_decay);
}

template <bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 2)
prefill_prep_wy_kernel(const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ k,
                       int q_stride, int k_stride, const float* __restrict__ g,
                       const float* __restrict__ beta, ChunkWy* __restrict__ wy_buf, int k_heads,
                       int v_heads, int v_per_k, int tokens, int num_chunks, float eps) {
    const int hk = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y);
    const int chunk_start = c * k_chunk;
    const int rem = tokens - chunk_start;
    const int valid = rem < k_chunk ? rem : k_chunk;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    __shared__ PrepWySmem smem;

    load_norm_split_chunk(smem.k_hi, smem.k_lo, k, k_stride, hk, chunk_start, valid, eps,
                          pow2_f32(k_k_exp), hw, hl, smem.k_inv);
    load_norm_split_chunk(smem.q_hi, smem.q_lo, q, q_stride, hk, chunk_start, valid, eps,
                          inv_sqrt_d * pow2_f32(k_q_exp), hw, hl, smem.q_inv);
    __syncthreads();

    {
        const int pr = wid >> 1;
        const int mt = wid & 1;
        const uint16_t (&ah_m)[k_chunk][k_kp] = pr ? smem.q_hi : smem.k_hi;
        const uint16_t (&al_m)[k_chunk][k_kp] = pr ? smem.q_lo : smem.k_lo;
        const float descale = pr ? pow2_f32(-(k_q_exp + k_k_exp)) : pow2_f32(-2 * k_k_exp);
        const int np_end = mt + 1;
        // Site 2: raw_kk = K@K^T (pr==0), raw_qk = Q@K^T (pr==1). A = ah_m
        // (row-major), Bt = k_hi (the same buffer — plain ldmatrix_x4). One fv8
        // per np collapses the CUDA n8 pair; the epilogue reads the AMD
        // accumulator map (row=acc_m, col=acc_n), not the CUDA gid/tig indices.
        for (int np = 0; np < np_end; ++np) {
            fv8 c = wmma_fv8_zero();
#pragma unroll
            for (int kk = 0; kk < k_head_dim / 16; ++kk) {
                const hv16 ah = ldmatrix_x4(&ah_m[16 * mt][16 * kk], k_kp, lane);
                const hv16 al = ldmatrix_x4(&al_m[16 * mt][16 * kk], k_kp, lane);
                const hv16 bh = ldmatrix_x4(&smem.k_hi[16 * np][16 * kk], k_kp, lane);
                const hv16 bl = ldmatrix_x4(&smem.k_lo[16 * np][16 * kk], k_kp, lane);
                mma3_f16(c, ah, al, bh, bl);
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int t = 16 * mt + wmma_acc_m(r, lane);
                const int i = 16 * np + wmma_acc_n(r, lane);
                if (pr == 0) {
                    if (i < t) smem.raw_kk[t][i] = c[r] * descale;
                } else if (i <= t) {
                    smem.raw_qk[t][i] = c[r] * descale;
                }
            }
        }
    }
    __syncthreads();

    const int hp = wid >> 1;
    const int is_p = wid & 1;
    for (int pk = 0; pk < v_per_k; pk += 2) {
        if (pk + hp >= v_per_k) break;
        const int h = k_tiled_heads ? ((pk + hp) * k_heads + hk) : (hk * v_per_k + pk + hp);
        const std::size_t gh = static_cast<std::size_t>(chunk_start + lane) * v_heads + h;
        const float g_val = lane < valid ? g[gh] : 0.0f;
        const float b_val = lane < valid ? beta[gh] : 0.0f;
        float cg = g_val;
#pragma unroll
        for (int off = 1; off < k_chunk; off <<= 1) {
            const float prev = __shfl_up_sync(0xFFFFFFFFull, cg, off);
            if (lane >= off) cg += prev;
        }
        const float g_end = __shfl_sync(0xFFFFFFFFull, cg, valid - 1);
        ChunkWy& dst = wy_buf[static_cast<std::size_t>(h) * num_chunks + c];

        if (is_p == 0) {
            dst.beta[lane] = b_val;
            dst.exp_cg[lane] = expf(cg);
            dst.exp_dec[lane] = lane < valid ? expf(g_end - cg) : 0.0f;
            dst.k_inv[lane] = smem.k_inv[lane];
            dst.q_inv[lane] = smem.q_inv[lane];

            float tv[k_chunk];
            tv[0] = lane == 0 ? 1.0f : 0.0f;
#pragma unroll
            for (int t = 1; t < k_chunk; ++t) {
                const float cg_t = __shfl_sync(0xFFFFFFFFull, cg, t);
                const float b_t = __shfl_sync(0xFFFFFFFFull, b_val, t);
                const float a_lane =
                    lane < t ? (b_t * expf(cg_t - cg) * smem.raw_kk[t][lane]) : 0.0f;
                float acc = 0.0f;
#pragma unroll
                for (int j = 0; j < t; ++j) {
                    acc = fmaf(-__shfl_sync(0xFFFFFFFFull, a_lane, j), tv[j], acc);
                }
                tv[t] = lane < t ? acc : (lane == t ? 1.0f : 0.0f);
            }
            float mt4[4] = {};
#pragma unroll
            for (int t = 0; t < k_chunk; ++t) {
                mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
            }
            const float inv_st = split_store_col32(tv, mt4, dst.t_hi, dst.t_lo, lane);
            if (lane == 0) {
                dst.inv_st = inv_st;
                dst.chunk_decay = expf(g_end);
            }
        } else {
            float pv[k_chunk];
            float mp4[4] = {};
#pragma unroll
            for (int t = 0; t < k_chunk; ++t) {
                const float cg_t = __shfl_sync(0xFFFFFFFFull, cg, t);
                const float val = lane <= t ? (expf(cg_t - cg) * smem.raw_qk[t][lane]) : 0.0f;
                pv[t] = val;
                mp4[t & 3] = fmaxf(mp4[t & 3], fabsf(val));
            }
            const float inv_sp = split_store_col32(pv, mp4, dst.p_hi, dst.p_lo, lane);
            if (lane == 0) dst.inv_sp = inv_sp;
        }
    }
}

template <class StateT, class OutT, bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 2)
prefill_scan_wy_kernel(const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ k,
                       const __hip_bfloat16* __restrict__ v, int q_stride, int k_stride,
                       int v_stride, const ChunkWy* __restrict__ wy_buf, const StateT* state_in,
                       StateT* state_out, OutT* __restrict__ out, int k_heads, int v_heads,
                       int v_per_k, int tokens, int num_chunks, float eps) {
    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int j0 = static_cast<int>(blockIdx.y) * k_v_tile;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int w_v = wid >> 1;
    const int w_k = wid & 1;
    const int v0 = w_v * 16;
    const int k0 = w_k * 64;
    (void)eps;
    const std::size_t state_head_off =
        static_cast<std::size_t>(h) * k_head_dim * k_head_dim;

    fv8 s[4];
    load_state_tile(state_in, state_head_off, j0, v0, k0, lane, s);

    __shared__ ScanWySmem smem;

    const int cp_r = tid >> 2;
    const int cp_c = (tid & 3) * 8;
    // HIP: __float2bfloat16_rn absent; __float2bfloat16 is RN.
    const __hip_bfloat16 zero_bf = __float2bfloat16(0.0f);

    for (int c = 0; c < num_chunks; ++c) {
        const int chunk_start = c * k_chunk;
        const int rem = tokens - chunk_start;
        const int valid = rem < k_chunk ? rem : k_chunk;
        const ChunkWy& wy = wy_buf[static_cast<std::size_t>(h) * num_chunks + c];

        if (tid < k_chunk) {
            smem.beta[tid] = wy.beta[tid];
            smem.exp_cg[tid] = wy.exp_cg[tid];
            smem.exp_dec[tid] = wy.exp_dec[tid];
            smem.k_inv[tid] = wy.k_inv[tid];
            smem.q_inv[tid] = wy.q_inv[tid];
        }
        if (tid == 0) {
            smem.inv_st = wy.inv_st;
            smem.inv_sp = wy.inv_sp;
            smem.chunk_decay = wy.chunk_decay;
        }
        __syncthreads();

        load_split_chunk_prescaled(smem.k_hi, smem.k_lo, k, k_stride, hk, chunk_start, valid,
                                   smem.k_inv, hw, hl);
        load_split_chunk_prescaled(smem.u.q.hi, smem.u.q.lo, q, q_stride, hk, chunk_start, valid,
                                   smem.q_inv, hw, hl);

#pragma unroll
        for (int rep = 0; rep < 8; ++rep) {
            const int idx = tid + rep * k_threads;
            const int vr = idx >> 5;
            const int vc = idx & 31;
            smem.v[vr][vc] =
                vr < valid ? v[static_cast<std::size_t>(chunk_start + vr) * v_stride +
                               static_cast<std::size_t>(h) * k_head_dim + j0 + vc]
                           : zero_bf;
        }
        __syncthreads();

        fv8 xt[2];
        fv8 qs[2];
        mma_state_kq(s, smem.k_hi, smem.k_lo, smem.u.q.hi, smem.u.q.lo, k0, smem.mma_hi[wid],
                     smem.mma_lo[wid], lane, xt, qs);
        __syncthreads();

        *reinterpret_cast<uint4*>(&smem.u.p2.t_hi[cp_r][cp_c]) =
            *reinterpret_cast<const uint4*>(&wy.t_hi[cp_r][cp_c]);
        *reinterpret_cast<uint4*>(&smem.u.p2.t_lo[cp_r][cp_c]) =
            *reinterpret_cast<const uint4*>(&wy.t_lo[cp_r][cp_c]);
        *reinterpret_cast<uint4*>(&smem.u.p2.p_hi[cp_r][cp_c]) =
            *reinterpret_cast<const uint4*>(&wy.p_hi[cp_r][cp_c]);
        *reinterpret_cast<uint4*>(&smem.u.p2.p_lo[cp_r][cp_c]) =
            *reinterpret_cast<const uint4*>(&wy.p_lo[cp_r][cp_c]);

        if (w_k == 1) {
#pragma unroll
            for (int np = 0; np < 2; ++np) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = wmma_acc_m(r, lane);
                    const int col = 16 * np + wmma_acc_n(r, lane);
                    smem.u.p2.x_red[v0 + row][col] = xt[np][r];
                    smem.u.p2.qs_red[v0 + row][col] = qs[np][r];
                }
            }
        }
        __syncthreads();

        if (w_k == 0) {
            emit_chunk_outputs(valid, chunk_start, h, v_heads, j0, v0, lane, xt, qs,
                               smem.u.p2.x_red, smem.u.p2.qs_red, smem.v, smem.beta, smem.exp_cg,
                               smem.exp_dec, smem.u.p2.t_hi, smem.u.p2.t_lo, smem.u.p2.p_hi,
                               smem.u.p2.p_lo, smem.inv_st, smem.inv_sp, out, smem.dd_hi,
                               smem.dd_lo, smem.inv_sdd[w_v], smem.mma_hi[wid], smem.mma_lo[wid]);
        }
        __syncthreads();

        update_state_tile(smem.dd_hi, smem.dd_lo, smem.k_hi, smem.k_lo, v0, k0, lane,
                          smem.inv_sdd[w_v], smem.chunk_decay, s);

        if (c + 1 < num_chunks) __syncthreads();
    }

    store_state_tile(state_out, state_head_off, j0, v0, k0, lane, s);
}

template <class StateT, class OutT, bool k_tiled_heads>
__global__ void __launch_bounds__(k_threads, 2)
prefill_chunk32_kernel(const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ k,
                       const __hip_bfloat16* __restrict__ v, int q_stride, int k_stride,
                       int v_stride, const float* __restrict__ g, const float* __restrict__ beta,
                       const StateT* state_in, StateT* state_out, OutT* __restrict__ out,
                       int k_heads, int v_heads, int v_per_k, int tokens, float eps) {
    const int h = static_cast<int>(blockIdx.x);
    const int hk = detail::key_head_of<k_tiled_heads>(h, k_heads, v_per_k);
    const int j0 = static_cast<int>(blockIdx.y) * k_v_tile;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int w_v = wid >> 1;
    const int w_k = wid & 1;
    const int v0 = w_v * 16;
    const int k0 = w_k * 64;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(k_head_dim));

    const std::size_t state_head_off =
        static_cast<std::size_t>(h) * k_head_dim * k_head_dim;

    fv8 s[4];
    load_state_tile(state_in, state_head_off, j0, v0, k0, lane, s);

    __shared__ PrefillSmem smem;

    for (int chunk_start = 0; chunk_start < tokens; chunk_start += k_chunk) {
        const int rem = tokens - chunk_start;
        const int valid = rem < k_chunk ? rem : k_chunk;

        if (tid < k_chunk) {
            const std::size_t gh = static_cast<std::size_t>(chunk_start + tid) * v_heads + h;
            const float g_val = tid < valid ? g[gh] : 0.0f;
            const float b_val = tid < valid ? beta[gh] : 0.0f;
            float cg = g_val;
#pragma unroll
            for (int off = 1; off < k_chunk; off <<= 1) {
                const float prev = __shfl_up_sync(0xFFFFFFFFull, cg, off);
                if (lane >= off) cg += prev;
            }
            const float g_end = __shfl_sync(0xFFFFFFFFull, cg, valid - 1);
            smem.cg[tid] = cg;
            smem.beta[tid] = b_val;
            smem.exp_cg[tid] = expf(cg);
            smem.exp_dec[tid] = tid < valid ? expf(g_end - cg) : 0.0f;
        }

        load_norm_split_chunk(smem.k_hi, smem.k_lo, k, k_stride, hk, chunk_start, valid, eps,
                              pow2_f32(k_k_exp), hw, hl);
        load_norm_split_chunk(smem.u.q.hi, smem.u.q.lo, q, q_stride, hk, chunk_start, valid, eps,
                              inv_sqrt_d * pow2_f32(k_q_exp), hw, hl);

#pragma unroll
        for (int rep = 0; rep < 8; ++rep) {
            const int idx = tid + rep * k_threads;
            const int vr = idx >> 5;
            const int vc = idx & 31;
            smem.v[vr][vc] =
                vr < valid
                    ? __bfloat162float(v[static_cast<std::size_t>(chunk_start + vr) * v_stride +
                                         static_cast<std::size_t>(h) * k_head_dim + j0 + vc])
                    : 0.0f;
        }
        __syncthreads();

        {
            const int pr = wid >> 1;
            const int mt = wid & 1;
            const uint16_t (&ah_m)[k_chunk][k_kp] = pr ? smem.u.q.hi : smem.k_hi;
            const uint16_t (&al_m)[k_chunk][k_kp] = pr ? smem.u.q.lo : smem.k_lo;
            const float descale = pr ? pow2_f32(-(k_q_exp + k_k_exp)) : pow2_f32(-2 * k_k_exp);
            const int np_end = mt + 1;
            // Site 2 (see prep_wy): A = ah_m, Bt = k_hi (plain), one fv8 per np;
            // epilogue via the AMD accumulator map.
            for (int np = 0; np < np_end; ++np) {
                fv8 c = wmma_fv8_zero();
#pragma unroll
                for (int kk = 0; kk < k_head_dim / 16; ++kk) {
                    const hv16 ah = ldmatrix_x4(&ah_m[16 * mt][16 * kk], k_kp, lane);
                    const hv16 al = ldmatrix_x4(&al_m[16 * mt][16 * kk], k_kp, lane);
                    const hv16 bh = ldmatrix_x4(&smem.k_hi[16 * np][16 * kk], k_kp, lane);
                    const hv16 bl = ldmatrix_x4(&smem.k_lo[16 * np][16 * kk], k_kp, lane);
                    mma3_f16(c, ah, al, bh, bl);
                }
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int t = 16 * mt + wmma_acc_m(r, lane);
                    const int i = 16 * np + wmma_acc_n(r, lane);
                    if (pr == 0) {
                        if (i < t) {
                            smem.g.gram.a_mat[t][i] = smem.beta[t] * expf(smem.cg[t] - smem.cg[i]) *
                                                      (c[r] * descale);
                        }
                    } else if (i <= t) {
                        smem.g.gram.p_mat[t][i] = expf(smem.cg[t] - smem.cg[i]) * (c[r] * descale);
                    }
                }
            }
        }

        fv8 xt[2];
        fv8 qs[2];
        mma_state_kq(s, smem.k_hi, smem.k_lo, smem.u.q.hi, smem.u.q.lo, k0, smem.mma_hi[wid],
                     smem.mma_lo[wid], lane, xt, qs);
        __syncthreads();

        if (w_k == 1) {
#pragma unroll
            for (int np = 0; np < 2; ++np) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = wmma_acc_m(r, lane);
                    const int col = 16 * np + wmma_acc_n(r, lane);
                    smem.u.p2.x_red[v0 + row][col] = xt[np][r];
                    smem.u.p2.qs_red[v0 + row][col] = qs[np][r];
                }
            }
            if (wid == 1) {
                float tv[k_chunk];
                tv[0] = lane == 0 ? 1.0f : 0.0f;
#pragma unroll
                for (int t = 1; t < k_chunk; ++t) {
                    float acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < t; ++j) {
                        acc = fmaf(-smem.g.gram.a_mat[t][j], tv[j], acc);
                    }
                    tv[t] = lane < t ? acc : (lane == t ? 1.0f : 0.0f);
                }
                float mt4[4] = {};
#pragma unroll
                for (int t = 0; t < k_chunk; ++t) {
                    mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
                }
                const float inv_st =
                    split_store_col32(tv, mt4, smem.u.p2.t_hi, smem.u.p2.t_lo, lane);
                if (lane == 0) smem.inv_st = inv_st;
            } else {
                float pv[k_chunk];
                float mp4[4] = {};
#pragma unroll
                for (int t = 0; t < k_chunk; ++t) {
                    const float val = lane <= t ? smem.g.gram.p_mat[t][lane] : 0.0f;
                    pv[t] = val;
                    mp4[t & 3] = fmaxf(mp4[t & 3], fabsf(val));
                }
                const float inv_sp =
                    split_store_col32(pv, mp4, smem.u.p2.p_hi, smem.u.p2.p_lo, lane);
                if (lane == 0) smem.inv_sp = inv_sp;
            }
        }
        __syncthreads();

        if (w_k == 0) {
            emit_chunk_outputs(valid, chunk_start, h, v_heads, j0, v0, lane, xt, qs,
                               smem.u.p2.x_red, smem.u.p2.qs_red, smem.v, smem.beta, smem.exp_cg,
                               smem.exp_dec, smem.u.p2.t_hi, smem.u.p2.t_lo, smem.u.p2.p_hi,
                               smem.u.p2.p_lo, smem.inv_st, smem.inv_sp, out, smem.g.dd.hi,
                               smem.g.dd.lo, smem.inv_sdd[w_v], smem.mma_hi[wid], smem.mma_lo[wid]);
        }
        __syncthreads();

        update_state_tile(smem.g.dd.hi, smem.g.dd.lo, smem.k_hi, smem.k_lo, v0, k0, lane,
                          smem.inv_sdd[w_v], expf(smem.cg[valid - 1]), s);

        if (chunk_start + k_chunk < tokens) __syncthreads();
    }

    store_state_tile(state_out, state_head_off, j0, v0, k0, lane, s);
}

template <class StateT, class OutT, bool k_tiled_heads>
void dispatch_prefill_kernel(const Shape& shape, const __hip_bfloat16* q, const __hip_bfloat16* k,
                             const __hip_bfloat16* v, int q_stride, int k_stride, int v_stride,
                             const float* g, const float* beta, const StateT* state_in,
                             StateT* state_out, OutT* out, int tokens, hipStream_t stream,
                             void* workspace, std::size_t workspace_bytes) {
    const std::size_t need = prefill_workspace_bytes(shape, tokens);
    if (need > 0 && workspace != nullptr && workspace_bytes >= need &&
        ((reinterpret_cast<std::uintptr_t>(workspace) & 15u) == 0u)) {
        const int num_chunks = (tokens + k_chunk - 1) / k_chunk;
        auto* wy_buf = static_cast<ChunkWy*>(workspace);
        const dim3 prep_grid(static_cast<unsigned>(shape.k_heads),
                             static_cast<unsigned>(num_chunks));
        prefill_prep_wy_kernel<k_tiled_heads><<<prep_grid, k_threads, 0, stream>>>(
            q, k, q_stride, k_stride, g, beta, wy_buf, shape.k_heads, shape.v_heads,
            shape.v_per_k(), tokens, num_chunks, shape.rms_eps);
        HIP_CHECK(hipGetLastError());

        const dim3 scan_grid(static_cast<unsigned>(shape.v_heads),
                             static_cast<unsigned>(k_head_dim / k_v_tile));
        prefill_scan_wy_kernel<StateT, OutT, k_tiled_heads><<<scan_grid, k_threads, 0, stream>>>(
            q, k, v, q_stride, k_stride, v_stride, wy_buf, state_in, state_out, out, shape.k_heads,
            shape.v_heads, shape.v_per_k(), tokens, num_chunks, shape.rms_eps);
        HIP_CHECK(hipGetLastError());
        return;
    }

    const dim3 grid(static_cast<unsigned>(shape.v_heads),
                    static_cast<unsigned>(k_head_dim / k_v_tile));
    prefill_chunk32_kernel<StateT, OutT, k_tiled_heads><<<grid, k_threads, 0, stream>>>(
        q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out, out, shape.k_heads,
        shape.v_heads, shape.v_per_k(), tokens, shape.rms_eps);
    HIP_CHECK(hipGetLastError());
}
#endif  // SEPPIA_HIP_ENABLE_TC

template <class StateT, class OutT>
void launch_prefill(const Shape& shape, const __hip_bfloat16* q, const __hip_bfloat16* k,
                    const __hip_bfloat16* v, int q_stride, int k_stride, int v_stride,
                    const float* g, const float* beta, const StateT* state_in, StateT* state_out,
                    OutT* out, int tokens, hipStream_t stream, void* workspace,
                    std::size_t workspace_bytes) {
    detail::validate_delta_shape(shape, q, k, v, q_stride, k_stride, v_stride, out, tokens);
    if (tokens == 0) return;
    SEPPIA_CHECK(g && beta, "gdn::prefill: null g or beta pointer");
    if (shape.head_dim != k_head_dim) {
        if constexpr (std::is_same_v<StateT, float>) {
            recurrent_step(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                           state_out, out, tokens, stream);
        } else {
            recurrent_step_snap16(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                                  state_out, out, tokens, stream, nullptr);
        }
        return;
    }

#if defined(SEPPIA_HIP_ENABLE_TC)
    dispatch_bool(shape.head_map == HeadMap::tiled, [&](auto tiled_c) {
        dispatch_prefill_kernel<StateT, OutT, decltype(tiled_c)::value>(
            shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in, state_out, out,
            tokens, stream, workspace, workspace_bytes);
    });
#else
    // HIP phase 2: TC off — head_dim==128 chunked prefill needs tensor cores
    // (phase-3 WMMA port). workspace is two-stage-only and unused here.
    (void)workspace;
    (void)workspace_bytes;
    SEPPIA_CHECK(false,
                 "gdn::prefill: head_dim 128 requires tensor cores (AMD WMMA port is phase 3)");
#endif
}

}  // namespace

std::size_t prefill_workspace_bytes(const Shape& shape, int tokens) noexcept {
    if (shape.head_dim != k_head_dim || tokens < k_two_stage_min_tokens || shape.v_heads <= 0) {
        return 0;
    }
    const std::size_t num_chunks = static_cast<std::size_t>((tokens + k_chunk - 1) / k_chunk);
    return static_cast<std::size_t>(shape.v_heads) * num_chunks * sizeof(ChunkWy);
}

void prefill(const Shape& shape, const __hip_bfloat16* q, const __hip_bfloat16* k,
             const __hip_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, float* out, int tokens,
             hipStream_t stream, void* workspace, std::size_t workspace_bytes) {
    launch_prefill<float, float>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                                 state_out, out, tokens, stream, workspace, workspace_bytes);
}

void prefill(const Shape& shape, const __hip_bfloat16* q, const __hip_bfloat16* k,
             const __hip_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const float* state_in, float* state_out, __hip_bfloat16* out,
             int tokens, hipStream_t stream, void* workspace, std::size_t workspace_bytes) {
    launch_prefill<float, __hip_bfloat16>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta,
                                         state_in, state_out, out, tokens, stream, workspace,
                                         workspace_bytes);
}

void prefill(const Shape& shape, const __hip_bfloat16* q, const __hip_bfloat16* k,
             const __hip_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const __half* state_in, __half* state_out, float* out, int tokens,
             hipStream_t stream, void* workspace, std::size_t workspace_bytes) {
    launch_prefill<__half, float>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta, state_in,
                                  state_out, out, tokens, stream, workspace, workspace_bytes);
}

void prefill(const Shape& shape, const __hip_bfloat16* q, const __hip_bfloat16* k,
             const __hip_bfloat16* v, int q_stride, int k_stride, int v_stride, const float* g,
             const float* beta, const __half* state_in, __half* state_out, __hip_bfloat16* out,
             int tokens, hipStream_t stream, void* workspace, std::size_t workspace_bytes) {
    launch_prefill<__half, __hip_bfloat16>(shape, q, k, v, q_stride, k_stride, v_stride, g, beta,
                                          state_in, state_out, out, tokens, stream, workspace,
                                          workspace_bytes);
}

}  // namespace seppia::kernels::gdn
