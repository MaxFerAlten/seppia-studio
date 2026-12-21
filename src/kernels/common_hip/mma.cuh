#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

// HIP phase 3 (WMMA port): AMD wave32 WMMA primitive layer.
// Target status: VERIFIED on gfx1100 (RDNA3, ROCm 7.2.4) by probes/
// wmma_oracle.hip (f16 rel_l2=5.9e-08, bf16 rel_l2=0, i8 exact 0/256
// mismatches vs an in-kernel scalar reference on identically quantized
// inputs). gfx12xx (RDNA4) is PLANNED: same _w32 intrinsic names, but
// re-run the oracle on gfx12 hardware before trusting it there (RDNA4
// adds _gfx12-suffixed extras — gated separately at call sites).
// Verified available on gfx1100 (ROCm 7.2.4):
//   f16:  __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(hv16, hv16, fv8) -> fv8
//   bf16: __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bv16, bv16, fv8) -> fv8
//   i8:   __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(bool, iv4, bool, iv4, iv8, bool) -> iv8
//   i4:   __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(...) — NOT wrapped yet;
//         add at the first i4 quantized-format port (q4_k/q5_k/...); the
//         deferral is intentional.
// (gfx12-only extras — fp8_fp8, iu8-k32 — are gated separately at call sites.)
//
// Shape mapping vs the CUDA mma API (common/mma.cuh): every op here is
// 16x16x16 — K per op = 16 for all three types (the CUDA s8 mma is k=32,
// so K loops must be restructured), N = 16 (CUDA n8). Tile tiling differs:
// CUDA is m16n8k16 per warp with d[4] f32/lane; AMD is wave32 with one
// 16x16x16 tile per wave and 8 f32/i32 per lane.
//
// Fragment / accumulator layouts mirror the proven dflash2 pattern
// (hy4flash/run/mla_attn.hip.cpp, gfx11 branch) and are oracle-verified:
//   accumulator: lane L, register r holds C[acc_m(r,L)][acc_n(r,L)] with
//     acc_m(r,L) = 2*r + (L>>4),  acc_n(r,L) = L & 15;
//     `lane` is the WAVE32 lane index (0..31) — NOT a raw threadIdx.x.
//   A/B fragments: 16 consecutive elements per lane, loaded from LDS
//     (wmma_ld_hv16 / wmma_ld_bv16 / wmma_ld_iv4). For C = A @ B with A stored
//     row-major A[i*16+k] and B stored TRANSPOSED Bt[j*16+k] = B[k][j], lane L
//     loads A row (L&15) and Bt row (L&15); the wave32 WMMA crossbar routes the
//     fragments and the hi = L>>4 half selects even/odd accumulator rows.
//     Lanes 16-31 DELIBERATELY load the same rows as lanes 0-15 — that exact
//     duplication is part of the verified layout; do not "optimize" it away
//     without re-running probes/wmma_oracle.hip.
//
// No AMD analogs for ldmatrix / movmatrix / cp.async: use the manual LDS loads
// here (and common_hip/cp_async.cuh for the global->shared copy path).
//
// TC call sites stay gated OFF (SEPPIA_HIP_ENABLE_TC undefined) until the
// per-kernel ports flip them; this layer is the building block, not yet wired
// into the kernels. The MOE wgemm paths still zero-stub (tc_stubs.cuh) and are
// ported separately.

namespace seppia::kernels {

// AMD wave32 WMMA fragment / accumulator vector types (16x16x16 tiles).
typedef _Float16 hv16 __attribute__((ext_vector_type(16)));
typedef short bv16 __attribute__((ext_vector_type(16)));  // bf16 bits as short
typedef float fv8 __attribute__((ext_vector_type(8)));
typedef int iv4 __attribute__((ext_vector_type(4)));  // 16 int8 packed
typedef int iv8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x8 __attribute__((ext_vector_type(8)));

// Accumulator element (row, col) held by `lane` (wave32 lane, 0..31) in
// register r (0..7).
__device__ __forceinline__ int wmma_acc_m(int r, int lane) { return 2 * r + (lane >> 4); }
__device__ __forceinline__ int wmma_acc_n(int r, int lane) { return lane & 15; }

// Load 16 consecutive _Float16 (32 bytes) from LDS/pointer into an f16 fragment.
// `p` MUST be 16-byte aligned (emits two 128-bit loads); swizzled layouts must
// preserve 16B chunk granularity (cf. the alignment guard in cp_async.cuh).
__device__ __forceinline__ hv16 wmma_ld_hv16(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
    const u32x8 v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(hv16, v);
}

// Load 16 consecutive bf16 (32 bytes, bf16 BITS) into a bf16 fragment.
// `p` MUST be 16-byte aligned (see wmma_ld_hv16).
__device__ __forceinline__ bv16 wmma_ld_bv16(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *(reinterpret_cast<const uint4*>(p) + 1);
    const u32x8 v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(bv16, v);
}

// Load a 16-element f16 fragment from TWO 16B chunk addresses. For swizzled
// LDS tiles (wgemm A staging) the two 8-element chunks of a k-step occupy
// adjacent-but-possibly-swapped 16B slots (chunk ^ (row & 7)), so a single
// 32B load (wmma_ld_hv16, contiguous rows) would scramble k order; this
// variant loads each chunk from its own swizzled address and assembles them
// in k order. p0 = k 0..7, p1 = k 8..15; both MUST be 16B aligned. The
// uint16_t* parameter type is the convention for offset-based LDS addressing
// (bit-compatible with _Float16*/bf16-bits pointers; cf. wmma_ld_bv16_chunks).
__device__ __forceinline__ hv16 wmma_ld_hv16_chunks(const uint16_t* p0, const uint16_t* p1) {
    const uint4 a = *reinterpret_cast<const uint4*>(p0);
    const uint4 b = *reinterpret_cast<const uint4*>(p1);
    const u32x8 v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(hv16, v);
}

// Same two-chunk swizzled load as wmma_ld_hv16_chunks, for bf16 fragments
// (bits as short). p0 = k 0..7, p1 = k 8..15; both MUST be 16B aligned.
__device__ __forceinline__ bv16 wmma_ld_bv16_chunks(const uint16_t* p0, const uint16_t* p1) {
    const uint4 a = *reinterpret_cast<const uint4*>(p0);
    const uint4 b = *reinterpret_cast<const uint4*>(p1);
    const u32x8 v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(bv16, v);
}

// Load 16 consecutive int8 (16 bytes) into an i8 fragment.
// `p` MUST be 16-byte aligned (emits one 128-bit load; see wmma_ld_hv16).
__device__ __forceinline__ iv4 wmma_ld_iv4(const int8_t* p) {
    return *reinterpret_cast<const iv4*>(p);
}

// Pack 8 consecutive uint32 words (each = 2 consecutive bf16, low half = even
// k, as produced by decode_row_chunk32) into a bf16 fragment in k order 0..15.
// The wgemm B path decodes one column's 32 k into 16 such words; each 16-k
// step's fragment is words [8*sk .. 8*sk+7] of that array.
__device__ __forceinline__ bv16 wmma_bv16_pack_at(const uint32_t* w, int base) {
    u32x8 v;
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = w[base + j];
    return __builtin_bit_cast(bv16, v);
}

// f16 WMMA: c += a @ b (16x16x16, f16 operands, f32 accumulator).
__device__ __forceinline__ fv8 wmma_f16_16x16x16(hv16 a, hv16 b, fv8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// bf16 WMMA: c += a @ b (16x16x16, bf16 operands, f32 accumulator).
__device__ __forceinline__ fv8 wmma_bf16_16x16x16(bv16 a, bv16 b, fv8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

// int8 WMMA: c += a @ b (16x16x16, SIGNED int8 operands, s32 accumulator).
// The oracle verified signed semantics on [-8,7] inputs; do NOT pass u8-encoded
// data (>127) — results would be silently wrong.
// 6-arg form with op_sel flags. VERIFIED on gfx1100 (ROCm 7.2.4) by the
// wmma oracle: (true, a, true, b, c, false) reproduces the scalar reference
// EXACTLY (0/256 mismatches) with the same layout as the f16/bf16 path.
// Flag sweep probe probes/wmma_i8_sweep.hip: only a_sel=b_sel=true matches;
// the 6th flag does not affect correctness. dflash2's production kernel
// (ink_hip_common.hip.h wmma_i8_k16_g11) uses the same pair; sk_bench's
// (false,...,true,...) is a synthetic peak benchmark with garbage operands.
__device__ __forceinline__ iv8 wmma_iu8_16x16x16(iv4 a, iv4 b, iv8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}

// Canonical accumulator store: writes the 8 registers into a CONTIGUOUS
// 16x16 row-major tile (row stride 16) at `c`, using the verified
// acc_m/acc_n mapping. Strided/padded epilogues must write element-by-element
// with the same mapping instead (do not restate the loop elsewhere).
__device__ __forceinline__ void wmma_st_fv8(float* c, fv8 acc, int lane) {
    for (int r = 0; r < 8; ++r) c[wmma_acc_m(r, lane) * 16 + wmma_acc_n(r, lane)] = acc[r];
}
__device__ __forceinline__ void wmma_st_iv8(int* c, iv8 acc, int lane) {
    for (int r = 0; r < 8; ++r) c[wmma_acc_m(r, lane) * 16 + wmma_acc_n(r, lane)] = acc[r];
}

__device__ __forceinline__ fv8 wmma_fv8_zero() { return fv8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ iv8 wmma_iv8_zero() { return iv8{0, 0, 0, 0, 0, 0, 0, 0}; }

}  // namespace seppia::kernels