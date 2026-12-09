#pragma once

#include "hip/hip_runtime.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>

#include <cstdint>

#include "kernels/common_hip/arch.cuh"

namespace seppia::kernels::fp8x {

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t u) {
#if __CUDA_ARCH__ >= 890
    uint32_t r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<unsigned short>(u)));
    return r;
#else
    // Bit-places E4M3 fields into FP16 (2^-8 scaled, subnormals preserved) and multiplies by 2^8 (0x5c00).
    const uint32_t b = ((u & 0x7Fu) << 7) | ((u & 0x80u) << 8) |
                       ((u & 0x7F00u) << 15) | ((u & 0x8000u) << 16);
    const __half2 scale = __halves2half2(__ushort_as_half(0x5C00), __ushort_as_half(0x5C00));
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&b), scale);
    return *reinterpret_cast<const uint32_t*>(&h);
#endif
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t u) {
#if SEPPIA_HAS_BLACKWELL_FP8_BF16_CVT
    uint32_t r;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(static_cast<unsigned short>(u)));
    return r;
#elif __CUDA_ARCH__ >= 890
    const uint32_t h = e4m3x2_to_f16x2(u);
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const __hip_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&b);
#else
    // Bit-places E4M3 fields into BF16 (2^-120 scaled, subnormals preserved); FMA by 2^120 (+ -0.0) is exact.
    const uint32_t w = __byte_perm(u, 0u, 0x4140u);
    const uint32_t b = ((w << 4) & 0x07F007F0u) | ((w << 8) & 0x80008000u);
    // HIP: PTX fma.rn.bf16x2 -> __hfma2 on __hip_bfloat162 (same RN semantics;
    // the product/sum are exact — see the scaling comment above).
    const uint32_t m1 = 0x7B807B80u;  // bf16x2 2^120
    const uint32_t m2 = 0x80008000u;  // bf16x2 -0.0
    const __hip_bfloat162 a = *reinterpret_cast<const __hip_bfloat162*>(&b);
    const __hip_bfloat162 xs = *reinterpret_cast<const __hip_bfloat162*>(&m1);
    const __hip_bfloat162 ys = *reinterpret_cast<const __hip_bfloat162*>(&m2);
    const __hip_bfloat162 r = __hfma2(a, xs, ys);
    return *reinterpret_cast<const uint32_t*>(&r);
#endif
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint16_t u) {
    const uint32_t h = e4m3x2_to_f16x2(u);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

// Single-byte OCP E4M3 -> float, exact (same decoder as the packed paths:
// E4M3 values are exactly representable in FP16; the 2^8 rescale is exact).
// NaN patterns (S.1111.111) map to +-480 like the other manual decoders — the
// encode side never produces them (CUDA's struct conversion would give NaN;
// corrupt-data-only divergence, accepted). Use for raw scale/code bytes where
// the CUDA original used static_cast<float>(__nv_fp8_e4m3) — never the FNUZ
// struct (different format; see the encoder comment above).
__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    const uint32_t h2 = e4m3x2_to_f16x2(static_cast<uint32_t>(b));
    return __half2float(__ushort_as_half(static_cast<unsigned short>(h2 & 0xFFFFu)));
}

__device__ __forceinline__ void unpack_e4m3x4(uint32_t u, float* out) {
    const float2 lo = e4m3x2_to_f32x2(static_cast<uint16_t>(u & 0xFFFFu));
    const float2 hi = e4m3x2_to_f32x2(static_cast<uint16_t>(u >> 16));
    out[0] = lo.x;
    out[1] = lo.y;
    out[2] = hi.x;
    out[3] = hi.y;
}

__device__ __forceinline__ void unpack_e4m3x16(const uint4& v, float* out) {
    unpack_e4m3x4(v.x, out + 0);
    unpack_e4m3x4(v.y, out + 4);
    unpack_e4m3x4(v.z, out + 8);
    unpack_e4m3x4(v.w, out + 12);
}

// OCP E4M3 encode (bias 7, max 448, NaN=0x7F), single-rounding RNE, matching
// CUDA __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3). ROCm 7.16 only
// offers __HIP_E4M3_FNUZ (bias 8, max 240, no NaN) via __hip_cvt_float_to_fp8
// — a DIFFERENT format — so the encode is manual to stay consistent with the
// OCP bit-manipulation decoders below; an FNUZ encode would inflate values ~2x
// on the OCP decode path (1.0 -> 0x40 -> 2.0) and clip the amax/448 scaling
// the pipeline uses (dense dequant.hip) at 240.
__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
    // Clamp first: also normalizes NaN to -448 exactly like the CUDA original
    // (fmaxf(NaN, -448) = -448) and makes every overflow path unreachable.
    const float clamped = fminf(fmaxf(x, -448.0f), 448.0f);
    const uint32_t b = __float_as_uint(clamped);
    const uint32_t sign = (b >> 24) & 0x80u;
    const uint32_t a = b & 0x7FFFFFFFu;  // |x| bits; finite, <= 448
    const int32_t e32 = static_cast<int32_t>(a >> 23);  // 0 = f32 zero/subnormal
    const uint32_t m23 = a & 0x7FFFFFu;
    // RNE over the 20 dropped mantissa bits: round = bit 19, sticky = bits 18:0.
    uint32_t man = m23 >> 20;
    const uint32_t round_bit = (m23 >> 19) & 1u;
    const bool sticky = (m23 & 0x7FFFFu) != 0u;
    if (round_bit && (sticky || (man & 1u))) man += 1u;  // man may carry to 8
    if (e32 == 0) return static_cast<uint8_t>(sign);  // +-0 (f32 subnormals << 2^-9 min)
    const int32_t e = e32 - 127;  // unbiased exponent of |x|, in [-126, 8] after clamp
    if (e >= -6) {
        // Normal E4M3: exponent field = e + 7 in [1, 15]. e4 == 16 and (15,7)=NaN
        // are unreachable: the clamp caps |x| at 448 = 0x7E (E15,M6).
        uint32_t e4 = static_cast<uint32_t>(e + 7);
        if (man == 8u) {
            man = 0u;
            e4 += 1u;
        }
        return static_cast<uint8_t>(sign | (e4 << 3) | man);
    }
    // Subnormal E4M3 (e < -6): value = M * 2^-9, M in [0, 7]; M = RNE(|x| * 2^9).
    // |x| = (2^23 | m23) * 2^(e32-150)  =>  |x| * 2^9 = mwh * 2^(e32-141).
    const uint32_t mwh = (1u << 23) | m23;
    const int32_t shift = 141 - e32;  // >= 21 here (e32 <= 120)
    uint32_t m = 0u;
    if (shift < 32) {
        m = mwh >> shift;  // integer part; <= 3 bits for shift >= 21
        const uint32_t rbit = (mwh >> (shift - 1)) & 1u;
        const bool sbit = (mwh & ((1u << (shift - 1)) - 1u)) != 0u;
        if (rbit && (sbit || (m & 1u))) m += 1u;  // M may carry to 8
    }
    // shift >= 32 => |x| * 2^9 < 0.5 strictly => M = 0. M == 8 carries into the
    // smallest normal: 8 * 2^-9 = 2^-6 = E4:1,M:0 = 0x08.
    if (m == 8u) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | m);
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float lo, float hi) {
#if __CUDA_ARCH__ >= 890
    // PTX packs 2nd source (%1=lo) into bits [7:0] and 1st source (%2=hi) into bits [15:8].
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(lo), "f"(hi));
    return static_cast<uint16_t>(r);
#else
    return static_cast<uint16_t>(f32_to_e4m3(lo)) |
           (static_cast<uint16_t>(f32_to_e4m3(hi)) << 8);
#endif
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    return static_cast<uint32_t>(f32x2_to_e4m3x2(a, b)) |
           (static_cast<uint32_t>(f32x2_to_e4m3x2(c, d)) << 16);
}

__device__ __forceinline__ float e4m3_round(float x) {
    // CUDA original: __nv_cvt_fp8_to_halfraw(__nv_cvt_float_to_fp8(x, SATFINITE,
    // E4M3), E4M3) — no clamp, NaN passthrough. Mirror: NaN passthrough, then
    // encode (+-Inf saturates to +-448 via the clamp, matching SATFINITE), then
    // the exact OCP decode (E4M3 values are exactly representable in FP16; the
    // 2^8 rescale in e4m3x2_to_f16x2 is exact).
    if (x != x) return x;
    const uint8_t byte = f32_to_e4m3(x);
    const uint32_t h2 = e4m3x2_to_f16x2(static_cast<uint32_t>(byte));
    return __half2float(__ushort_as_half(static_cast<unsigned short>(h2 & 0xFFFFu)));
}

}  // namespace seppia::kernels::fp8x
