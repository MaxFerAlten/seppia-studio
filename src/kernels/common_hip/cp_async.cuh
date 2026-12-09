#pragma once

// Canonical HIP restatement of the CUDA common/mma.cuh cp.async family.
//
// HIP has no cp.async / __pipeline / shared-address window on this target, so:
//   - copies are synchronous global->shared; commit/wait are no-ops (the data
//     lands at issue time, and the __syncthreads()/__syncwarp() that already
//     follows each pipeline stage supplies cross-thread visibility exactly as
//     the CUDA cp.async.wait + barrier pattern did). cp_async_wait is NOT a
//     __syncthreads: several call sites sit in per-warp-divergent loops, where
//     a block barrier would deadlock or over-synchronize;
//   - partial copies zero-fill the remainder (cp.async src_bytes semantics);
//     src_bytes == 0 zeroes all 16 bytes (predicated staging for invalid
//     tokens);
//   - smem_addr returns 0 (its only consumers here are TC stubs that ignore
//     it).
//
// This is the SINGLE restatement point. attn_hip/common.cuh, moe_hip/
// moe_device.cuh and moe_hip/exl3_moe.hip used to restate these helpers with
// DIFFERENT cp_async16 bodies in the same namespace — same signature means
// same symbol, i.e. an ODR violation. Include this header instead of
// restating. Place the include BEFORE first use (two-phase name lookup in the
// staging templates).
#include <hip/hip_runtime.h>

#include <cstdint>

namespace seppia::kernels {

// 16-byte staging copy. The uint4 fast path mirrors the CUDA cp.async 16B
// alignment contract (both addresses 16B-aligned); the runtime check keeps
// byte-pointer callers (moe W/A staging) correct when alignment does not hold.
__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src,
                                           int src_bytes = 16) {
    const uintptr_t da = reinterpret_cast<uintptr_t>(smem_dst);
    const uintptr_t sa = reinterpret_cast<uintptr_t>(gmem_src);
    if (src_bytes == 16 && ((da | sa) & 15u) == 0u) {
        *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
        return;
    }
    auto* d = static_cast<uint8_t*>(smem_dst);
    const auto* s = static_cast<const uint8_t*>(gmem_src);
#pragma unroll
    for (int i = 0; i < 16; ++i) d[i] = (i < src_bytes) ? s[i] : static_cast<uint8_t>(0);
}

// uint32-address form: HIP has no shared-address window; the consumers (A-
// fragment loads feeding the ldmatrix/mma stubs) produce zero output anyway.
__device__ __forceinline__ void cp_async16(uint32_t smem_dst_addr, const void* gmem_src,
                                           int src_bytes = 16) {
    (void)smem_dst_addr;
    (void)gmem_src;
    (void)src_bytes;
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src) {
    *static_cast<uint2*>(smem_dst) = *static_cast<const uint2*>(gmem_src);
}

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src) {
    *static_cast<uint32_t*>(smem_dst) = *static_cast<const uint32_t*>(gmem_src);
}

__device__ __forceinline__ void cp_async4_z(void* smem_dst, const void* gmem_src, bool pred) {
    *static_cast<uint32_t*>(smem_dst) =
        pred ? *static_cast<const uint32_t*>(gmem_src) : 0u;
}

__device__ __forceinline__ void cp_async_ca16(void* smem_dst, const void* gmem_src) {
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
}

__device__ __forceinline__ void cp_async_commit() {}

template <int k_groups>
__device__ __forceinline__ void cp_async_wait() {}

__device__ __forceinline__ void cp_async_wait_all() {}

// HIP: no __cvta_generic_to_shared; the only consumers (cp_async16 uint32 +
// ldmatrix_x4 uint32 stubs) ignore the value.
__device__ __forceinline__ uint32_t smem_addr(const void* ptr) {
    (void)ptr;
    return 0u;
}

// XOR with (row & 7) spreads 8 consecutive rows across distinct 16-byte SMEM
// banks. Verbatim from CUDA common/mma.cuh (no TC dependency; used by the
// non-TC staging helpers).
template <int k_chunks>
__device__ __forceinline__ int swizzle_chunk(int row, int chunk) {
    return row * (k_chunks * 8) + ((chunk ^ (row & 7)) << 3);
}

}  // namespace seppia::kernels