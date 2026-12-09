#pragma once

// HIP phase 2 (TC off): zero-fill stubs for the mma.sync/ldmatrix wrappers —
// the SINGLE restatement point, shared by moe_device.cuh and exl3_moe.hip.
// (The two files used to carry identical copies; same namespace+signature =
// same symbol, so divergent copies would be an ODR violation — the failure
// mode the common_hip/cp_async.cuh consolidation fixed for the copy family.)
//
// These kernels are not selected on HIP (core layer reports cc=7.5 < 80/89;
// the 120a fast kernels are behind SEPPIA_HAS_SM120A). Phase 3 = WMMA/scalar.
// The ldmatrix_x4(void*) overload routes through smem_addr (common_hip/
// cp_async.cuh), which is 0 on HIP — the stubs ignore the value anyway.
#include "kernels/common_hip/cp_async.cuh"

#include <cstdint>

namespace seppia::kernels {

#if !defined(SEPPIA_HIP_ENABLE_TC)
__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1) {
    (void)a;
    (void)b0;
    (void)b1;
    d[0] = d[1] = d[2] = d[3] = 0.0f;
}
__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4],
                                                  const uint32_t (&b)[2]) {
    mma_m16n8k16_bf16(d, a, b[0], b[1]);
}
__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                                 uint32_t b0, uint32_t b1) {
    (void)a;
    (void)b0;
    (void)b1;
    d[0] = d[1] = d[2] = d[3] = 0.0f;
}
__device__ __forceinline__ void mma_m16n8k16_f16(float (&d)[4], const uint32_t (&a)[4],
                                                 const uint32_t (&b)[2]) {
    mma_m16n8k16_f16(d, a, b[0], b[1]);
}
__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                uint32_t b0, uint32_t b1) {
    (void)a;
    (void)b0;
    (void)b1;
    d[0] = d[1] = d[2] = d[3] = 0;
}
__device__ __forceinline__ void mma_m16n8k32_s8(int32_t (&d)[4], const uint32_t (&a)[4],
                                                const uint32_t (&b)[2]) {
    mma_m16n8k32_s8(d, a, b[0], b[1]);
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    (void)addr;
    r[0] = r[1] = r[2] = r[3] = 0u;
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    ldmatrix_x4(r, smem_addr(smem_ptr));
}
#endif  // SEPPIA_HIP_ENABLE_TC

}  // namespace seppia::kernels
