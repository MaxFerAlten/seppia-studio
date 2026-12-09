#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace seppia::kernels {

// HIP: CUDA's __dp4a (signed 4x int8 dot product + int32 accumulator) has no
// direct HIP intrinsic. This scalar emulation is exact (integer arithmetic,
// accumulation-order independent). Phase-3 candidate: amd_mixed_dot(char4,
// char4, int, /*saturate=*/false) -> __ockl_sdot4 (hardware v_dot4_i32_i8),
// after a parity/perf check — little-endian char4 bytes map 1:1 to __dp4a's
// int8 lanes.
__device__ __forceinline__ int32_t seppia_dp4a(int32_t a, int32_t b, int32_t c) {
    int32_t sum = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t x = static_cast<int8_t>(a >> (i * 8));
        const int32_t y = static_cast<int8_t>(b >> (i * 8));
        sum += x * y;
    }
    return sum;
}

}  // namespace seppia::kernels