#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace seppia::kernels {

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
    pdl_launch_dependents();
}

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Opaque zero trip bound prevents ptxas from sinking independent weight LDGs past griddepcontrol.wait.
__device__ __forceinline__ void pdl_wait_fenced(uint32_t zero_opaque) {
#if __CUDA_ARCH__ >= 900
#pragma unroll 1
    for (uint32_t i = 0; i <= zero_opaque; ++i) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#else
    (void)zero_opaque;
#endif
}

// Volatile memory-clobber loads prevent ptxas from hoisting dependent activation/state reads above pdl_wait.
// HIP: PDL is absent (no griddepcontrol); these "dependent loads" degrade to
// plain loads. The PTX memory clobber existed to keep loads below pdl_wait;
// without PDL there is nothing to order against.
__device__ __forceinline__ uint4 pdl_load_dep_u4(const void* ptr) {
    return *static_cast<const uint4*>(ptr);
}

__device__ __forceinline__ int pdl_load_dep_i32(const int* ptr) { return *ptr; }

__device__ __forceinline__ int64_t pdl_load_dep_i64(const int64_t* ptr) { return *ptr; }

__device__ __forceinline__ float pdl_load_dep_f32(const float* ptr) { return *ptr; }

// HIP: the PTX acq_rel path is dead (__CUDA_ARCH__ undefined on AMD); HIP's
// atomicAdd is relaxed — phase-3 revisit if ordering ever matters on AMD.
__device__ __forceinline__ uint32_t atomic_add_acq_rel(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(addr), "r"(val)
                 : "memory");
    return old;
#else
    return atomicAdd(addr, val);
#endif
}

template <class... Params, class... Args>
hipError_t pdl_launch(void (*kernel)(Params...), dim3 grid, dim3 block, std::size_t smem_bytes,
                       hipStream_t stream, bool enable_pdl, Args&&... args) {
    // HIP: programmatic stream serialization (PDL) is absent; launch plainly
    // and ignore enable_pdl. Function-pointer <<<>>> launch is verified on
    // gfx1100 (ROCm 7.16).
    (void)enable_pdl;
    kernel<<<grid, block, smem_bytes, stream>>>(std::forward<Args>(args)...);
    return hipGetLastError();
}

}  // namespace seppia::kernels
