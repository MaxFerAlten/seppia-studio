#pragma once
// HIP compat shim — L0 tests only. Stand-in for <cuda_runtime_api.h>
// covering the surface the L0 harness and nn/ctx.h use (cudaStream_t,
// cudaError_t, memcpy/memset kinds and calls). HIP's runtime API is a 1:1
// rename (cudaXxx -> hipXxx), so the aliases below keep the CUDA spelling
// compiling on HIP builds. The graph/event capture helpers in l0_common.h
// are excluded on HIP builds instead of being mapped here (hipGraphInstantiate
// has a different arity than its CUDA counterpart).
#include <hip/hip_runtime.h>

#include <cstddef>

using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaMemcpyKind = hipMemcpyKind;

inline constexpr cudaError_t cudaSuccess = hipSuccess;

inline constexpr cudaMemcpyKind cudaMemcpyHostToDevice = hipMemcpyHostToDevice;
inline constexpr cudaMemcpyKind cudaMemcpyHostToHost = hipMemcpyHostToHost;
inline constexpr cudaMemcpyKind cudaMemcpyDeviceToHost = hipMemcpyDeviceToHost;
inline constexpr cudaMemcpyKind cudaMemcpyDeviceToDevice = hipMemcpyDeviceToDevice;
inline constexpr cudaMemcpyKind cudaMemcpyDefault = hipMemcpyDefault;

inline cudaError_t cudaGetDeviceCount(int* count) { return hipGetDeviceCount(count); }
inline cudaError_t cudaSetDevice(int device) { return hipSetDevice(device); }
inline cudaError_t cudaGetLastError() { return hipGetLastError(); }
inline const char* cudaGetErrorString(cudaError_t error) { return hipGetErrorString(error); }

inline cudaError_t cudaMemset(void* destination, int value, std::size_t count) {
    return hipMemset(destination, value, count);
}
inline cudaError_t cudaMemsetAsync(void* destination, int value, std::size_t count,
                                   cudaStream_t stream) {
    return hipMemsetAsync(destination, value, count, stream);
}
inline cudaError_t cudaMemcpy(void* destination, const void* source, std::size_t count,
                              cudaMemcpyKind kind) {
    return hipMemcpy(destination, source, count, kind);
}
inline cudaError_t cudaMemcpyAsync(void* destination, const void* source, std::size_t count,
                                   cudaMemcpyKind kind, cudaStream_t stream) {
    return hipMemcpyAsync(destination, source, count, kind, stream);
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    return hipStreamSynchronize(stream);
}

// Events: HIP's event API is 1:1 with CUDA's (same arity), so these map
// directly. Graph capture is NOT mapped (hipGraphInstantiate has a different
// arity) — the only graph user in the L0 tests fails loud on HIP builds.
using cudaEvent_t = hipEvent_t;

inline cudaError_t cudaEventCreate(cudaEvent_t* event) { return hipEventCreate(event); }
inline cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    return hipEventRecord(event, stream);
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t event) { return hipEventSynchronize(event); }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
    return hipEventElapsedTime(ms, start, end);
}
inline cudaError_t cudaEventDestroy(cudaEvent_t event) { return hipEventDestroy(event); }
