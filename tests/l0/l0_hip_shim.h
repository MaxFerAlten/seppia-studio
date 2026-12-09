#pragma once
// HIP shim for the L0 test harness (host-only test code; device code comes
// from the prebuilt seppia_kernels_*_hip libraries). Maps the small CUDA
// surface the harness uses onto HIP equivalents:
//   - seppia::cuda::{DeviceBuffer,OwnedStream,MappedHost,try_map,check,
//     sync_setup,sync_download} -> seppia::hip:: (core/hip glue, P1.4);
//   - CUDA_CHECK + the runtime-call spelling -> the hip runtime (the
//     hip_compat/ headers, which also stand in for the transitive <cuda_*.h>
//     includes in the production nn/ headers);
//   - __nv_bfloat16 -> __hip_bfloat16 (HIP keeps the CUDA conversion-function
//     names __bfloat162float/__half2float).
// Test-local by design: production code uses core/hip directly.
#include "core/hip/check.h"
#include "core/hip/graph.h"
#include "core/hip/memory.h"
#include "core/hip/stream.h"

#include <hip/hip_runtime.h>

#include "hip_compat/cuda_bf16.h"
#include "hip_compat/cuda_fp16.h"
#include "hip_compat/cuda_runtime_api.h"

#define CUDA_CHECK(expr) ::seppia::cuda::check((expr), #expr, __FILE__, __LINE__)

namespace seppia::cuda {
using hip::DeviceBuffer;
using hip::Event;
using hip::Graph;
using hip::MappedHost;
using hip::OwnedStream;
using hip::check;
using hip::try_map;

inline void sync_setup(hipStream_t stream) { hip::sync_setup(stream); }
inline void sync_download(hipStream_t stream) { hip::sync_download(stream); }
}  // namespace seppia::cuda
