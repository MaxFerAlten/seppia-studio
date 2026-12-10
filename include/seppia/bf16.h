#pragma once

// HIP/CUDA bfloat16 + float16 type seam (fork: AMD RDNA3 port, P3.2b).
//
// WHY this shim exists: the host-side nn/model code is written against the
// CUDA scalar types __nv_bfloat16 / __half, used as template arguments,
// pointers, sizeof and Ctx::alloc<T> — never as device intrinsics on the
// host (the bf16 conversion intrinsics live only in device code, i.e. the
// *_hip kernel libraries). ROCm provides __half (via <hip/hip_fp16.h>) but
// does NOT provide __nv_bfloat16: there is no cuda_bf16.h compatibility
// header, and <hip/hip_bf16.h> defines __hip_bfloat16 without aliasing the
// __nv_ name (verified on the build server). Under SEPPIA_HIP_BACKEND we
// therefore alias the CUDA names onto the ROCm ones so the untouched host
// code compiles against either backend.
//
// NOTE on reserved identifiers: __nv_bfloat16 / __half have leading
// underscores, which the C++ standard formally reserves. Aliasing them here
// is a deliberate, standard portability-shim technique (the same trick the
// CUDA<->HIP portability layer uses), scoped strictly behind
// SEPPIA_HIP_BACKEND and confined to this one header. The CUDA branch
// aliases nothing — it just pulls in the native CUDA headers, so a CUDA
// build is unchanged.
//
// Kernel launchers already take opaque void* + seppia::Stream (e.g.
// kernels::blas::bf16_gemm), so no typed-pointer bridging is needed here;
// device-side bf16 intrinsics are ported separately in the *_hip kernel
// libraries (P3.2c/P3.2d), not through this host seam.
#if defined(SEPPIA_HIP_BACKEND) && SEPPIA_HIP_BACKEND
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif
