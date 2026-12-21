// LOCAL EDITOR SHIM — NOT part of any build, never included by real code.
//
// On editing machines without a CUDA toolkit, clangd cannot resolve
// <cuda_runtime.h>/<cuda_bf16.h>. Backend-agnostic host code (src/nn,
// src/models, src/serve, ...) still references a small CUDA type/function
// surface transitively (seam types + a few runtime calls), which makes
// clangd flood those files with false errors. This header provides
// PARSE-ONLY stand-ins so those files can be checked locally; it is
// force-included via .clangd (CompileFlags.Add: -include) on such machines
// only (see .clangd.example).
//
// Rules:
//  - Nothing here is ever compiled into a binary. The real compile gate is
//    a build on a machine that has the toolchain (CUDA=ON / HIP=ON).
//  - Function declarations are variadic on purpose: the goal is zero FALSE
//    errors locally, not argument checking (the server build does that).
//    Return types are kept truthful where host code uses the result.
//  - If host code starts referencing a new CUDA identifier, extend this file
//    (or, for whole CUDA-only areas, prefer .clangd suppression).
#pragma once

#include <cstddef>

// --- error / stream / graph opaque types -----------------------------------
using cudaError_t = int;
enum cudaError {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
};

struct CUstream_st;
using cudaStream_t = CUstream_st*;

struct CUgraph_st;
using cudaGraph_t = CUgraph_st*;
struct CUgraphExec_st;
using cudaGraphExec_t = CUgraphExec_st*;
struct CUgraphNode_st;
using cudaGraphNode_t = CUgraphNode_st*;

struct CUevent_st;
using cudaEvent_t = CUevent_st*;
// Flag values are parse stand-ins; only their identifiers matter locally.
enum cudaEventFlag {
    cudaEventDefault = 0,
    cudaEventBlockingSync = 1,
    cudaEventDisableTiming = 2,
    cudaEventInterprocess = 4,
};

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
};

enum cudaStreamCaptureMode {
    cudaStreamCaptureModeGlobal = 0,
    cudaStreamCaptureModeThreadLocal = 1,
    cudaStreamCaptureModeRelaxed = 2,
};

enum cudaStreamCaptureStatus {
    cudaStreamCaptureStatusNone = 0,
    cudaStreamCaptureStatusActive = 1,
    cudaStreamCaptureStatusInvalidated = 2,
};

enum cudaMemoryType {
    cudaMemoryTypeUnregistered = 0,
    cudaMemoryTypeHost = 1,
    cudaMemoryTypeDevice = 2,
};

struct cudaPointerAttributes {
    // Older CUDA named the field `type`, newer `memoryType`; the code uses
    // `type` (src/nn/embedding.cpp). Anonymous union accepts both spellings.
    union {
        cudaMemoryType memoryType;
        cudaMemoryType type;
    };
    int deviceIndex;
    void* devicePointer;
    void* hostPointer;
};

// --- launch geometry --------------------------------------------------------
struct dim3 {
    unsigned int x, y, z;
    dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1)
        : x(x_), y(y_), z(z_) {}
};

// --- numeric types (layout-irrelevant parse stand-ins) ----------------------
struct __nv_bfloat16 {
    unsigned short __x;
};
struct __nv_bfloat162 {
    __nv_bfloat16 x, y;
};
// Raw fp16 bit storage (real CUDA: cuda_fp16.h; member `x` matches).
// The L0 gdn test round-trips fp16 through it.
struct __half_raw {
    unsigned short x;
};
struct __half {
    unsigned short __x;
    __half() = default;
    __half(__half_raw r) : __x(r.x) {}
    operator __half_raw() const { return __half_raw{__x}; }
};
struct __half2 {
    __half x, y;
};

// Conversion helpers used by the L0 test harness (real CUDA: inline in
// <cuda_bf16.h>/<cuda_fp16.h>). Declaration-only; the return types are
// truthful because host code consumes the results.
float __bfloat162float(__nv_bfloat16);
float __half2float(__half);
__half __float2half_rn(float);

// Toolkit version guard identifier used by a few host #ifs. Value is
// arbitrary-but-plausible; it only steers local preprocessor branches.
#ifndef CUDART_VERSION
#define CUDART_VERSION 12060
#endif

// --- runtime functions (declarations only; variadic = no local arg checking) -
extern "C" {
cudaError_t cudaMemcpy(...);
cudaError_t cudaMemcpyAsync(...);
cudaError_t cudaMemcpy2DAsync(...);
cudaError_t cudaMemsetAsync(...);
cudaError_t cudaMemset(...);
cudaError_t cudaMemGetInfo(...);
cudaError_t cudaGetLastError(...);
cudaError_t cudaPeekAtLastError(...);
cudaError_t cudaGetDeviceCount(...);
cudaError_t cudaSetDevice(...);
cudaError_t cudaStreamSynchronize(...);
const char* cudaGetErrorName(...);
const char* cudaGetErrorString(...);
cudaError_t cudaDeviceSetLimit(...);
cudaError_t cudaDeviceGetStreamPriorityRange(...);
cudaError_t cudaStreamCreate(...);
cudaError_t cudaStreamCreateWithPriority(...);
cudaError_t cudaStreamDestroy(...);
cudaError_t cudaStreamGetPriority(...);
cudaError_t cudaPointerGetAttributes(...);
cudaError_t cudaStreamBeginCapture(...);
cudaError_t cudaStreamEndCapture(...);
cudaError_t cudaStreamGetCaptureInfo(...);
cudaError_t cudaGraphInstantiate(...);
cudaError_t cudaGraphLaunch(...);
cudaError_t cudaGraphDestroy(...);
cudaError_t cudaGraphExecDestroy(...);
cudaError_t cudaEventCreate(...);
cudaError_t cudaEventCreateWithFlags(...);
cudaError_t cudaEventDestroy(...);
cudaError_t cudaEventRecord(...);
cudaError_t cudaEventSynchronize(...);
cudaError_t cudaEventQuery(...);
cudaError_t cudaEventElapsedTime(...);
}  // extern "C"