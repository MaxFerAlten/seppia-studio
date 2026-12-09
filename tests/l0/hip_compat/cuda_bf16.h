#pragma once
// HIP compat shim — L0 tests only (host-only translation units). The
// production nn/ headers include <cuda_bf16.h> and use __nv_bfloat16. On a
// HIP build, CMake puts this directory on the test targets' include path, so
// this header stands in for the CUDA one. HIP provides the conversion
// functions under their CUDA names (__bfloat162float, __float2bfloat16), so
// only the type name needs an alias. Never used on CUDA builds (the directory
// is not on their include path; the real CUDA header wins there).
#include <hip/hip_bf16.h>

using __nv_bfloat16 = __hip_bfloat16;
