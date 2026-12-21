#pragma once
// HIP compat shim — L0 tests only. Stand-in for <cuda_fp16.h>: HIP defines
// __half and __half2float under the same names, so this is a pure forward.
// (See cuda_bf16.h for why this directory exists.)
#include <hip/hip_fp16.h>
