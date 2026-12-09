#pragma once

#include <hip/hip_runtime.h>

// HIP phase 2: tensor-core MMA wrappers are CUDA/PTX (mma.sync, ldmatrix,
// movmatrix) with no AMD equivalents in this codebase, and amdclang++ does
// not define __CUDA_ARCH__ (verified on gfx1100, ROCm 7.16), so the PTX here
// would not compile. TC paths must be gated OFF at call sites
// (SEPPIA_HIP_ENABLE_TC stays undefined); this stub intentionally provides
// nothing, so an ungated TC call site fails loudly instead of misbehaving.
//
// smem_addr() (__cvta_generic_to_shared) has no HIP equivalent and no live
// HIP callers: its users (dense gates/router, moe wgemm) sit behind
// #if __CUDA_ARCH__ >= 900 guards, which are dead on AMD.