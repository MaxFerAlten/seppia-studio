#pragma once

// HIP-side Facts policy for the fork's AMD backend (gfx1100/RDNA3 first).
// The shared seams (include/seppia/gpu_facts.h, src/gpu/host/profile.cpp) are
// backend-agnostic; the CUDA-specific remapping that read() needs lives here.

namespace seppia::gpu::hip {

// RDNA3 has no CUDA compute capability. The shared seams branch on cc():
// preset detection matches 86/89/120, fused_persistent needs >= 90, pinned_algo
// needs == 89. This pseudo-CC sits below every threshold and matches no NVIDIA
// preset, keeping default_paths()/is_supported() on the conservative set
// (atomic_reduce, cuda_core, split_k, bf16_dequant, heuristic, whole_chunk,
// non_coop, l2 off, pdl off).
// Verified on gfx1100 (hip_facts_probe, ROCm 7.16): hipDeviceProp_t.major/minor
// report 11.0 — ROCm's gfx-series mapping, NOT a CUDA compute capability.
// Used raw it would give cc()=110 >= 90 and wrongly enable the CC90+ paths
// (fused_persistent etc.), so this pseudo-CC override is load-bearing.
// Revisit for RDNA4 (gfx12xx).
constexpr int k_gfx1100_cc_major = 7;
constexpr int k_gfx1100_cc_minor = 5;

}  // namespace seppia::gpu::hip