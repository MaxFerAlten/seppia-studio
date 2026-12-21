#pragma once

// CUDA declarations for the HIP-only loop (T>1) kernels; stubs fail loud, loop is inert on CUDA.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace seppia::kernels::loop {

constexpr float k_mixer_eps = 1e-6f;

void cvt_bf16_to_f32(const __nv_bfloat16* in, float* out, int n, cudaStream_t stream = nullptr);
void cvt_f32_to_bf16(const float* in, __nv_bfloat16* out, int n, cudaStream_t stream = nullptr);

// Shapes: x [tokens, in_dim]; a [rank, in_dim]; b [out_dim, rank]; y [tokens, out_dim]
// in/out; flag [tokens] or nullptr; tmp_scratch holds tokens*rank floats.
void lora_delta(const float* x, const float* a, const float* b, float* y, int tokens, int in_dim,
                int out_dim, int rank, const float* flag, float cd, float* tmp_scratch,
                cudaStream_t stream = nullptr);

void cross_pass_mixer(float* h, const float* m_prev, const float* norm, const float* gate,
                      const float* mix_a, const float* mix_b, int tokens, int hidden, int rank,
                      float eps, float* scratch, cudaStream_t stream = nullptr);

}  // namespace seppia::kernels::loop
