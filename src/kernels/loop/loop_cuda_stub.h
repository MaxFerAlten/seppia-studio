#pragma once

// CUDA-side declarations of the loop (T>1) kernel API.
//
// The real loop kernels live in src/kernels/loop_hip/ (HIP-only). The CUDA
// backend does not implement them (no CUDA loop hardware in this fork; upstream
// adds CUDA loop post-publication). This header lets the shared model sources
// (qwen4_forward.cpp) compile against the same kernels::loop API on CUDA; the
// definitions in loop_cuda_stub.cpp fail loud if ever reached. Loop is inert on
// CUDA: make_runtime_config drops the loop fields and throws on a loop request,
// so loop_active_ stays false and no stub below is ever called.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace seppia::kernels::loop {

constexpr float kMixerEps = 1e-6f;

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