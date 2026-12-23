#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::norm {

void rms_norm(const __hip_bfloat16* x, const __hip_bfloat16* weight, int rows, int cols, float eps, __hip_bfloat16* out,
              hipStream_t stream);
void rms_norm(const __half* x, const __half* weight, int rows, int cols, float eps, __half* out, hipStream_t stream);
void rms_norm(const __hip_bfloat16* x, const float* weight, int rows, int cols, float eps, __hip_bfloat16* out,
              hipStream_t stream);
void rms_norm(const __half* x, const float* weight, int rows, int cols, float eps, __half* out, hipStream_t stream);

void layer_norm(const __hip_bfloat16* x, const __hip_bfloat16* weight, const __hip_bfloat16* bias, int rows, int cols,
                float eps, __hip_bfloat16* out, hipStream_t stream);
void layer_norm(const __hip_bfloat16* x, const __half* weight, const __half* bias, int rows, int cols, float eps,
                __hip_bfloat16* out, hipStream_t stream);
void layer_norm(const __hip_bfloat16* x, const float* weight, const float* bias, int rows, int cols, float eps,
                __hip_bfloat16* out, hipStream_t stream);
void layer_norm(const __half* x, const __hip_bfloat16* weight, const __hip_bfloat16* bias, int rows, int cols, float eps,
                __half* out, hipStream_t stream);
void layer_norm(const __half* x, const __half* weight, const __half* bias, int rows, int cols, float eps, __half* out,
                hipStream_t stream);
void layer_norm(const __half* x, const float* weight, const float* bias, int rows, int cols, float eps, __half* out,
                hipStream_t stream);
void layer_norm(const float* x, const __hip_bfloat16* weight, const __hip_bfloat16* bias, int rows, int cols, float eps,
                float* out, hipStream_t stream);
void layer_norm(const float* x, const __half* weight, const __half* bias, int rows, int cols, float eps, float* out,
                hipStream_t stream);
void layer_norm(const float* x, const float* weight, const float* bias, int rows, int cols, float eps, float* out,
                hipStream_t stream);

void add_inplace(__hip_bfloat16* dst, const __hip_bfloat16* src, std::size_t count, hipStream_t stream);
void add_f32_to_bf16(__hip_bfloat16* dst, const float* src, std::size_t count, hipStream_t stream);
void f32_to_bf16(const float* src, __hip_bfloat16* dst, std::size_t count, hipStream_t stream);
void bf16_to_f32(const __hip_bfloat16* src, float* dst, std::size_t count, hipStream_t stream);
void add_bias(__hip_bfloat16* y, const __hip_bfloat16* bias, int rows, int cols, hipStream_t stream);

void gelu_tanh(__hip_bfloat16* x, std::size_t count, hipStream_t stream);
void gelu_tanh(float* x, std::size_t count, hipStream_t stream);
void gelu_exact(__hip_bfloat16* x, std::size_t count, hipStream_t stream);
void gelu_exact(float* x, std::size_t count, hipStream_t stream);
void silu(__hip_bfloat16* x, std::size_t count, hipStream_t stream);
void silu(float* x, std::size_t count, hipStream_t stream);
void squared_relu_tanh(__hip_bfloat16* x, std::size_t count, float clamp, hipStream_t stream);
void squared_relu_tanh(float* x, std::size_t count, float clamp, hipStream_t stream);
void squared_relu_tanh_to_q8_1(__hip_bfloat16* x, int rows, int cols, float clamp, int32_t* q8_qs,
                               float* q8_ds, bool needs_sum, hipStream_t stream);
void swiglu(const __hip_bfloat16* x, __hip_bfloat16* out, int rows, int cols, hipStream_t stream);
void swiglu(const float* x, float* out, int rows, int cols, hipStream_t stream);
void swiglu_split(const __hip_bfloat16* gate, const __hip_bfloat16* up, __hip_bfloat16* out, std::size_t count,
                  hipStream_t stream);
void swiglu_split(const float* gate, const float* up, float* out, std::size_t count, hipStream_t stream);

}
