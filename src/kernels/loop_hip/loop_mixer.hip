#include "kernels/loop_hip/loop_mixer.h"

#include "core/hip/check.h"
#include "core/host/math.h"
#include "kernels/common_hip/convert.cuh"

#include <hip/hip_runtime.h>

#include <cstddef>

namespace seppia::kernels::loop {
namespace {

constexpr int k_threads = 256;

// dn[t, k] = (m_prev - h) * rsqrt(mean((m_prev - h)^2) + eps) * norm[k]
// One RMS over the whole hidden width. Launch: grid(tokens), block(k_threads).
__global__ void __launch_bounds__(k_threads)
mixer_norm_kernel(const float* __restrict__ h, const float* __restrict__ m_prev,
                  const float* __restrict__ norm, float* __restrict__ dn, int hidden,
                  float eps) {
    __shared__ float sm[k_threads / 32];
    const std::size_t base = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(hidden);
    const int stride = static_cast<int>(blockDim.x);

    float ss = 0.0f;
    for (int k = static_cast<int>(threadIdx.x); k < hidden; k += stride) {
        const float d = m_prev[base + k] - h[base + k];
        ss = fmaf(d, d, ss);
    }
    const float inv =
        rsqrtf(seppia::kernels::block_reduce_sum_256(ss, sm) / static_cast<float>(hidden) + eps);

    for (int k = static_cast<int>(threadIdx.x); k < hidden; k += stride) {
        const float d = m_prev[base + k] - h[base + k];
        dn[base + k] = d * inv * norm[k];
    }
}

// tmp[t, r] = sum_k dn[t, k] * mix_a[r, k]. Launch: grid(rank, tokens), block(k_threads).
__global__ void __launch_bounds__(k_threads)
mixer_proj_a_kernel(const float* __restrict__ dn, const float* __restrict__ mix_a,
                    float* __restrict__ tmp, int hidden, int rank) {
    __shared__ float sm[k_threads / 32];
    const int r = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const float* xr = dn + static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden);
    const float* ar = mix_a + static_cast<std::size_t>(r) * static_cast<std::size_t>(hidden);

    float s = 0.0f;
    for (int k = static_cast<int>(threadIdx.x); k < hidden; k += static_cast<int>(blockDim.x)) {
        s = fmaf(xr[k], ar[k], s);
    }
    s = seppia::kernels::block_reduce_sum_256(s, sm);
    if (threadIdx.x == 0) {
        tmp[static_cast<std::size_t>(t) * static_cast<std::size_t>(rank) + r] = s;
    }
}

__global__ void mixer_silu_kernel(float* __restrict__ v, int n) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (i >= n) return;
    const float a = v[i];
    v[i] = a / (1.0f + expf(-a));
}

// h[t, j] += gate[j] * sum_r tmp[t, r] * mix_b[j, r]. Launch: grid(ceil(hidden/k_threads),
// tokens), block(k_threads).
__global__ void mixer_add_kernel(const float* __restrict__ tmp, const float* __restrict__ mix_b,
                                 const float* __restrict__ gate, float* __restrict__ h,
                                 int hidden, int rank) {
    const int j = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (j >= hidden) return;
    const float* tr = tmp + static_cast<std::size_t>(t) * static_cast<std::size_t>(rank);
    const float* br = mix_b + static_cast<std::size_t>(j) * static_cast<std::size_t>(rank);

    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc = fmaf(tr[r], br[r], acc);
    h[static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden) + j] += gate[j] * acc;
}

__global__ void cvt_bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out,
                                       int n) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (i >= n) return;
    out[i] = seppia::kernels::bf16_bits_to_f32(in[i]);
}

__global__ void cvt_f32_to_bf16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out,
                                       int n) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (i >= n) return;
    out[i] = seppia::kernels::f32_to_bf16_bits(in[i]);
}

}  // namespace

void cross_pass_mixer(float* h, const float* m_prev, const float* norm, const float* gate,
                      const float* mix_a, const float* mix_b, int tokens, int hidden, int rank,
                      float eps, float* scratch, hipStream_t stream) {
    if (tokens <= 0 || hidden <= 0 || rank <= 0 || h == nullptr || m_prev == nullptr ||
        scratch == nullptr) {
        return;
    }

    float* dn = scratch;
    float* tmp = scratch + static_cast<std::size_t>(tokens) * static_cast<std::size_t>(hidden);

    mixer_norm_kernel<<<tokens, k_threads, 0, stream>>>(h, m_prev, norm, dn, hidden, eps);
    HIP_CHECK(hipGetLastError());

    const dim3 proj_grid(static_cast<unsigned>(rank), static_cast<unsigned>(tokens));
    mixer_proj_a_kernel<<<proj_grid, k_threads, 0, stream>>>(dn, mix_a, tmp, hidden, rank);
    HIP_CHECK(hipGetLastError());

    const int low_rank = tokens * rank;
    mixer_silu_kernel<<<math::ceil_div(low_rank, k_threads), k_threads, 0, stream>>>(tmp,
                                                                                     low_rank);
    HIP_CHECK(hipGetLastError());

    const dim3 add_grid(static_cast<unsigned>(math::ceil_div(hidden, k_threads)),
                        static_cast<unsigned>(tokens));
    mixer_add_kernel<<<add_grid, k_threads, 0, stream>>>(tmp, mix_b, gate, h, hidden, rank);
    HIP_CHECK(hipGetLastError());
}

void cvt_bf16_to_f32(const __hip_bfloat16* in, float* out, int n, hipStream_t stream) {
    if (n <= 0 || in == nullptr || out == nullptr) return;
    cvt_bf16_to_f32_kernel<<<math::ceil_div(n, k_threads), k_threads, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(in), out, n);
    HIP_CHECK(hipGetLastError());
}

void cvt_f32_to_bf16(const float* in, __hip_bfloat16* out, int n, hipStream_t stream) {
    if (n <= 0 || in == nullptr || out == nullptr) return;
    cvt_f32_to_bf16_kernel<<<math::ceil_div(n, k_threads), k_threads, 0, stream>>>(
        in, reinterpret_cast<uint16_t*>(out), n);
    HIP_CHECK(hipGetLastError());
}

}  // namespace seppia::kernels::loop
