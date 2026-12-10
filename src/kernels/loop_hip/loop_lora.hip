#include "kernels/loop_hip/loop_lora.h"

#include "core/hip/check.h"
#include "core/host/math.h"
#include "kernels/common_hip/convert.cuh"

#include <hip/hip_runtime.h>

#include <cstddef>

namespace seppia::kernels::loop {
namespace {

constexpr int k_threads = 256;

// tmp[t, r] = sum_k x[t, k] * a[r, k]. Launch: grid(rank, tokens), block(k_threads).
__global__ void __launch_bounds__(k_threads)
lora_proj_a_kernel(const float* __restrict__ x, const float* __restrict__ a,
                   float* __restrict__ tmp, int in_dim, int rank) {
    __shared__ float sm[k_threads / 32];
    const int r = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const float* xr = x + static_cast<std::size_t>(t) * static_cast<std::size_t>(in_dim);
    const float* ar = a + static_cast<std::size_t>(r) * static_cast<std::size_t>(in_dim);

    float s = 0.0f;
    for (int k = static_cast<int>(threadIdx.x); k < in_dim; k += static_cast<int>(blockDim.x)) {
        s = fmaf(xr[k], ar[k], s);
    }
    s = seppia::kernels::block_reduce_sum_256(s, sm);
    if (threadIdx.x == 0) {
        tmp[static_cast<std::size_t>(t) * static_cast<std::size_t>(rank) + r] = s;
    }
}

// tmp[t, :] *= cd where flag[t] > 0.5. Launch: ceil(tokens * rank / k_threads) blocks.
__global__ void __launch_bounds__(k_threads)
lora_scale_flag_kernel(float* __restrict__ tmp, int rank, int rows,
                       const float* __restrict__ flag, float cd) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    if (i >= rows * rank) return;
    if (flag[i / rank] > 0.5f) tmp[i] *= cd;
}

// y[t, o] += sum_r tmp[t, r] * b[o, r]. Launch: grid(ceil(out_dim/k_threads), tokens).
__global__ void __launch_bounds__(k_threads)
lora_proj_b_add_kernel(const float* __restrict__ tmp, const float* __restrict__ b,
                       float* __restrict__ y, int out_dim, int rank) {
    const int o = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (o >= out_dim) return;
    const float* tr = tmp + static_cast<std::size_t>(t) * static_cast<std::size_t>(rank);
    const float* br = b + static_cast<std::size_t>(o) * static_cast<std::size_t>(rank);

    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc = fmaf(tr[r], br[r], acc);
    y[static_cast<std::size_t>(t) * static_cast<std::size_t>(out_dim) + o] += acc;
}

}  // namespace

void lora_delta(const float* x, const float* a, const float* b, float* y, int tokens, int in_dim,
                int out_dim, int rank, const float* flag, float cd, float* tmp_scratch,
                hipStream_t stream) {
    if (tokens <= 0 || in_dim <= 0 || out_dim <= 0 || rank <= 0 || x == nullptr ||
        a == nullptr || b == nullptr || y == nullptr || tmp_scratch == nullptr) {
        return;
    }

    const dim3 proj_a_grid(static_cast<unsigned>(rank), static_cast<unsigned>(tokens));
    lora_proj_a_kernel<<<proj_a_grid, k_threads, 0, stream>>>(x, a, tmp_scratch, in_dim, rank);
    HIP_CHECK(hipGetLastError());

    if (flag != nullptr && cd != 1.0f) {
        const int low_rank = tokens * rank;
        lora_scale_flag_kernel<<<math::ceil_div(low_rank, k_threads), k_threads, 0, stream>>>(
            tmp_scratch, rank, tokens, flag, cd);
        HIP_CHECK(hipGetLastError());
    }

    const dim3 proj_b_grid(static_cast<unsigned>(math::ceil_div(out_dim, k_threads)),
                           static_cast<unsigned>(tokens));
    lora_proj_b_add_kernel<<<proj_b_grid, k_threads, 0, stream>>>(tmp_scratch, b, y, out_dim,
                                                                  rank);
    HIP_CHECK(hipGetLastError());
}

}  // namespace seppia::kernels::loop
