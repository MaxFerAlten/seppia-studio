#pragma once

#include "core/hip/check.h"
#include "core/host/check.h"
#include "core/host/math.h"
#include "kernels/common_hip/convert.cuh"
#include "kernels/common_hip/dispatch.cuh"
#include "kernels/common_hip/l2.cuh"
#include "kernels/common_hip/mma.cuh"
#include "kernels/common_hip/pdl.cuh"
#include "kernels/dense_hip/dense.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace seppia::kernels::dense::detail {

inline constexpr int k_h = 2304;
inline constexpr float k_eps = 1e-6f;
inline constexpr int k_cl = 16;

inline gpu::GatesRouterPath resolve_gates_router_mode(const gpu::Facts& facts,
                                                      const gpu::Paths& paths) noexcept {
    gpu::GatesRouterPath mode = paths.gates_router;
    if (mode == gpu::GatesRouterPath::cluster_reduce && !facts.has_clusters) {
        mode = gpu::GatesRouterPath::non_coop;
    }
    if (mode == gpu::GatesRouterPath::coop_grid && !facts.has_coop_launch) {
        mode = gpu::GatesRouterPath::non_coop;
    }
    return mode;
}

template <bool GlobalCg>
__device__ __forceinline__ void warp_select_top8(int m, const float* __restrict__ logits,
                                                 const float* __restrict__ bias,
                                                 int* __restrict__ idx, float* __restrict__ wts) {
    constexpr int k_exp = 128;
    constexpr int k_tk = 8;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float s[4];
    uint64_t k[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int e = r * 32 + lane;
        // HIP: no __ldcg intrinsic; plain load (the cache hint does not change results).
        const float l = logits[e];
        const float b = __ldg(bias + e);
        s[r] = sigmoid_f32(l);
        const uint32_t o = float_order_key(s[r] + b + 0.0f);
        k[r] = (static_cast<uint64_t>(o) << 7) | static_cast<uint64_t>(k_exp - 1 - e);
    }

    int sel_e = 0;
    float sel_s = 0.0f;
#pragma unroll
    for (int rank = 0; rank < k_tk; ++rank) {
        uint64_t best = k[0] > k[1] ? k[0] : k[1];
        const uint64_t b23 = k[2] > k[3] ? k[2] : k[3];
        if (b23 > best) best = b23;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t other = __shfl_xor_sync(0xFFFFFFFFull, best, off);
            if (other > best) best = other;
        }
        const int win_e = (k_exp - 1) - static_cast<int>(best & 127u);
        const int win_lane = win_e & 31;
        const int win_slot = win_e >> 5;
        float my_s = s[0];
        if (win_slot == 1) my_s = s[1];
        else if (win_slot == 2) my_s = s[2];
        else if (win_slot == 3) my_s = s[3];
        if (lane == win_lane) {
            if (win_slot == 0) k[0] = 0ULL;
            else if (win_slot == 1) k[1] = 0ULL;
            else if (win_slot == 2) k[2] = 0ULL;
            else k[3] = 0ULL;
        }
        const float win_s = __shfl_sync(0xFFFFFFFFull, my_s, win_lane);
        if (lane == rank) {
            sel_e = win_e;
            sel_s = win_s;
        }
    }

    if (lane < k_tk) {
        float sum = sel_s;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFull, sum, off);
        idx[m * k_tk + lane] = sel_e;
        wts[m * k_tk + lane] = sel_s / (sum + 1e-20f) * 8.0f;
    }
}

constexpr std::size_t gates_down_bytes(int max_m) noexcept {
    return math::align_up(static_cast<std::size_t>(k_max_gates) * max_m * k_gate_rank * sizeof(float),
                          std::size_t{256});
}

constexpr std::size_t gates_ss_bytes(int max_m) noexcept {
    return math::align_up(static_cast<std::size_t>(k_max_gates) * k_cl * max_m * sizeof(float),
                          std::size_t{256});
}

constexpr std::size_t gates_gated_bytes(int max_m) noexcept {
    return math::align_up(static_cast<std::size_t>(k_max_gates) * max_m * k_h * sizeof(float),
                          std::size_t{256});
}

constexpr std::size_t router_logits_bytes(int max_m, int experts = 128) noexcept {
    return math::align_up(static_cast<std::size_t>(max_m) * static_cast<std::size_t>(experts) *
                              sizeof(float),
                          std::size_t{256});
}

constexpr std::size_t dense_scratch_bytes(int max_m, int experts = 128) noexcept {
    const std::size_t g_bytes =
        gates_down_bytes(max_m) + gates_ss_bytes(max_m) + gates_gated_bytes(max_m);
    const std::size_t r_bytes = router_logits_bytes(max_m, experts);
    return g_bytes > r_bytes ? g_bytes : r_bytes;
}

constexpr std::size_t dense_counter_bytes() noexcept {
    return std::size_t{256};
}

__host__ __device__ constexpr int pow2_ceil(int n) noexcept {
    return n <= 1 ? 1 : 2 * pow2_ceil((n + 1) / 2);
}

// Recursive template stages prevent nvcc from spilling t[P] to local memory when P >= 16.
// HIP: shuffle masks are 64-bit (HIP static_asserts sizeof(mask)==8; wave32 uses
// the low 32 bits). Values are unchanged from the CUDA originals.
template <int O, int P>
__device__ __forceinline__ void transpose_stage(float (&t)[P], uint64_t mask, int lane) {
    if constexpr (O >= 1) {
        const bool up = (lane & O) != 0;
#pragma unroll
        for (int i = 0; i < O; ++i) {
            const float send = up ? t[i] : t[i + O];
            const float keep = up ? t[i + O] : t[i];
            t[i] = keep + __shfl_xor_sync(mask, send, O);
        }
        transpose_stage<O / 2>(t, mask, lane);
    }
}

template <int Lanes, int N>
__device__ __forceinline__ float reduce_scatter(const float (&in)[N]) {
    constexpr int k_pow2 = pow2_ceil(N);
    static_assert(k_pow2 <= Lanes);
    const uint64_t mask = lane_group_mask<Lanes>();
    const int lane = threadIdx.x & 31;
    float t[k_pow2];
#pragma unroll
    for (int i = 0; i < k_pow2; ++i) t[i] = i < N ? in[i] : 0.0f;
#pragma unroll
    for (int o = Lanes / 2; o >= k_pow2; o >>= 1) {
#pragma unroll
        for (int i = 0; i < k_pow2; ++i) t[i] += __shfl_xor_sync(mask, t[i], o);
    }
    transpose_stage<k_pow2 / 2>(t, mask, lane);
    return t[0];
}

template <int N>
__host__ __device__ constexpr int block_sum_slots() noexcept {
    return N < 6 ? N : 32;
}

template <int N>
__device__ __forceinline__ void reduce_to_smem(const float (&in)[N], float* scratch, int warp,
                                               int lane) {
    static_assert(N <= 32);
    if constexpr (N < 6) {
        float vals[N];
#pragma unroll
        for (int i = 0; i < N; ++i) vals[i] = group_reduce_sum<32>(in[i]);
        if (lane < N) {
            float mine = vals[0];
#pragma unroll
            for (int i = 1; i < N; ++i) mine = (lane == i) ? vals[i] : mine;
            scratch[warp * 32 + lane] = mine;
        }
    } else {
        const float part = reduce_scatter<32, N>(in);
        if (lane < pow2_ceil(N)) scratch[warp * 32 + lane] = part;
    }
    __syncthreads();
}

template <int N, int Nw>
__device__ __forceinline__ void block_sum_bcast(float (&v)[N], float* scratch) {
    const int lane = threadIdx.x & 31;
    reduce_to_smem<N>(v, scratch, threadIdx.x >> 5, lane);
    float s = 0.0f;
    if (lane < N) {
#pragma unroll
        for (int w = 0; w < Nw; ++w) s += scratch[w * 32 + lane];
    }
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = __shfl_sync(0xFFFFFFFFull, s, i);
}

#if __CUDA_ARCH__ >= 900
__device__ __forceinline__ void cluster_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t dsmem_remote(uint32_t addr, int rank) {
    uint32_t o;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(addr), "r"(rank));
    return o;
}

__device__ __forceinline__ void dsmem_st_async4(uint32_t addr, float4 v, uint32_t mb) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"
                 :: "r"(addr), "r"(__float_as_uint(v.x)), "r"(__float_as_uint(v.y)),
                    "r"(__float_as_uint(v.z)), "r"(__float_as_uint(v.w)), "r"(mb)
                 : "memory");
}

__device__ __forceinline__ void dsmem_mb_init(uint32_t mb) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
}

__device__ __forceinline__ void dsmem_fence_mb_init() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void dsmem_mb_expect(uint32_t mb, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(bytes) : "memory");
}

__device__ __forceinline__ void dsmem_mb_wait(uint32_t mb) {
    asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n @!p bra W;\n}"
                 :: "r"(mb)
                 : "memory");
}
#endif

// HIP: thread-block clusters and PDL (programmatic stream serialization) do not
// exist on AMD; cluster_dim/use_pdl are accepted at the API surface and ignored.
// max_dynamic_smem remains real. coop=true keeps the cooperative launch that the
// cg::this_grid().sync() kernels (gates non-cluster path) require.
template <class... KArgs, class... Args>
void launch_dense(void (*kernel)(KArgs...), dim3 grid, int block, std::size_t smem_bytes,
                  int cluster_dim, bool coop, bool use_pdl, hipStream_t stream, Args&&... args) {
    (void)cluster_dim;
    (void)use_pdl;
    if (smem_bytes > 0) {
        HIP_CHECK(hipFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                      hipFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(smem_bytes)));
    }
    if (coop) {
        // The runtime copies argument values from these pointers at launch time;
        // source objects may be const (e.g. gates passes a const GateKernelArgs&).
        void* arg_list[] = {const_cast<void*>(static_cast<const void*>(std::addressof(args)))...};
        HIP_CHECK(hipLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), grid,
                                             dim3(static_cast<unsigned>(block)), arg_list,
                                             smem_bytes, stream));
    } else {
        kernel<<<grid, dim3(static_cast<unsigned>(block)), smem_bytes, stream>>>(
            std::forward<Args>(args)...);
        HIP_CHECK(hipGetLastError());
    }
}

}  // namespace seppia::kernels::dense::detail
