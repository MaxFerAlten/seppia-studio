#pragma once

#include "core/hip/check.h"
#include "core/host/check.h"
#include "kernels/common_hip/attr_cache.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace seppia::kernels {
namespace detail {

// HIP/AMD: no shared-memory carveout control and no thread-block clusters.
// The CUDA carveout enum values lined up 1:1 with the attr-cache integers;
// on HIP the carveout/cluster knobs are accepted at the API surface and
// ignored (no-ops) below, while max_dynamic_smem remains real.

inline void apply_cuda_kernel_attr(int, const void* kernel, KernelAttrKind kind, int value) {
    // HIP: only max_dynamic_smem is real; carveout and clusters are no-ops
    // (the carveout attribute exists but is not honored on AMD; clusters
    // do not exist at all).
    if (kind != KernelAttrKind::max_dynamic_smem) return;
    HIP_CHECK(hipFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                                  hipFuncAttributeMaxDynamicSharedMemorySize, value));
}

inline void configure_kernel_attrs(const void* kernel, int smem_bytes, int carveout,
                                   bool non_portable_cluster = false) {
    if (kernel == nullptr) return;
    int dev = 0;
    HIP_CHECK(hipGetDevice(&dev));
    static KernelAttrCache<> cache;
    cache.configure(dev, kernel, smem_bytes, carveout, non_portable_cluster,
                    apply_cuda_kernel_attr);
}

template <int k_cur, int k_max, class Fn>
inline void dispatch_m_step(int m, const char* msg, Fn&& fn) {
    if (m == k_cur) {
        fn(std::integral_constant<int, k_cur>{});
    } else if constexpr (k_cur < k_max) {
        dispatch_m_step<k_cur + 1, k_max>(m, msg, std::forward<Fn>(fn));
    } else {
        SEPPIA_CHECK(false, msg);
    }
}

}  // namespace detail

template <class Fn>
inline void dispatch_bool(bool flag, Fn&& fn) {
    if (flag) fn(std::true_type{});
    else fn(std::false_type{});
}

template <int k_min = 1, int k_max = 8, class Fn>
inline void dispatch_m(int m, const char* msg, Fn&& fn) {
    detail::dispatch_m_step<k_min, k_max>(m, msg, std::forward<Fn>(fn));
}

inline void set_dynamic_smem_once(const void* kernel, std::size_t smem_bytes,
                                  bool max_carveout = false) {
    SEPPIA_CHECK(smem_bytes <= static_cast<std::size_t>((std::numeric_limits<int>::max)()),
                 "set_dynamic_smem_once: smem_bytes exceeds int range");
    (void)max_carveout;  // HIP: carveout is a no-op on AMD.
    detail::configure_kernel_attrs(kernel, static_cast<int>(smem_bytes), detail::k_carveout_unset);
}

template <class Kernel>
inline void set_dynamic_smem_once(Kernel* kernel, std::size_t smem_bytes,
                                  bool max_carveout = false) {
    set_dynamic_smem_once(reinterpret_cast<const void*>(kernel), smem_bytes, max_carveout);
}

inline void set_smem_carveout_once(const void* kernel,
                                   int carveout = detail::k_carveout_default) {
    // HIP: carveout is a no-op on AMD; keep the API so call sites compile.
    (void)carveout;
    detail::configure_kernel_attrs(kernel, -1, detail::k_carveout_unset);
}

template <class Kernel>
inline void set_smem_carveout_once(Kernel* kernel, int carveout = detail::k_carveout_default) {
    set_smem_carveout_once(reinterpret_cast<const void*>(kernel), carveout);
}

inline void set_non_portable_cluster_once(const void* kernel) {
    detail::configure_kernel_attrs(kernel, -1, detail::k_carveout_unset, true);
}

template <class Kernel>
inline void set_non_portable_cluster_once(Kernel* kernel) {
    set_non_portable_cluster_once(reinterpret_cast<const void*>(kernel));
}

}  // namespace seppia::kernels
