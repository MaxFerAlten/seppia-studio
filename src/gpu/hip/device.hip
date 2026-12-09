#include "seppia/gpu.h"

#include "core/hip/check.h"
#include "core/host/os.h"
#include "gpu/hip/hip_facts.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace seppia::gpu {

Facts read(int device_index) {
    // TODO(verify): versioned soname (libamdhip64.so.N) for the host distro.
    static const bool has_runtime =
        os::open_library({"amdhip64.dll", "libamdhip64.so"}) != nullptr;
    if (!has_runtime) throw std::runtime_error("gpu::read: AMD HIP runtime not found");
    int count = 0;
    HIP_CHECK(hipGetDeviceCount(&count));
    if (count <= 0) throw std::runtime_error("gpu::read: no HIP devices available");
    if (device_index < 0 || device_index >= count) {
        throw std::invalid_argument("gpu::read: device index " + std::to_string(device_index) +
                                    " out of range [0, " + std::to_string(count) + ")");
    }
    HIP_CHECK(hipSetDevice(device_index));

    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, device_index));

    Facts f{};
    const std::size_t name_len = std::min(std::strlen(prop.name), f.name.size() - 1);
    std::memcpy(f.name.data(), prop.name, name_len);
    f.name[name_len] = '\0';

    // gfx1100 has no CUDA compute capability; the pseudo-CC keeps the shared
    // seams on their conservative branches (see hip_facts.h).
    f.cc_major = hip::k_gfx1100_cc_major;
    f.cc_minor = hip::k_gfx1100_cc_minor;

    // Verified on gfx1100 (hip_facts_probe, ROCm 7.16): HIP reports the engine
    // count here — 48 = 96 CU / 2 (kfd: simd_count=192, simd_per_cu=2; an engine
    // is 2 CU = 4 SIMD = 128 lanes = 2048 threads). The occupancy API shares
    // this unit, so facts.sms pairs consistently with cached_occupancy_blocks
    // (sms x blocks_per_engine = total block slots). rocminfo's 96 counts CUs.
    f.sms = prop.multiProcessorCount;

    // Verified on gfx1100: sharedMemPerBlock/Optin = 64 KiB, per-SM = 128 KiB,
    // l2CacheSize = 6 MiB (the real L2; the 96 MB Infinity Cache is not
    // reported), clockRate = 2.526 GHz core.
    f.smem_per_sm_bytes = static_cast<int>(prop.sharedMemPerMultiprocessor);
    f.smem_block_bytes = static_cast<int>(prop.sharedMemPerBlock);
    f.smem_block_optin_bytes = static_cast<int>(prop.sharedMemPerBlockOptin);

    if (prop.clockRate > 0) {
        f.sm_clock_khz = prop.clockRate;
    }

    const int mem_clock_khz = prop.memoryClockRate;
    const int bus_width_bits = prop.memoryBusWidth;
    if (mem_clock_khz > 0 && bus_width_bits > 0) {
        // Calibrated on gfx1100/ROCm 7.16 (hip_facts_probe): memoryClockRate is
        // reported at half the GDDR6 transfer clock (1249 MHz vs the 2.5 GHz
        // effective), so the factor is 16, not the CUDA-style 2:
        // 1249 MHz x 16 x 384 bit / 8 = 959 GB/s ~= the 960 GB/s spec.
        // TODO(phase-3): re-verify the factor for RDNA4/GDDR7 and prefer an
        // empirical bandwidth measurement once a benchmark window exists.
        f.mem_bw_gbps = (static_cast<std::size_t>(mem_clock_khz) * 16ULL *
                         static_cast<std::size_t>(bus_width_bits) / 8ULL) /
                        1000000ULL;
    }

    f.l2_bytes = prop.l2CacheSize > 0 ? static_cast<std::size_t>(prop.l2CacheSize) : 0;
    f.vram_bytes = prop.totalGlobalMem;

    // TODO(verify): runtime/driver version encoding vs the CUDA scheme these
    // fields assume (major*1000 + minor*10); hipRuntimeGetVersion/
    // hipDriverGetVersion verified callable in ROCm 7.16. Informational only:
    // the l2_hints_off_reason runtime/driver branches are unreachable on HIP
    // (has_l2_hints_compiled == false below).
    HIP_CHECK(hipRuntimeGetVersion(&f.cuda_runtime_version));
    HIP_CHECK(hipDriverGetVersion(&f.cuda_driver_version));

    // cuda_toolkit_version stays 0 on HIP: it is a CUDA-specific field, and
    // feeding the HIP version into it made doctor print "built with CUDA
    // 7.16, needs 13.4+" (see common_hip/l2.hip cuda_toolkit_version).

    // gfx1100 phase-0 verified (ROCm 7.16): the CUDA-only features are not
    // ported; L2-hint kernels are CUDA-only and seppia_gpu_hip does not link them.
    f.has_fp8 = false;
    f.has_clusters = false;
    f.has_pdl = false;
    f.has_l2_hints_compiled = false;
    f.has_l2_evict_first = false;
    f.has_coop_launch = false;
    f.has_graph_conditionals = false;
    f.has_block_scaled_mma = false;

    return f;
}

}  // namespace seppia::gpu