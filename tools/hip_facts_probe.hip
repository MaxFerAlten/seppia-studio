// Facts probe for the HIP backend (P1.2 test gate).
// Prints seppia::gpu::read() output next to raw HIP attributes so the
// 48-SM vs 96-CU anomaly, the mem_bw formula and the L2/clock figures can
// be settled on real hardware (gfx1100). Attribute queries only: no GPU
// allocations, safe to run next to a running inference service.

#include "seppia/gpu.h"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <string>

namespace {

__global__ void probe_occupancy_kernel() {}

int attr_or_none(hipDeviceAttribute_t id) {
    int value = -1;
    if (hipDeviceGetAttribute(&value, id, 0) != hipSuccess) return -1;
    return value;
}

const char* yes_no(bool v) { return v ? "on" : "off"; }

}  // namespace

int main() {
    try {
        const seppia::gpu::Facts f = seppia::gpu::read(0);

        std::printf("== seppia::gpu::read(0) ==\n");
        std::printf("name                   = %s\n", f.name.data());
        std::printf("cc (pseudo)            = %d.%d\n", f.cc_major, f.cc_minor);
        std::printf("sms                    = %d\n", f.sms);
        std::printf("smem_per_sm_bytes      = %d\n", f.smem_per_sm_bytes);
        std::printf("smem_block_bytes       = %d\n", f.smem_block_bytes);
        std::printf("smem_block_optin_bytes = %d\n", f.smem_block_optin_bytes);
        std::printf("sm_clock_khz           = %d\n", f.sm_clock_khz);
        std::printf("mem_bw_gbps            = %zu\n", f.mem_bw_gbps);
        std::printf("l2_bytes               = %zu\n", f.l2_bytes);
        std::printf("vram_bytes             = %zu\n", f.vram_bytes);
        std::printf("runtime/driver/toolkit = %d / %d / %d\n", f.cuda_runtime_version,
                    f.cuda_driver_version, f.cuda_toolkit_version);
        std::printf("gates fp8/clusters/pdl/l2hints/evict1/coop/cond/bsmma = %s/%s/%s/%s/%s/%s/%s/%s\n",
                    yes_no(f.has_fp8), yes_no(f.has_clusters), yes_no(f.has_pdl),
                    yes_no(f.has_l2_hints_compiled), yes_no(f.has_l2_evict_first),
                    yes_no(f.has_coop_launch), yes_no(f.has_graph_conditionals),
                    yes_no(f.has_block_scaled_mma));

        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) != hipSuccess) {
            std::fprintf(stderr, "hip_facts_probe: hipGetDeviceProperties failed\n");
            return 1;
        }

        std::printf("\n== raw HIP attributes (device 0) ==\n");
        std::printf("prop.major/minor               = %d.%d\n", prop.major, prop.minor);
        std::printf("prop.multiProcessorCount          = %d\n", prop.multiProcessorCount);
        std::printf("attr(MultiprocessorCount)         = %d\n",
                    attr_or_none(hipDeviceAttributeMultiprocessorCount));
        std::printf("attr(PhysicalMultiProcessorCount) = %d\n",
                    attr_or_none(hipDeviceAttributePhysicalMultiProcessorCount));
        std::printf("attr(WarpSize)                    = %d\n",
                    attr_or_none(hipDeviceAttributeWarpSize));
        std::printf("prop.warpSize                     = %d\n", prop.warpSize);
        std::printf("prop.clockRate                    = %d kHz\n", prop.clockRate);
        std::printf("attr(ClockRate)                   = %d\n",
                    attr_or_none(hipDeviceAttributeClockRate));
        std::printf("prop.memoryClockRate              = %d kHz\n", prop.memoryClockRate);
        std::printf("prop.memoryBusWidth               = %d bits\n", prop.memoryBusWidth);
        std::printf("prop.l2CacheSize                  = %d bytes\n", prop.l2CacheSize);
        std::printf("attr(L2CacheSize)                 = %d\n",
                    attr_or_none(hipDeviceAttributeL2CacheSize));
        std::printf("prop.totalGlobalMem               = %zu bytes\n", prop.totalGlobalMem);
        std::printf("prop.sharedMemPerBlock            = %zu\n", prop.sharedMemPerBlock);
        std::printf("prop.sharedMemPerBlockOptin       = %zu\n", prop.sharedMemPerBlockOptin);
        std::printf("prop.sharedMemPerMultiprocessor   = %zu\n", prop.sharedMemPerMultiprocessor);
        std::printf("attr(SharedMemPerMultiprocessor)  = %d\n",
                    attr_or_none(hipDeviceAttributeSharedMemPerMultiprocessor));
        std::printf("prop.maxThreadsPerMultiProcessor  = %d\n", prop.maxThreadsPerMultiProcessor);
        std::printf("prop.maxThreadsPerBlock           = %d\n", prop.maxThreadsPerBlock);
        std::printf("prop.regsPerBlock                 = %d\n", prop.regsPerBlock);

        // Occupancy unit check: seppia pairs facts.sms with
        // hipOccupancyMaxActiveBlocksPerMultiprocessor (cached_occupancy_blocks).
        // 8 blocks for 256-thread/0-B blocks => the API counts per HIP "SM"
        // (engine, 2048 threads); 4 => per CU (1024 threads).
        if (hipSetDevice(0) != hipSuccess) {
            std::fprintf(stderr, "hip_facts_probe: hipSetDevice failed\n");
            return 1;
        }
        int per_sm = -1;
        const hipError_t occ_err =
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, probe_occupancy_kernel, 256, 0);
        if (occ_err == hipSuccess) {
            std::printf("occupancy blocks/SM (256thr)   = %d  [8=>per-engine, 4=>per-CU]\n", per_sm);
        } else {
            std::printf("occupancy blocks/SM            = ERROR %s\n", hipGetErrorString(occ_err));
        }

        const double bw_x2 = prop.memoryClockRate * 2.0 * prop.memoryBusWidth / 8.0 / 1e6;
        const double bw_x4 = prop.memoryClockRate * 4.0 * prop.memoryBusWidth / 8.0 / 1e6;
        const double bw_x8 = prop.memoryClockRate * 8.0 * prop.memoryBusWidth / 8.0 / 1e6;
        std::printf("\n== mem_bw formula check (RX 7900 XTX spec = 960 GB/s) ==\n");
        std::printf("clock*2*bus/8 = %.1f GB/s\n", bw_x2);
        std::printf("clock*4*bus/8 = %.1f GB/s\n", bw_x4);
        std::printf("clock*8*bus/8 = %.1f GB/s\n", bw_x8);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hip_facts_probe: %s\n", e.what());
        return 1;
    }
}