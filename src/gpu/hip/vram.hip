// HIP backend port of src/gpu/vram.cpp. NVML is NVIDIA-only, so the HIP path
// drops the NVML free-memory cross-check refinement (has_nvml_free = false)
// and derives free VRAM from hipMemGetInfo directly; usable_from_free /
// usable_above_floor in seppia/vram.h handle the no-NVML case identically.

#include "seppia/memory_plan.h"
#include "seppia/vram.h"

#include "core/cuda_check.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace seppia {
namespace vram {

std::size_t usable_bytes(int device_id, std::size_t owned_bytes, std::size_t cap_bytes,
                         std::size_t fixed_bytes) {
    int count = 0;
    CUDA_CHECK(hipGetDeviceCount(&count));
    if (count <= 0) throw std::runtime_error("vram::usable_bytes: no HIP devices available");
    int dev = device_id;
    if (dev < 0) CUDA_CHECK(hipGetDevice(&dev));
    if (dev < 0 || dev >= count) {
        throw std::invalid_argument("vram::usable_bytes: device_id " + std::to_string(dev) +
                                    " out of range [0, " + std::to_string(count) + ")");
    }
    cuda::DeviceGuard guard(dev);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));
    (void)total_bytes;
    return usable_from_free(free_bytes, 0, false, owned_bytes, cap_bytes, fixed_bytes);
}

std::size_t usable_bytes_above_floor(int device_id, std::size_t floor_bytes) {
    int count = 0;
    CUDA_CHECK(hipGetDeviceCount(&count));
    if (count <= 0) {
        throw std::runtime_error("vram::usable_bytes_above_floor: no HIP devices available");
    }
    int dev = device_id;
    if (dev < 0) CUDA_CHECK(hipGetDevice(&dev));
    if (dev < 0 || dev >= count) {
        throw std::invalid_argument("vram::usable_bytes_above_floor: device_id " +
                                    std::to_string(dev) + " out of range [0, " +
                                    std::to_string(count) + ")");
    }
    cuda::DeviceGuard guard(dev);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));
    (void)total_bytes;
    return usable_above_floor(free_bytes, 0, false, floor_bytes);
}

}  // namespace vram

namespace gpu {

DeviceSnapshot snapshot_device(int device_id, int primary_device_id, bool is_blas_prewarmed) {
    int count = 0;
    CUDA_CHECK(hipGetDeviceCount(&count));
    if (count <= 0) throw std::runtime_error("gpu::snapshot_device: no HIP devices available");
    if (device_id < 0 || device_id >= count) {
        throw std::invalid_argument("gpu::snapshot_device: device_id " +
                                    std::to_string(device_id) + " out of range [0, " +
                                    std::to_string(count) + ")");
    }

    cuda::DeviceGuard guard(device_id);
    DeviceSnapshot snap{};
    snap.device_id = device_id;
    snap.facts = gpu::read(device_id);
    CUDA_CHECK(hipMemGetInfo(&snap.cuda_free_bytes, &snap.total_vram_bytes));
    int integrated = 0;
    if (hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, device_id) == hipSuccess) {
        snap.is_unified_memory = (integrated != 0);
    } else {
        (void)hipGetLastError();
    }
    // The HIP runtime has no WDDM/TCC driver model distinction.
    snap.is_wddm = false;
    if (device_id != primary_device_id && primary_device_id >= 0 && primary_device_id < count) {
        int can_access = 0;
        if (hipDeviceCanAccessPeer(&can_access, primary_device_id, device_id) == hipSuccess) {
            snap.supports_p2p_to_primary = (can_access != 0);
        } else {
            (void)hipGetLastError();
        }
    }
    snap.is_blas_prewarmed = is_blas_prewarmed;
    return snap;
}

}  // namespace gpu
}  // namespace seppia