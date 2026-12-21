#include "core/hip/heap.h"

#include "core/hip/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace seppia::hip {
namespace {

void check_hip(hipError_t result, const char* what) {
    if (result == hipSuccess) return;
    const char* name = hipGetErrorName(result);
    throw std::runtime_error(std::string("hip::Heap: ") + what + " failed: " +
                             (name ? name : "unknown"));
}

hipMemAllocationProp make_prop(int device) noexcept {
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = device;
    return prop;
}

hipMemGenericAllocationHandle_t map_chunk(std::uintptr_t addr, std::size_t bytes, int device) {
    const hipMemAllocationProp prop = make_prop(device);
    hipMemGenericAllocationHandle_t handle = nullptr;
    check_hip(hipMemCreate(&handle, bytes, &prop, 0), "hipMemCreate");
    hipError_t r = hipMemMap(reinterpret_cast<void*>(addr), bytes, 0, handle, 0);
    if (r != hipSuccess) {
        (void)hipMemRelease(handle);
        if (r == hipErrorOutOfMemory) {
            // Distinguish the two OOM flavours: hipMemCreate OOM means no device
            // memory, while hipMemMap OOM with ample VRAM left is almost always a
            // mapping-table problem (e.g. vm.max_map_count exhaustion after tens
            // of thousands of small VMM maps).
            throw std::runtime_error(
                "hip::Heap: hipMemMap failed: hipErrorOutOfMemory (chunk bytes=" +
                std::to_string(bytes) +
                "; usually a fragmented mapping table / exhausted vm.max_map_count, not "
                "VRAM - larger chunk_bytes reduces the map count)");
        }
        check_hip(r, "hipMemMap");
    }
    return handle;
}

hipError_t set_access(std::uintptr_t addr, std::size_t bytes, int device) noexcept {
    hipMemAccessDesc access{};
    access.location = make_prop(device).location;
    access.flags = hipMemAccessFlagsProtReadWrite;
    return hipMemSetAccess(reinterpret_cast<void*>(addr), bytes, &access, 1);
}

void grant_access(std::uintptr_t base, std::size_t from_bytes, std::size_t to_bytes, int device) {
    hipError_t r = set_access(base + from_bytes, to_bytes - from_bytes, device);
    if (r == hipErrorInvalidValue && from_bytes > 0) {
        // ROCm <= 7.2 hipMemSetAccess sums the reservation's sub-buffers in pointer-set order, not
        // from ptr: only a range covering every mapped sub-buffer passes.
        perf::state().note("vmm_access_prefix", "rocm_subbuffer_coverage_bug");
        (void)hipGetLastError();
        r = set_access(base, to_bytes, device);
    }
    check_hip(r, "hipMemSetAccess");
}

}  // namespace

Heap::~Heap() noexcept { release(); }

Heap::Heap(Heap&& other) noexcept
    : base_(std::exchange(other.base_, 0)),
      reserved_bytes_(std::exchange(other.reserved_bytes_, 0)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
      used_bytes_(std::exchange(other.used_bytes_, 0)),
      granularity_bytes_(std::exchange(other.granularity_bytes_, 0)),
      device_(std::exchange(other.device_, 0)),
      handles_(std::move(other.handles_)),
      chunk_bytes_(std::move(other.chunk_bytes_)) {}

Heap& Heap::operator=(Heap&& other) noexcept {
    if (this != &other) {
        release();
        base_ = std::exchange(other.base_, 0);
        reserved_bytes_ = std::exchange(other.reserved_bytes_, 0);
        mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
        used_bytes_ = std::exchange(other.used_bytes_, 0);
        granularity_bytes_ = std::exchange(other.granularity_bytes_, 0);
        device_ = std::exchange(other.device_, 0);
        handles_ = std::move(other.handles_);
        chunk_bytes_ = std::move(other.chunk_bytes_);
    }
    return *this;
}

void Heap::reserve(std::size_t bytes) {
    if (bytes == 0) throw std::invalid_argument("hip::Heap::reserve: bytes must be nonzero");
    if (base_ != 0) {
        if (bytes <= reserved_bytes_) return;
        throw std::logic_error("hip::Heap::reserve: already reserved with smaller VA range");
    }
    HIP_CHECK(hipGetDevice(&device_));
    const hipMemAllocationProp prop = make_prop(device_);
    check_hip(hipMemGetAllocationGranularity(&granularity_bytes_, &prop,
                                             hipMemAllocationGranularityMinimum),
              "hipMemGetAllocationGranularity");
    reserved_bytes_ = math::align_up(bytes, granularity_bytes_);
    void* ptr = nullptr;
    check_hip(hipMemAddressReserve(&ptr, reserved_bytes_, granularity_bytes_, nullptr, 0),
              "hipMemAddressReserve");
    base_ = reinterpret_cast<std::uintptr_t>(ptr);
}

void Heap::ensure_reserved() {
    if (base_ != 0) return;
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    HIP_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));
    reserve(total_bytes + os::host_mem_info().total_bytes);
}

void Heap::grow(std::size_t target_bytes, std::size_t chunk_bytes) {
    if (target_bytes == 0) return;
    ensure_reserved();
    const std::size_t aligned_target = math::align_up(target_bytes, granularity_bytes_);
    if (aligned_target > reserved_bytes_) throw std::bad_alloc();
    if (aligned_target <= mapped_bytes_) return;
    const std::size_t step =
        chunk_bytes > 0 ? math::align_up(chunk_bytes, granularity_bytes_) : (aligned_target - mapped_bytes_);
    const std::size_t prev_chunks = handles_.size();
    const std::size_t prev_mapped_bytes = mapped_bytes_;
    const std::size_t extra_chunks = math::ceil_div(aligned_target - mapped_bytes_, step);
    handles_.reserve(prev_chunks + extra_chunks);
    chunk_bytes_.reserve(prev_chunks + extra_chunks);
    try {
        while (mapped_bytes_ < aligned_target) {
            const std::size_t delta = std::min(step, aligned_target - mapped_bytes_);
            const hipMemGenericAllocationHandle_t h = map_chunk(base_ + mapped_bytes_, delta, device_);
            // Opaque pointer handle stored as integer (see heap.h).
            handles_.push_back(static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(h)));
            chunk_bytes_.push_back(delta);
            mapped_bytes_ += delta;
        }
        grant_access(base_, prev_mapped_bytes, mapped_bytes_, device_);
    } catch (...) {
        unmap_from(prev_chunks, true);
        throw;
    }
}

void Heap::shrink(std::size_t target_bytes) {
    if (handles_.empty()) return;
    const std::size_t keep_bytes = std::max(target_bytes, used_bytes_);
    std::size_t keep_chunks = 0;
    std::size_t covered = 0;
    while (keep_chunks < chunk_bytes_.size() && covered < keep_bytes) {
        covered += chunk_bytes_[keep_chunks++];
    }
    unmap_from(keep_chunks, false);
}

void Heap::unmap_from(std::size_t keep_chunks, bool is_nothrow) {
    if (keep_chunks >= handles_.size()) return;
    const hipError_t sync_err = hipDeviceSynchronize();  // perf-lint-ok: cold VMM teardown before hipMemUnmap
    if (!is_nothrow) HIP_CHECK(sync_err);

    std::size_t offset = 0;
    for (std::size_t i = 0; i < keep_chunks; ++i) offset += chunk_bytes_[i];
    std::size_t cursor = offset;
    for (std::size_t i = keep_chunks; i < handles_.size(); ++i) {
        (void)hipMemUnmap(reinterpret_cast<void*>(base_ + cursor), chunk_bytes_[i]);
        (void)hipMemRelease(reinterpret_cast<hipMemGenericAllocationHandle_t>(
            static_cast<std::uintptr_t>(handles_[i])));
        cursor += chunk_bytes_[i];
    }
    handles_.resize(keep_chunks);
    chunk_bytes_.resize(keep_chunks);
    mapped_bytes_ = offset;
}

void Heap::trim() { shrink(used_bytes_); }

void Heap::release() noexcept {
    if (base_ == 0) return;
    unmap_from(0, true);
    (void)hipMemAddressFree(reinterpret_cast<void*>(base_), reserved_bytes_);
    base_ = 0;
    reserved_bytes_ = 0;
    mapped_bytes_ = 0;
    used_bytes_ = 0;
    granularity_bytes_ = 0;
}

void* Heap::bump_alloc(std::size_t bytes, std::size_t align_bytes, bool commit, const char* op) {
    if (bytes == 0) throw std::invalid_argument(std::string("hip::Heap::") + op + ": bytes must be nonzero");
    if (!math::is_pow2(align_bytes)) {
        throw std::invalid_argument(std::string("hip::Heap::") + op + ": align_bytes must be a power of two");
    }
    ensure_reserved();
    const std::size_t offset = math::align_up(base_ + used_bytes_, align_bytes) - base_;
    if (bytes > reserved_bytes_ || offset > reserved_bytes_ - bytes) throw std::bad_alloc();
    const std::size_t end = offset + bytes;
    if (commit) grow(end);
    used_bytes_ = end;
    return reinterpret_cast<void*>(base_ + offset);
}

void* Heap::alloc(std::size_t bytes, std::size_t align_bytes) {
    return bump_alloc(bytes, align_bytes, true, "alloc");
}

void* Heap::reserve_slice(std::size_t bytes, std::size_t align_bytes) {
    return bump_alloc(bytes, align_bytes, false, "reserve_slice");
}

bool vmm_supported(int device) noexcept {
    if (device == -1 && hipGetDevice(&device) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    if (device < 0) return false;
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = device;
    std::size_t granularity_bytes = 0;
    return hipMemGetAllocationGranularity(&granularity_bytes, &prop,
                                          hipMemAllocationGranularityMinimum) == hipSuccess;
}

}  // namespace seppia::hip
