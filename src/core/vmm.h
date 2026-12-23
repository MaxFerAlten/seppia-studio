#pragma once

#ifdef SEPPIA_HIP_BACKEND

// HIP branch: hip::Heap already implements chunked VMM grow/shrink
// (hipMemCreate/hipMemMap in core/hip/heap.hip), so the elastic entry points
// delegate straight to it. The CUDA-side VmmReservoir chunk cache has no HIP
// counterpart; the inert placeholder below keeps the shared elastic-KV call
// sites (models/common/elastic_vmm.*) compiling — on AMD the reservoir simply
// never caches chunks.
#include "core/hip/heap.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>

namespace seppia::hip {

struct VmmReservoirStats {
    std::size_t cached_bytes = 0;
    std::size_t chunk_count = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t deposits = 0;
};

class VmmReservoir {
  public:
    explicit VmmReservoir(std::size_t max_bytes = 0) noexcept : max_bytes_(max_bytes) {}

    void set_max_bytes(std::size_t max_bytes) noexcept { max_bytes_ = max_bytes; }
    std::size_t max_bytes() const noexcept { return max_bytes_; }
    std::size_t cached_bytes() const noexcept { return 0; }
    std::size_t chunk_count() const noexcept { return 0; }
    VmmReservoirStats stats() const noexcept { return {}; }
    std::size_t trim(std::size_t target_bytes = 0) noexcept {
        (void)target_bytes;
        return 0;
    }
    void clear() noexcept {}

  private:
    std::size_t max_bytes_;
};

using KvReservoir = VmmReservoir;

inline void vmm_grow_elastic(Heap& heap, std::size_t target_bytes,
                             VmmReservoir* reservoir = nullptr, std::size_t chunk_bytes = 0) {
    (void)reservoir;
    heap.grow(target_bytes, chunk_bytes);
}

inline std::size_t vmm_shrink_elastic(Heap& heap, std::size_t target_bytes, Stream drain_stream,
                                      VmmReservoir* reservoir = nullptr) {
    (void)drain_stream;
    (void)reservoir;
    const std::size_t before = heap.mapped_bytes();
    heap.shrink(target_bytes);
    return before > heap.mapped_bytes() ? before - heap.mapped_bytes() : 0;
}

}  // namespace seppia::hip

#else

#include "core/heap.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace seppia::cuda {

struct VmmReservoirStats {
    std::size_t cached_bytes = 0;
    std::size_t chunk_count = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t deposits = 0;
};

class VmmReservoir {
  public:
    explicit VmmReservoir(std::size_t max_bytes = 0) noexcept : max_bytes_(max_bytes) {}
    ~VmmReservoir() noexcept { clear(); }

    VmmReservoir(const VmmReservoir&) = delete;
    VmmReservoir& operator=(const VmmReservoir&) = delete;

    void set_max_bytes(std::size_t max_bytes) noexcept;
    void deposit(std::vector<VmmChunk> chunks) noexcept;
    std::vector<VmmChunk> acquire(int device, std::size_t target_bytes,
                                  std::size_t granularity_bytes);
    std::size_t trim(std::size_t target_bytes = 0) noexcept;
    void clear() noexcept;

    std::size_t cached_bytes() const noexcept;
    std::size_t chunk_count() const noexcept;
    std::size_t max_bytes() const noexcept;
    VmmReservoirStats stats() const noexcept;

  private:
    void trim_locked(std::size_t target_bytes) noexcept;

    mutable std::mutex mu_;
    std::size_t max_bytes_ = 0;
    std::size_t cached_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t deposits_ = 0;
    std::vector<VmmChunk> pool_;
};

using KvReservoir = VmmReservoir;

void vmm_grow_elastic(Heap& heap, std::size_t target_bytes, VmmReservoir* reservoir = nullptr,
                      std::size_t chunk_bytes = 0);

std::size_t vmm_shrink_elastic(Heap& heap, std::size_t target_bytes, Stream drain_stream,
                               VmmReservoir* reservoir = nullptr);

}  // namespace seppia::cuda

#endif
