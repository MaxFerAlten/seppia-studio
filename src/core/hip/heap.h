#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace seppia::hip {

class Heap {
  public:
    Heap() noexcept = default;
    ~Heap() noexcept;

    Heap(const Heap&) = delete;
    Heap& operator=(const Heap&) = delete;
    Heap(Heap&& other) noexcept;
    Heap& operator=(Heap&& other) noexcept;

    void reserve(std::size_t bytes);
    void grow(std::size_t target_bytes, std::size_t chunk_bytes = 0);
    void shrink(std::size_t target_bytes);
    void trim();
    void release() noexcept;

    void* alloc(std::size_t bytes, std::size_t align_bytes = 256);
    void* reserve_slice(std::size_t bytes, std::size_t align_bytes = 256);

    void* base() const noexcept { return reinterpret_cast<void*>(base_); }
    std::size_t reserved_bytes() const noexcept { return reserved_bytes_; }
    std::size_t mapped_bytes() const noexcept { return mapped_bytes_; }
    std::size_t used_bytes() const noexcept { return used_bytes_; }
    std::size_t granularity_bytes() const noexcept { return granularity_bytes_; }

    // The HIP heap has no CUDA-style fallback slab path (VMM maps or the
    // allocation fails); shared elastic-KV callers gate on this, so it is
    // always false here.
    bool is_fallback() const noexcept { return false; }

  private:
    void ensure_reserved();
    void* bump_alloc(std::size_t bytes, std::size_t align_bytes, bool commit, const char* op);
    void unmap_from(std::size_t keep_chunks, bool is_nothrow);

    std::uintptr_t base_ = 0;
    std::size_t reserved_bytes_ = 0;
    std::size_t mapped_bytes_ = 0;
    std::size_t used_bytes_ = 0;
    std::size_t granularity_bytes_ = 0;
    int device_ = 0;
    // HIP VMM handles are opaque pointers, unlike the 64-bit CUDA handles; they are
    // stored as integers so this header stays free of backend types (same layout
    // as the CUDA side, cast back in heap.cpp).
    std::vector<unsigned long long> handles_;
    std::vector<std::size_t> chunk_bytes_;
};

bool vmm_supported(int device = -1) noexcept;

}  // namespace seppia::hip
