// SPDX-License-Identifier: MIT
// HIP port of core/dma_batch.cpp (KV-parking DMA window helpers).
//
// The CUDA original batches copies through cudaMemcpyBatchAsync (CUDA 12.9+/13
// wave API) and latches to the per-op path when that API is unavailable. HIP
// has no batch-copy wave API, so copy_async goes straight to the per-op
// hipMemcpyAsync path — the same fallback the CUDA build uses, minus the
// perf-note latch (there is no batch attempt to fail). The segment-window
// helpers below are pure host logic and port verbatim.
//
// Namespace seam: core/dma_batch.h resolves seppia::hip under
// SEPPIA_HIP_BACKEND (seppia::cuda otherwise), so the cuda:: call sites in
// the model layer reach these definitions through the cuda->hip alias in
// core/cuda_check.h.

#include "core/dma_batch.h"

#include "core/hip/check.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace seppia::hip {

void DmaBatch::copy_per_op_async(std::span<const DmaCopy> ops, Stream stream) {
    for (const DmaCopy& op : ops) {
        if (op.bytes == 0) continue;
        HIP_CHECK(hipMemcpyAsync(op.dst, op.src, op.bytes, hipMemcpyDefault, stream));
    }
}

void DmaBatch::copy_async(std::span<const DmaCopy> ops, Stream stream) {
    if (ops.empty()) return;
    bool has_nonzero = false;
    for (const DmaCopy& op : ops) {
        if (op.bytes == 0) continue;
        if (op.dst == nullptr || op.src == nullptr) {
            throw std::invalid_argument("hip::DmaBatch::copy_async: null pointer");
        }
        has_nonzero = true;
    }
    if (!has_nonzero) return;
    // No cudaMemcpyBatchAsync equivalent on HIP: per-op path (see header note).
    copy_per_op_async(ops, stream);
}

std::size_t total_segment_bytes(std::span<const DeviceSegment> segments) noexcept {
    std::size_t total = 0;
    for (const DeviceSegment& seg : segments) total += seg.bytes;
    return total;
}

std::size_t pack_segments_window(DmaBatch& batch, std::span<const DeviceSegment> segments,
                                 void* stage_dev, std::size_t stage_bytes, std::size_t byte_offset,
                                 Stream stream) {
    const std::size_t total = total_segment_bytes(segments);
    if (stage_dev == nullptr || stage_bytes == 0 || byte_offset >= total) return 0;
    const std::size_t want = std::min(stage_bytes, total - byte_offset);
    const std::size_t win_end = byte_offset + want;

    std::vector<DmaCopy> ops;
    ops.reserve(std::min<std::size_t>(segments.size(), 256u));
    std::size_t seg_pos = 0;
    auto* stage_bytes_ptr = static_cast<std::byte*>(stage_dev);
    for (const DeviceSegment& seg : segments) {
        const std::size_t seg_end = seg_pos + seg.bytes;
        if (seg.bytes > 0 && seg_end > byte_offset && seg_pos < win_end) {
            if (seg.ptr == nullptr) {
                throw std::invalid_argument("hip::pack_segments_window: null segment pointer");
            }
            const std::size_t lo = std::max(seg_pos, byte_offset);
            const std::size_t hi = std::min(seg_end, win_end);
            ops.push_back(DmaCopy{
                stage_bytes_ptr + (lo - byte_offset),
                static_cast<const std::byte*>(seg.ptr) + (lo - seg_pos),
                hi - lo,
            });
        }
        seg_pos = seg_end;
        if (seg_pos >= win_end) break;
    }
    batch.copy_async(ops, stream);
    return want;
}

void unpack_segments_window(DmaBatch& batch, std::span<const DeviceSegment> segments,
                            const void* stage_dev, std::size_t chunk_bytes, std::size_t byte_offset,
                            Stream stream) {
    if (chunk_bytes == 0) return;
    const std::size_t total = total_segment_bytes(segments);
    if (stage_dev == nullptr || byte_offset > total || chunk_bytes > total - byte_offset) {
        throw std::invalid_argument("hip::unpack_segments_window: invalid stage or range");
    }
    const std::size_t win_end = byte_offset + chunk_bytes;

    std::vector<DmaCopy> ops;
    ops.reserve(std::min<std::size_t>(segments.size(), 256u));
    std::size_t seg_pos = 0;
    const auto* stage_bytes_ptr = static_cast<const std::byte*>(stage_dev);
    for (const DeviceSegment& seg : segments) {
        const std::size_t seg_end = seg_pos + seg.bytes;
        if (seg.bytes > 0 && seg_end > byte_offset && seg_pos < win_end) {
            if (seg.ptr == nullptr) {
                throw std::invalid_argument("hip::unpack_segments_window: null segment pointer");
            }
            const std::size_t lo = std::max(seg_pos, byte_offset);
            const std::size_t hi = std::min(seg_end, win_end);
            ops.push_back(DmaCopy{
                static_cast<std::byte*>(seg.ptr) + (lo - seg_pos),
                stage_bytes_ptr + (lo - byte_offset),
                hi - lo,
            });
        }
        seg_pos = seg_end;
        if (seg_pos >= win_end) break;
    }
    batch.copy_async(ops, stream);
}

}  // namespace seppia::hip
