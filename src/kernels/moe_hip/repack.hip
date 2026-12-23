#include "core/check.h"
#include "core/hip/check.h"
#include "kernels/common/s8tc_moe_layout.h"
#include "kernels/moe_hip/moe.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace seppia::kernels::moe {
namespace {

// HIP: kernels/common/s8tc_moe_layout.h degrades its SEPPIA_S8TC_HD helpers
// to host-only inline (no __CUDACC__), so the device lane repacks get
// TU-local copies. reinterpret_cast loads are safe here: every offset is a
// multiple of 4 (u16 offsets are even) off the 16-byte-aligned strip base.
__device__ __forceinline__ uint16_t s8tc_dev_load_u16(const void* ptr) noexcept {
    return *reinterpret_cast<const uint16_t*>(ptr);
}

__device__ __forceinline__ uint32_t s8tc_dev_load_u32(const void* ptr) noexcept {
    return *reinterpret_cast<const uint32_t*>(ptr);
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ S8tcU32x2 s8tc_dev_pack_ql(const uint8_t* blk_row0,
                                                       const uint8_t* blk_row1, int sub,
                                                       int gth) noexcept {
    static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k);
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        const std::size_t off =
            8u + static_cast<std::size_t>(sub) * 16u + static_cast<std::size_t>(gth) * 4u;
        return S8tcU32x2{s8tc_dev_load_u32(blk_row0 + off), s8tc_dev_load_u32(blk_row1 + off)};
    } else {
        const int grp = sub >> 1;
        const int shift = (sub & 1) * 4;
        const std::size_t off_lo =
            16u + static_cast<std::size_t>(grp) * 32u + static_cast<std::size_t>(gth) * 4u;
        const std::size_t off_hi = off_lo + 16u;
        const uint32_t a0 = (s8tc_dev_load_u32(blk_row0 + off_lo) >> shift) & 0x0F0F0F0Fu;
        const uint32_t a2 = (s8tc_dev_load_u32(blk_row0 + off_hi) >> shift) & 0x0F0F0F0Fu;
        const uint32_t a1 = (s8tc_dev_load_u32(blk_row1 + off_lo) >> shift) & 0x0F0F0F0Fu;
        const uint32_t a3 = (s8tc_dev_load_u32(blk_row1 + off_hi) >> shift) & 0x0F0F0F0Fu;
        return S8tcU32x2{a0 | (a2 << 4), a1 | (a3 << 4)};
    }
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ auto s8tc_dev_pack_hdr(const uint8_t* blk_row) noexcept {
    static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k);
    if constexpr (k_fmt == ExpertFormat::iq4_xs) {
        return S8tcU32x2{s8tc_dev_load_u32(blk_row), s8tc_dev_load_u32(blk_row + 4u)};
    } else {
        return S8tcU32x4{s8tc_dev_load_u32(blk_row), s8tc_dev_load_u32(blk_row + 4u),
                         s8tc_dev_load_u32(blk_row + 8u), s8tc_dev_load_u32(blk_row + 12u)};
    }
}

template <ExpertFormat k_fmt>
__device__ __forceinline__ void s8tc_dev_repack_lane(const uint8_t* strip_src,
                                                      std::size_t row_bytes,
                                                      std::size_t sb_off, int lane,
                                                      MoeS8tcTile<k_fmt>* tile) noexcept {
    const int gid = lane >> 2;
    const int gth = lane & 3;
    const uint8_t* b0 = strip_src + static_cast<std::size_t>(gid) * row_bytes + sb_off;
    const uint8_t* b1 = strip_src + static_cast<std::size_t>(gid + 8) * row_bytes + sb_off;
    if constexpr (k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k) {
        for (int g = 0; g < 4; ++g) {
            const S8tcU32x2 q0 = s8tc_dev_pack_ql<k_fmt>(b0, b1, 2 * g, gth);
            const S8tcU32x2 q1 = s8tc_dev_pack_ql<k_fmt>(b0, b1, 2 * g + 1, gth);
            tile->ql[g][lane] = S8tcU32x4{q0.x, q0.y, q1.x, q1.y};
        }
        if (lane < k_moe_s8tc_tile_rows) {
            const uint8_t* bh = strip_src + static_cast<std::size_t>(lane) * row_bytes + sb_off;
            tile->hdr[lane] = s8tc_dev_pack_hdr<k_fmt>(bh);
        }
    } else if constexpr (k_fmt == ExpertFormat::q2_k) {
        for (int n = 0; n < 2; ++n) {
            const std::size_t lo = 16u + static_cast<std::size_t>(n) * 32u +
                                   static_cast<std::size_t>(gth) * 4u;
            const std::size_t hi = lo + 16u;
            tile->qs[n][lane] = S8tcU32x4{s8tc_dev_load_u32(b0 + lo), s8tc_dev_load_u32(b1 + lo),
                                           s8tc_dev_load_u32(b0 + hi), s8tc_dev_load_u32(b1 + hi)};
        }
        if (lane < k_moe_s8tc_tile_rows) {
            const uint8_t* bh = strip_src + static_cast<std::size_t>(lane) * row_bytes + sb_off;
            tile->sc[lane] = S8tcU32x4{s8tc_dev_load_u32(bh), s8tc_dev_load_u32(bh + 4u),
                                        s8tc_dev_load_u32(bh + 8u), s8tc_dev_load_u32(bh + 12u)};
            tile->dm[lane] = s8tc_dev_load_u32(bh + 80u);
        }
    } else {
        for (int n = 0; n < 2; ++n) {
            const std::size_t lo = 32u + static_cast<std::size_t>(n) * 32u +
                                   static_cast<std::size_t>(gth) * 4u;
            const std::size_t hi = lo + 16u;
            tile->qs[n][lane] = S8tcU32x4{s8tc_dev_load_u32(b0 + lo), s8tc_dev_load_u32(b1 + lo),
                                           s8tc_dev_load_u32(b0 + hi), s8tc_dev_load_u32(b1 + hi)};
        }
        const std::size_t hlo = static_cast<std::size_t>(gth) * 4u;
        const std::size_t hhi = hlo + 16u;
        tile->hm[lane] = S8tcU32x4{s8tc_dev_load_u32(b0 + hlo), s8tc_dev_load_u32(b1 + hlo),
                                   s8tc_dev_load_u32(b0 + hhi), s8tc_dev_load_u32(b1 + hhi)};
        if (lane < k_moe_s8tc_tile_rows) {
            const uint8_t* bh = strip_src + static_cast<std::size_t>(lane) * row_bytes + sb_off;
            tile->sc[lane][0] = s8tc_dev_load_u32(bh + 96u);
            tile->sc[lane][1] = s8tc_dev_load_u32(bh + 100u);
            tile->sc[lane][2] = s8tc_dev_load_u32(bh + 104u);
            tile->d[lane] = s8tc_dev_load_u16(bh + 108u);
        }
    }
}

static_assert(sizeof(MoeS8tcTileIQ4_XS) == 16u * k_moe_s8tc_block_iq4_xs_bytes);
static_assert(sizeof(MoeS8tcTileQ4_K) == 16u * k_moe_s8tc_block_q4_k_bytes);
static_assert(sizeof(MoeS8tcTileQ2_K) == 16u * k_moe_s8tc_block_q2_k_bytes);
static_assert(sizeof(MoeS8tcTileQ3_K) == 16u * k_moe_s8tc_block_q3_k_bytes);

template <ExpertFormat k_fmt>
__global__ void __launch_bounds__(128, 2)
repack_s8tc_inplace_kernel(uint8_t* data, int n_sb) {
    static_assert(k_fmt == ExpertFormat::iq4_xs || k_fmt == ExpertFormat::q4_k ||
                  k_fmt == ExpertFormat::q2_k || k_fmt == ExpertFormat::q3_k);
    using TileT = MoeS8tcTile<k_fmt>;
    constexpr std::size_t k_blk_bytes = moe_s8tc_block_bytes(k_fmt);

    extern __shared__ __align__(16) uint8_t smem[];

    const std::size_t row_bytes = static_cast<std::size_t>(n_sb) * k_blk_bytes;
    const std::size_t strip_bytes =
        static_cast<std::size_t>(k_moe_s8tc_tile_rows) * row_bytes;
    const std::size_t strip_idx =
        static_cast<std::size_t>(blockIdx.y) * static_cast<std::size_t>(gridDim.x) +
        static_cast<std::size_t>(blockIdx.x);
    uint8_t* strip_ptr = data + strip_idx * strip_bytes;

    const int tid = static_cast<int>(threadIdx.x);
    const std::size_t n_u4 = strip_bytes >> 4;
    const auto* src_u4 = reinterpret_cast<const uint4*>(strip_ptr);
    auto* smem_u4 = reinterpret_cast<uint4*>(smem);
    for (std::size_t i = static_cast<std::size_t>(tid); i < n_u4; i += 128u) {
        smem_u4[i] = src_u4[i];
    }
    // Fence SMEM staging before overwriting global memory in place.
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    auto* dst_tiles = reinterpret_cast<TileT*>(strip_ptr);

    for (int sb = warp; sb < n_sb; sb += 4) {
        const std::size_t sb_off = static_cast<std::size_t>(sb) * k_blk_bytes;
        s8tc_dev_repack_lane<k_fmt>(smem, row_bytes, sb_off, lane, dst_tiles + sb);
    }
}

}  // namespace

void repack_s8tc_inplace(void* data, int experts, int rows, int cols, ExpertFormat format,
                         hipStream_t stream) {
    SEPPIA_CHECK(data != nullptr, "moe::repack_s8tc_inplace: null data");
    SEPPIA_CHECK(experts > 0, "moe::repack_s8tc_inplace: experts must be > 0");
    SEPPIA_CHECK(supports_moe_s8tc(format, rows, cols),
                 "moe::repack_s8tc_inplace: unsupported format or shape");
    SEPPIA_CHECK((reinterpret_cast<std::uintptr_t>(data) & 15u) == 0u,
                 "moe::repack_s8tc_inplace: data must be 16-byte aligned");

    const int n_strips = rows / k_moe_s8tc_tile_rows;
    const int n_sb = cols / k_moe_s8tc_tile_cols;
    const std::size_t strip_bytes =
        static_cast<std::size_t>(k_moe_s8tc_tile_rows) * static_cast<std::size_t>(n_sb) *
        moe_s8tc_block_bytes(format);
    const dim3 grid(static_cast<unsigned>(n_strips), static_cast<unsigned>(experts));
    auto* ptr = static_cast<uint8_t*>(data);

    dispatch_moe_s8tc_fmt(format, [&](auto fmt_tag) {
        repack_s8tc_inplace_kernel<std::decay_t<decltype(fmt_tag)>::value>
            <<<grid, 128, strip_bytes, stream>>>(ptr, n_sb);
    });
    HIP_CHECK(hipGetLastError());
}

}  // namespace seppia::kernels::moe