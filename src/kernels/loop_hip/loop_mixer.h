#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstddef>

namespace seppia::kernels::loop {

// CrossPassMixer (authoritative: reference/dflash2-loop/q4_loop.cu; kernels k_dual_norm,
// k_proj_a, k_silu, k_mix_add):
//
//   dn[t, k] = (m_prev[t, k] - h[t, k]) * rsqrt(mean_k (m_prev - h)^2 + eps) * norm[k]
//   tmp[t, r] = sum_k dn[t, k] * mix_a[r, k]
//   h[t, j] += gate[j] * sum_r silu(tmp[t, r]) * mix_b[j, r]
//
// One RMSNorm over the whole hidden width (hc * stream_dim = 8192), not per stream.
// norm is the pre-folded (1 + mix_norm) weight and gate the pre-folded sigmoid
// (done by the adapter loader). All math is FP32.

constexpr int kMixerHidden = 8192;  // hc(4) * stream_dim(2048)
constexpr int kMixerRank = 56;
constexpr float kMixerEps = 1e-6f;

// FP32 scratch: one [tokens, hidden] norm buffer + one [tokens, rank] low-rank buffer.
constexpr std::size_t mixer_workspace_floats(int tokens, int hidden, int rank) noexcept {
    return static_cast<std::size_t>(tokens) *
           (static_cast<std::size_t>(hidden) + static_cast<std::size_t>(rank));
}

// Shapes: h, m_prev [tokens, hidden]; norm, gate [hidden]; mix_a [rank, hidden];
// mix_b [hidden, rank]. scratch must hold mixer_workspace_floats(tokens, hidden, rank)
// floats. h is updated in place and must not overlap the other inputs. Deterministic.
void cross_pass_mixer(float* h, const float* m_prev, const float* norm, const float* gate,
                      const float* mix_a, const float* mix_b, int tokens, int hidden, int rank,
                      float eps, float* scratch, hipStream_t stream = nullptr);

// CPU reference of the same formula (accumulated in double). h_out may alias h_in.
void cross_pass_mixer_ref(const float* h, const float* m_prev, const float* norm,
                          const float* gate, const float* mix_a, const float* mix_b,
                          float* h_out, int tokens, int hidden, int rank, float eps);

// Elementwise bf16 <-> fp32 staging for loop checkpoints and hook seams. Bit-level:
// bf16->f32 is an exact bit shift; f32->bf16 rounds to nearest. n = element count.
void cvt_bf16_to_f32(const __hip_bfloat16* in, float* out, int n, hipStream_t stream = nullptr);
void cvt_f32_to_bf16(const float* in, __hip_bfloat16* out, int n, hipStream_t stream = nullptr);

}  // namespace seppia::kernels::loop
