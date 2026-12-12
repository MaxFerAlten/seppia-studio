#pragma once

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstddef>

namespace seppia::kernels::loop {

// CrossPassMixer: dn=(m_prev-h)*rsqrt(mean(dn^2)+eps)*norm; tmp=mix_a*dn; h+=gate*silu(tmp)*mix_b.
// One RMSNorm over hc*stream_dim=8192 (not per stream); norm/gate pre-folded; FP32.

constexpr int k_mixer_hidden = 8192;  // hc(4) * stream_dim(2048)
constexpr int k_mixer_rank = 56;
constexpr float k_mixer_eps = 1e-6f;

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
