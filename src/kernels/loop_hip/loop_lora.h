#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::loop {

// LoRA apply, ported 1:1 from reference/dflash2-loop/engine_src_q4lite_q4_loop.cu
// (`LoopAdapter::lora_add`, L292-302):
//
//   tmp[t, r] = sum_k x[t, k] * a[r, k]                                       (k_proj_a)
//   tmp[t, :] *= cd for tokens with flag[t] > 0.5   (k_scale_flag; coda + cd != 1 only)
//   y[t, o] += sum_r tmp[t, r] * b[o, r]                                      (k_proj_b_add)
//
// a is [rank, in_dim], b is [out_dim, rank] and already pre-folded by alpha/rank = 0.25
// at adapter load. The LoRA delta is linear: no activation is applied. All math is FP32.

constexpr int32_t kLoopThinkEndId = 248069;  // </think> (reference kThinkEnd)

constexpr std::size_t lora_workspace_floats(int tokens, int rank) noexcept {
    return static_cast<std::size_t>(tokens) * static_cast<std::size_t>(rank);
}

// Shapes: x [tokens, in_dim]; a [rank, in_dim]; b [out_dim, rank]; y [tokens, out_dim]
// in/out; flag [tokens] or nullptr; tmp_scratch holds lora_workspace_floats(tokens, rank)
// floats. Scaling runs only when flag != nullptr && cd != 1, mirroring the reference
// (`coda && cd != 1.0f`); pass flag == nullptr for core LoRAs. Deterministic.
void lora_delta(const float* x, const float* a, const float* b, float* y, int tokens, int in_dim,
                int out_dim, int rank, const float* flag, float cd, float* tmp_scratch,
                hipStream_t stream = nullptr);

// Sticky </think> gate, host side (reference: LoopAdapter::set_flags, L273-281):
//   * pos0 == 0 (new sequence) or pos0 <= close_pos (rewind) re-opens the gate;
//   * the first </think> seen at/after that point fixes close_pos;
//   * flag[t] = (pos0 + t >= close_pos) ? 1 : 0.
// The reference also memcpy'd the flags to the device and synced; here the caller owns the
// flag vector, so the helper only writes it (no stream work).
struct StickyCloseGate {
    static constexpr int64_t k_open = INT64_MAX;
    int64_t close_pos = k_open;

    // Fills flags[0..tokens) for the token window starting at absolute position pos0.
    void update(const int32_t* ids, int tokens, int64_t pos0, float* flags) noexcept;
};

// CPU double reference of lora_delta (same in-place add semantics).
void lora_delta_ref(const float* x, const float* a, const float* b, float* y, int tokens,
                    int in_dim, int out_dim, int rank, const float* flag, float cd);

}  // namespace seppia::kernels::loop
