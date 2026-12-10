#include "kernels/loop_hip/loop_lora.h"

#include <cstddef>
#include <vector>

namespace seppia::kernels::loop {

void StickyCloseGate::update(const int32_t* ids, int tokens, int64_t pos0, float* flags) noexcept {
    if (pos0 == 0 || pos0 <= close_pos) close_pos = k_open;
    for (int t = 0; t < tokens; ++t) {
        if (close_pos == k_open && ids[t] == kLoopThinkEndId) {
            close_pos = pos0 + t;
        }
        flags[t] = (pos0 + t) >= close_pos ? 1.0f : 0.0f;
    }
}

void lora_delta_ref(const float* x, const float* a, const float* b, float* y, int tokens,
                    int in_dim, int out_dim, int rank, const float* flag, float cd) {
    if (tokens <= 0 || in_dim <= 0 || out_dim <= 0 || rank <= 0) return;

    std::vector<double> tmp(static_cast<std::size_t>(rank));
    const bool scale = flag != nullptr && cd != 1.0f;

    for (int t = 0; t < tokens; ++t) {
        const std::size_t x_row = static_cast<std::size_t>(t) * static_cast<std::size_t>(in_dim);
        for (int r = 0; r < rank; ++r) {
            const float* ar = a + static_cast<std::size_t>(r) * static_cast<std::size_t>(in_dim);
            double s = 0.0;
            for (int k = 0; k < in_dim; ++k) {
                s += static_cast<double>(x[x_row + k]) * static_cast<double>(ar[k]);
            }
            if (scale && flag[t] > 0.5f) s *= static_cast<double>(cd);
            tmp[static_cast<std::size_t>(r)] = s;
        }

        const std::size_t y_row = static_cast<std::size_t>(t) * static_cast<std::size_t>(out_dim);
        for (int o = 0; o < out_dim; ++o) {
            const float* br = b + static_cast<std::size_t>(o) * static_cast<std::size_t>(rank);
            double acc = 0.0;
            for (int r = 0; r < rank; ++r) {
                acc += tmp[static_cast<std::size_t>(r)] * static_cast<double>(br[r]);
            }
            y[y_row + o] = static_cast<float>(static_cast<double>(y[y_row + o]) + acc);
        }
    }
}

}  // namespace seppia::kernels::loop
