#include "kernels/loop_hip/loop_mixer.h"

#include <cmath>
#include <cstddef>
#include <vector>

namespace seppia::kernels::loop {

void cross_pass_mixer_ref(const float* h, const float* m_prev, const float* norm,
                          const float* gate, const float* mix_a, const float* mix_b,
                          float* h_out, int tokens, int hidden, int rank, float eps) {
    if (tokens <= 0 || hidden <= 0 || rank <= 0) return;

    std::vector<double> dn(static_cast<std::size_t>(hidden));
    std::vector<double> tmp(static_cast<std::size_t>(rank));
    const double inv_hidden = 1.0 / static_cast<double>(hidden);

    for (int t = 0; t < tokens; ++t) {
        const std::size_t row = static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden);

        double ss = 0.0;
        for (int k = 0; k < hidden; ++k) {
            const double d = static_cast<double>(m_prev[row + k]) -
                             static_cast<double>(h[row + k]);
            ss += d * d;
        }
        const double inv = 1.0 / std::sqrt(ss * inv_hidden + static_cast<double>(eps));
        for (int k = 0; k < hidden; ++k) {
            const double d = static_cast<double>(m_prev[row + k]) -
                             static_cast<double>(h[row + k]);
            dn[static_cast<std::size_t>(k)] = d * inv * static_cast<double>(norm[k]);
        }

        for (int r = 0; r < rank; ++r) {
            const float* ar = mix_a + static_cast<std::size_t>(r) * static_cast<std::size_t>(hidden);
            double s = 0.0;
            for (int k = 0; k < hidden; ++k) s += dn[static_cast<std::size_t>(k)] * ar[k];
            tmp[static_cast<std::size_t>(r)] = s / (1.0 + std::exp(-s));
        }

        for (int j = 0; j < hidden; ++j) {
            const float* br = mix_b + static_cast<std::size_t>(j) * static_cast<std::size_t>(rank);
            double acc = 0.0;
            for (int r = 0; r < rank; ++r) acc += tmp[static_cast<std::size_t>(r)] * br[r];
            h_out[row + j] = static_cast<float>(static_cast<double>(h[row + j]) +
                                                static_cast<double>(gate[j]) * acc);
        }
    }
}

}  // namespace seppia::kernels::loop
