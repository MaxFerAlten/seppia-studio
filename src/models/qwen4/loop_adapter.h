#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace seppia::models::qwen4 {

// Qwen4 loop adapter (`strata_dual_coda_loop_v1`, BF16, 289 tensors).
//
// Tensor groups:
//   core_lora.pass_{1,2}.{12..27}.{attn,mlp}_{a,b}
//   coda_lora.{compact|universal}.{28..39}.{attn,mlp}_{a,b}
//   mixers.{12..27}.{norm.weight, gate.weight, mix_a.weight, mix_b.weight}
//   meta.cd_omega[12]
//
// Pre-folds applied at load (authoritative: reference/dflash2-loop/q4_loop.cu):
//   * LoRA b *= kLoopLoraScale = 0.25 = alpha / rank (32 / 128);
//   * mixer norm += 1 (the (1 + norm) RMSNorm weight);
//   * mixer gate = sigmoid(gate);
//   * meta.cd_omega clamped to [0, 1].
// All adapter math is stored as FP32. This loader is host-only: it declares no device
// buffers; device upload belongs to the forward-graph wiring phase.
//
// Mixer orientation (from the file and the reference loader):
//   mix_a [rank, hidden] (x @ mix_a^T is tmp[t, r] = sum_k x[t, k] * mix_a[r, k]);
//   mix_b [hidden, rank] (h[t, j] += gate[j] * sum_r tmp[t, r] * mix_b[j, r]).

enum class LoopProfile {
    universal = 0,
    compact = 1,
};

constexpr int kLoopCoreFirst = 12;
constexpr int kLoopCoreCount = 16;
constexpr int kLoopCodaFirst = 28;
constexpr int kLoopCodaCount = 12;
constexpr int kLoopLayers = 40;
constexpr int kLoopLoraRank = 128;
constexpr int kLoopMixerRank = 56;
constexpr int kLoopStreamDim = 2048;
constexpr int kLoopHc = 4;
constexpr int kLoopHidden = kLoopStreamDim * kLoopHc;  // 8192
constexpr float kLoopLoraAlpha = 32.0f;
constexpr float kLoopLoraScale = kLoopLoraAlpha / static_cast<float>(kLoopLoraRank);  // 0.25
constexpr float kLoopRmsEps = 1e-6f;

struct LoopLora {
    int layer = 0;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    std::vector<float> a;  // [rank, in_dim]
    std::vector<float> b;  // [out_dim, rank], pre-folded by kLoopLoraScale
};

struct LoopMixer {
    int layer = 0;
    int hc = 0;
    int stream_dim = 0;
    int hidden = 0;  // hc * stream_dim
    int rank = 0;
    std::vector<float> norm;   // [hidden], pre-folded: 1 + mix_norm
    std::vector<float> gate;   // [hidden], pre-folded: sigmoid(mix_gate)
    std::vector<float> mix_a;  // [rank, hidden]
    std::vector<float> mix_b;  // [hidden, rank]
};

struct LoopGroupChecksum {
    std::string group;
    std::size_t tensors = 0;
    std::size_t elements = 0;
    double sum = 0.0;  // sum of the stored (post-fold) FP32 values, accumulated in double
};

struct LoopLoadReport {
    bool ok = false;
    std::string error;
    std::string path;
    std::string format;
    std::string profile;
    int core_begin = 0;
    int core_end = 0;  // exclusive
    int coda_begin = 0;
    int coda_end = 0;  // exclusive
    int passes = 0;    // core LoRA pass sets (pass_1, pass_2)
    int layers = 0;    // coda_end
    int lora_rank = 0;
    int mixer_rank = 0;
    int stream_dim = 0;
    int hc = 0;
    int hidden = 0;
    std::size_t file_tensors = 0;
    std::size_t consumed_tensors = 0;
    std::vector<LoopGroupChecksum> groups;

    std::string summary() const;
};

struct LoopAdapter {
    // Loads and pre-folds the adapter. Returns a report; on failure report.ok is false,
    // report.error holds the reason and the adapter is left empty.
    LoopLoadReport load(const std::string& path, LoopProfile profile = LoopProfile::universal);
    void clear();

    bool loaded() const noexcept { return loaded_; }

    // Mixers, indexed by layer - core_begin (layers 12..27).
    const std::vector<LoopMixer>& mixers() const noexcept { return mixers_; }
    // Core LoRA, index = ((pass - 1) * core_len + layer - core_begin) * 2 + (mlp ? 1 : 0).
    const std::vector<LoopLora>& core_loras() const noexcept { return core_loras_; }
    // Coda LoRA for the selected profile, index = (layer - coda_begin) * 2 + (mlp ? 1 : 0).
    const std::vector<LoopLora>& coda_loras() const noexcept { return coda_loras_; }
    const std::vector<float>& cd_omega() const noexcept { return cd_omega_; }

    // Layer accessors; null when the layer/pass/kind is not part of this adapter.
    const LoopMixer* mixer(int layer) const noexcept;
    const LoopLora* core_lora(int pass, int layer, bool mlp) const noexcept;
    const LoopLora* coda_lora(int layer, bool mlp) const noexcept;

    int core_begin() const noexcept { return core_begin_; }
    int core_end() const noexcept { return core_end_; }
    int coda_begin() const noexcept { return coda_begin_; }
    int coda_end() const noexcept { return coda_end_; }
    int passes() const noexcept { return passes_; }
    int lora_rank() const noexcept { return lora_rank_; }
    int mixer_rank() const noexcept { return mixer_rank_; }
    int stream_dim() const noexcept { return stream_dim_; }
    int hc() const noexcept { return hc_; }
    int hidden() const noexcept { return hidden_; }
    LoopProfile profile() const noexcept { return profile_; }

  private:
    bool loaded_ = false;
    LoopProfile profile_ = LoopProfile::universal;
    int core_begin_ = 0;
    int core_end_ = 0;
    int coda_begin_ = 0;
    int coda_end_ = 0;
    int passes_ = 0;
    int lora_rank_ = 0;
    int mixer_rank_ = 0;
    int stream_dim_ = 0;
    int hc_ = 0;
    int hidden_ = 0;
    std::vector<LoopMixer> mixers_;
    std::vector<LoopLora> core_loras_;
    std::vector<LoopLora> coda_loras_;
    std::vector<float> cd_omega_;
};

std::string loop_profile_name(LoopProfile profile);

}  // namespace seppia::models::qwen4
