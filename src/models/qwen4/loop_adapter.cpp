#include "models/qwen4/loop_adapter.h"

#include "core/host/safetensors.h"
#include "seppia/weights.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace seppia::models::qwen4 {
namespace {

bool parse_layer_range(std::string_view text, int& lo, int& hi_exclusive) {
    int a = 0;
    int b = 0;
    const std::string s(text);
    if (std::sscanf(s.c_str(), "%d..%d", &a, &b) != 2 || a < 0 || b < a) return false;
    lo = a;
    hi_exclusive = b + 1;
    return true;
}

std::string shape_text(const safetensors::TensorInfo& t) {
    std::ostringstream oss;
    oss << '[';
    for (std::size_t i = 0; i < t.shape.size(); ++i) {
        if (i != 0) oss << ',';
        oss << t.shape[i];
    }
    oss << ']';
    return oss.str();
}

void require_bf16(const safetensors::TensorInfo& t) {
    if (t.require_storage() != weights::Storage::bf16) {
        throw std::runtime_error("tensor " + t.name + " is " + t.dtype_name + ", expected BF16");
    }
}

const safetensors::TensorInfo& require_tensor(const safetensors::File& file, const std::string& name) {
    const safetensors::TensorInfo* t = file.find(name);
    if (t == nullptr) throw std::runtime_error("missing tensor " + name);
    return *t;
}

void add_checksum(std::vector<LoopGroupChecksum>& groups, const std::string& name,
                  const std::vector<float>& values) {
    auto it = std::find_if(groups.begin(), groups.end(),
                           [&](const LoopGroupChecksum& g) { return g.group == name; });
    if (it == groups.end()) {
        groups.push_back(LoopGroupChecksum{name, 0, 0, 0.0});
        it = groups.end() - 1;
    }
    it->tensors += 1;
    it->elements += values.size();
    double sum = 0.0;
    for (float v : values) sum += static_cast<double>(v);
    it->sum += sum;
}

}  // namespace

std::string loop_profile_name(LoopProfile profile) {
    return profile == LoopProfile::compact ? "compact" : "universal";
}

void LoopAdapter::clear() {
    loaded_ = false;
    profile_ = LoopProfile::universal;
    core_begin_ = core_end_ = 0;
    coda_begin_ = coda_end_ = 0;
    passes_ = lora_rank_ = mixer_rank_ = stream_dim_ = hc_ = hidden_ = 0;
    mixers_.clear();
    core_loras_.clear();
    coda_loras_.clear();
    cd_omega_.clear();
}

std::string LoopLoadReport::summary() const {
    std::ostringstream oss;
    oss << "loop adapter: format=" << format << " profile=" << profile << " core=[" << core_begin
        << ',' << core_end << ") coda=[" << coda_begin << ',' << coda_end
        << ") passes=" << passes << " lora_r=" << lora_rank << " mix_r=" << mixer_rank
        << " hidden=" << hidden << " tensors=" << consumed_tensors << '/' << file_tensors;
    return oss.str();
}

LoopLoadReport LoopAdapter::load(const std::string& path, LoopProfile profile) {
    clear();
    LoopLoadReport rep;
    rep.path = path;
    rep.profile = loop_profile_name(profile);

    try {
        const safetensors::File file(path);
        rep.file_tensors = file.tensors().size();

        const auto format_it = file.metadata().find("format");
        if (format_it == file.metadata().end()) {
            throw std::runtime_error("missing __metadata__.format");
        }
        rep.format = format_it->second;
        if (rep.format != "strata_dual_coda_loop_v1") {
            throw std::runtime_error("unsupported format '" + rep.format +
                                     "' (expected strata_dual_coda_loop_v1)");
        }

        auto metadata_range = [&](std::string_view key, int& lo, int& hi_exclusive) {
            const auto it = file.metadata().find(key);
            if (it == file.metadata().end() ||
                !parse_layer_range(it->second, lo, hi_exclusive)) {
                throw std::runtime_error("missing or malformed __metadata__." +
                                         std::string(key) + " (expected \"first..last\")");
            }
        };
        int core_begin = 0;
        int core_end = 0;
        int coda_begin = 0;
        int coda_end = 0;
        metadata_range("core_layers", core_begin, core_end);
        metadata_range("coda_layers", coda_begin, coda_end);
        if (coda_begin != core_end) {
            throw std::runtime_error("core_layers / coda_layers are not adjacent (core ends at " +
                                     std::to_string(core_end) + ", coda starts at " +
                                     std::to_string(coda_begin) + ")");
        }
        const int core_len = core_end - core_begin;
        const int coda_len = coda_end - coda_begin;
        if (core_len <= 0 || coda_len <= 0) {
            throw std::runtime_error("empty core or coda layer range");
        }
        rep.core_begin = core_begin;
        rep.core_end = core_end;
        rep.coda_begin = coda_begin;
        rep.coda_end = coda_end;
        rep.layers = coda_end;

        const std::string coda_group = "coda_lora." + rep.profile;

        // Core LoRA: pass_1 is the first recurrent pass, pass_2 the second (T=3 in the
        // reference); both sets are stored unconditionally.
        passes_ = 2;
        rep.passes = passes_;
        core_loras_.resize(static_cast<std::size_t>(passes_) * core_len * 2);
        for (int pass = 1; pass <= passes_; ++pass) {
            const std::string group = "core_lora.pass_" + std::to_string(pass);
            for (int i = 0; i < core_len; ++i) {
                const int layer = core_begin + i;
                for (int kind = 0; kind < 2; ++kind) {
                    const std::string stem = group + "." + std::to_string(layer) + "." +
                                             (kind == 0 ? "attn" : "mlp");
                    const std::string an = stem + "_a.weight";
                    const std::string bn = stem + "_b.weight";
                    const safetensors::TensorInfo& ta = require_tensor(file, an);
                    const safetensors::TensorInfo& tb = require_tensor(file, bn);
                    require_bf16(ta);
                    require_bf16(tb);
                    if (ta.shape.size() != 2 || tb.shape.size() != 2) {
                        throw std::runtime_error("LoRA " + stem + " is not 2-D (a " +
                                                 shape_text(ta) + ", b " + shape_text(tb) + ")");
                    }
                    LoopLora lora;
                    lora.layer = layer;
                    lora.rank = static_cast<int>(ta.shape[0]);
                    lora.in_dim = static_cast<int>(ta.shape[1]);
                    lora.out_dim = static_cast<int>(tb.shape[0]);
                    if (lora.rank <= 0 || lora.rank > kLoopLoraRank ||
                        tb.shape[1] != lora.rank || lora.in_dim <= 0 || lora.out_dim <= 0) {
                        throw std::runtime_error("bad LoRA shapes for " + stem + " (a " +
                                                 shape_text(ta) + ", b " + shape_text(tb) + ")");
                    }
                    lora.a = file.read_f32(an);
                    lora.b = file.read_f32(bn);
                    for (float& v : lora.b) v *= kLoopLoraScale;
                    add_checksum(rep.groups, group, lora.a);
                    add_checksum(rep.groups, group, lora.b);
                    rep.consumed_tensors += 2;
                    core_loras_[(static_cast<std::size_t>(pass - 1) * core_len + i) * 2 + kind] =
                        std::move(lora);
                }
            }
        }

        // Coda LoRA for the chosen profile (TODO(loop): the compact profile is loadable
        // through the same path; its downstream selection hook lands with the L3 wiring).
        coda_loras_.resize(static_cast<std::size_t>(coda_len) * 2);
        for (int i = 0; i < coda_len; ++i) {
            const int layer = coda_begin + i;
            for (int kind = 0; kind < 2; ++kind) {
                const std::string stem = coda_group + "." + std::to_string(layer) + "." +
                                         (kind == 0 ? "attn" : "mlp");
                const std::string an = stem + "_a.weight";
                const std::string bn = stem + "_b.weight";
                const safetensors::TensorInfo& ta = require_tensor(file, an);
                const safetensors::TensorInfo& tb = require_tensor(file, bn);
                require_bf16(ta);
                require_bf16(tb);
                if (ta.shape.size() != 2 || tb.shape.size() != 2) {
                    throw std::runtime_error("LoRA " + stem + " is not 2-D (a " + shape_text(ta) +
                                             ", b " + shape_text(tb) + ")");
                }
                LoopLora lora;
                lora.layer = layer;
                lora.rank = static_cast<int>(ta.shape[0]);
                lora.in_dim = static_cast<int>(ta.shape[1]);
                lora.out_dim = static_cast<int>(tb.shape[0]);
                if (lora.rank <= 0 || lora.rank > kLoopLoraRank || tb.shape[1] != lora.rank ||
                    lora.in_dim <= 0 || lora.out_dim <= 0) {
                    throw std::runtime_error("bad LoRA shapes for " + stem + " (a " +
                                             shape_text(ta) + ", b " + shape_text(tb) + ")");
                }
                lora.a = file.read_f32(an);
                lora.b = file.read_f32(bn);
                for (float& v : lora.b) v *= kLoopLoraScale;
                add_checksum(rep.groups, coda_group, lora.a);
                add_checksum(rep.groups, coda_group, lora.b);
                rep.consumed_tensors += 2;
                coda_loras_[static_cast<std::size_t>(i) * 2 + kind] = std::move(lora);
            }
        }

        // Mixers: norm/gate are pre-folded in place (1 + norm, sigmoid(gate)).
        mixers_.resize(static_cast<std::size_t>(core_len));
        for (int i = 0; i < core_len; ++i) {
            const int layer = core_begin + i;
            const std::string pfx = "mixers." + std::to_string(layer) + ".";
            const safetensors::TensorInfo& tn = require_tensor(file, pfx + "norm.weight");
            const safetensors::TensorInfo& tg = require_tensor(file, pfx + "gate.weight");
            const safetensors::TensorInfo& ta = require_tensor(file, pfx + "mix_a.weight");
            const safetensors::TensorInfo& tb = require_tensor(file, pfx + "mix_b.weight");
            require_bf16(tn);
            require_bf16(tg);
            require_bf16(ta);
            require_bf16(tb);
            if (ta.shape.size() != 2 || tb.shape.size() != 2) {
                throw std::runtime_error("mixer at layer " + std::to_string(layer) +
                                         " has non-2-D mix_a/mix_b");
            }
            LoopMixer mx;
            mx.layer = layer;
            mx.rank = static_cast<int>(ta.shape[0]);
            mx.hidden = static_cast<int>(ta.shape[1]);
            if (mx.rank <= 0 || mx.hidden <= 0 || tb.shape[0] != mx.hidden ||
                tb.shape[1] != mx.rank || static_cast<int>(tn.numel()) != mx.hidden ||
                static_cast<int>(tg.numel()) != mx.hidden) {
                throw std::runtime_error("mixer shape mismatch at layer " +
                                         std::to_string(layer) + " (norm " + shape_text(tn) +
                                         ", gate " + shape_text(tg) + ", mix_a " +
                                         shape_text(ta) + ", mix_b " + shape_text(tb) + ")");
            }
            mx.norm = file.read_f32(pfx + "norm.weight");
            mx.gate = file.read_f32(pfx + "gate.weight");
            mx.mix_a = file.read_f32(pfx + "mix_a.weight");
            mx.mix_b = file.read_f32(pfx + "mix_b.weight");
            for (float& v : mx.norm) v += 1.0f;
            for (float& v : mx.gate) v = 1.0f / (1.0f + std::exp(-v));
            add_checksum(rep.groups, "mixers", mx.norm);
            add_checksum(rep.groups, "mixers", mx.gate);
            add_checksum(rep.groups, "mixers", mx.mix_a);
            add_checksum(rep.groups, "mixers", mx.mix_b);
            rep.consumed_tensors += 4;
            mixers_[static_cast<std::size_t>(i)] = std::move(mx);
        }

        // meta.cd_omega: per-coda-layer LoopCD weights, clamped like the reference loader.
        const safetensors::TensorInfo& tcd = require_tensor(file, "meta.cd_omega");
        require_bf16(tcd);
        if (static_cast<int>(tcd.numel()) < coda_len) {
            throw std::runtime_error("meta.cd_omega is shorter than the coda (" +
                                     std::to_string(tcd.numel()) + " < " +
                                     std::to_string(coda_len) + ")");
        }
        cd_omega_ = file.read_f32("meta.cd_omega");
        cd_omega_.resize(static_cast<std::size_t>(coda_len));
        for (float& v : cd_omega_) v = std::min(1.0f, std::max(0.0f, v));
        add_checksum(rep.groups, "meta.cd_omega", cd_omega_);
        rep.consumed_tensors += 1;

        // Geometry checks: every layer shares one stream width and one rank.
        const int stream_dim = core_loras_.front().in_dim;
        const int lora_rank = core_loras_.front().rank;
        const int hidden = mixers_.front().hidden;
        const int mixer_rank = mixers_.front().rank;
        for (const LoopLora& l : core_loras_) {
            if (l.in_dim != stream_dim || l.out_dim != stream_dim) {
                throw std::runtime_error("core LoRA at layer " + std::to_string(l.layer) +
                                         " has in/out dimensions other than " +
                                         std::to_string(stream_dim));
            }
        }
        for (const LoopLora& l : coda_loras_) {
            if (l.in_dim != stream_dim || l.out_dim != stream_dim) {
                throw std::runtime_error("coda LoRA at layer " + std::to_string(l.layer) +
                                         " has in/out dimensions other than " +
                                         std::to_string(stream_dim));
            }
        }
        for (const LoopMixer& m : mixers_) {
            if (m.hidden != hidden || m.rank != mixer_rank) {
                throw std::runtime_error("mixer at layer " + std::to_string(m.layer) +
                                         " differs in hidden/rank from layer " +
                                         std::to_string(mixers_.front().layer));
            }
        }
        if (lora_rank != kLoopLoraRank) {
            throw std::runtime_error("LoRA rank is " + std::to_string(lora_rank) + ", expected " +
                                     std::to_string(kLoopLoraRank) + " for the 0.25 pre-fold");
        }
        if (stream_dim != kLoopStreamDim || hidden != kLoopHidden ||
            mixer_rank != kLoopMixerRank) {
            throw std::runtime_error("adapter geometry is not the Qwen4 loop geometry");
        }
        const int hc = hidden / stream_dim;  // kLoopHc by the constants above

        core_begin_ = core_begin;
        core_end_ = core_end;
        coda_begin_ = coda_begin;
        coda_end_ = coda_end;
        lora_rank_ = lora_rank;
        mixer_rank_ = mixer_rank;
        stream_dim_ = stream_dim;
        hc_ = hc;
        hidden_ = hidden;
        profile_ = profile;
        loaded_ = true;
        rep.lora_rank = lora_rank;
        rep.mixer_rank = mixer_rank;
        rep.stream_dim = stream_dim;
        rep.hc = hc;
        rep.hidden = hidden;
        rep.ok = true;
    } catch (const std::exception& e) {
        clear();
        rep.ok = false;
        rep.error = e.what();
    }
    return rep;
}

const LoopMixer* LoopAdapter::mixer(int layer) const noexcept {
    if (!loaded_ || layer < core_begin_ || layer >= core_end_) return nullptr;
    return &mixers_[static_cast<std::size_t>(layer - core_begin_)];
}

const LoopLora* LoopAdapter::core_lora(int pass, int layer, bool mlp) const noexcept {
    if (!loaded_ || pass < 1 || pass > passes_ || layer < core_begin_ || layer >= core_end_) {
        return nullptr;
    }
    const int core_len = core_end_ - core_begin_;
    const std::size_t index =
        (static_cast<std::size_t>(pass - 1) * core_len + (layer - core_begin_)) * 2 +
        (mlp ? 1 : 0);
    return &core_loras_[index];
}

const LoopLora* LoopAdapter::coda_lora(int layer, bool mlp) const noexcept {
    if (!loaded_ || layer < coda_begin_ || layer >= coda_end_) return nullptr;
    return &coda_loras_[static_cast<std::size_t>(layer - coda_begin_) * 2 + (mlp ? 1 : 0)];
}

}  // namespace seppia::models::qwen4
