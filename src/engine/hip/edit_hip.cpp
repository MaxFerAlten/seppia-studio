// HIP backend shim (P3.2d): seppia::edit::load for HIP builds. Lives in
// src/engine/hip (moved from models/common 2026-12-12: common must stay
// model-agnostic — perf-lint layer-include-leak — and the only edit::load
// consumers are engine/hip live.cpp + validate.cpp; engine may include family
// headers, common may not).
//
// WHY this file exists: upstream edit::load lives in models/inkling2/inkling2.cpp
// (lines 37-75), a CUDA-only TU — the inkling2 family is gated on the HIP
// backend (engine/hip/session.cpp), so that TU never compiles here, yet the
// engine references edit::load (engine/hip/live.cpp, validate.cpp). The
// function body is fully generic (edit::parse + DeviceBuffer + async H2D copy
// + sync_setup; zero inkling2 logic), so it is reproduced here against the
// core/hip seams. edit::parse itself lives in models/inkling2/edit.cpp, which
// IS in the HIP closure via seppia_model_inkling2_host.
//
// COPIED FROM models/inkling2/inkling2.cpp:37-75 at P3.2d; keep in sync if
// upstream evolves edit::load. The CUDA build does not compile this file
// (HIP-only path via seppia_engine_hip), so the original remains
// authoritative there.
#include "models/inkling2/edit.h"

#include "core/hip/check.h"
#include "core/hip/memory.h"
#include "core/host/check.h"
#include "seppia/edit.h"

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace seppia::edit {
namespace {

const float* resolve_ptr(const std::byte* base, std::size_t offset) noexcept {
    if (offset == k_no_offset) return nullptr;
    return reinterpret_cast<const float*>(base + offset);
}

void delete_device_buffer(void* p) { delete static_cast<hip::DeviceBuffer*>(p); }

}  // namespace

Plan load(const Settings& settings, Stream stream, const ModelConfig& cfg) {
    const ParsedPlan parsed = parse(settings);
    Plan plan{};
    if (parsed.kind == Kind::none || parsed.blob.empty()) return plan;

    const int visits = cfg.effective_visits();
    SEPPIA_CHECK(visits > 0 && static_cast<std::size_t>(visits) == parsed.attn.size() &&
                     static_cast<std::size_t>(visits) == parsed.mlp.size(),
                 "edit::load: ModelConfig effective_visits mismatch with edit plan");
    const std::size_t n_visits = static_cast<std::size_t>(visits);

    std::unique_ptr<void, void (*)(void*)> owner(new hip::DeviceBuffer(parsed.blob.size()),
                                                 &delete_device_buffer);
    auto* buf = static_cast<hip::DeviceBuffer*>(owner.get());
    buf->copy_from_host_async(parsed.blob.data(), parsed.blob.size(), stream);
    hip::sync_setup(stream);

    const auto* base = static_cast<const std::byte*>(buf->data());
    plan.attn.resize(n_visits);
    plan.mlp.resize(n_visits);
    auto populate = [&](std::span<const VisitOffsets> src, std::vector<Visit>& dst) {
        for (std::size_t v = 0; v < n_visits; ++v) {
            dst[v].ablation_dir = resolve_ptr(base, src[v].ablation_dir_off);
            dst[v].ablation_detector = resolve_ptr(base, src[v].ablation_detector_off);
            dst[v].ablation_params = resolve_ptr(base, src[v].ablation_params_off);
            dst[v].steer_vec = resolve_ptr(base, src[v].steer_vec_off);
            dst[v].steer_alpha = src[v].steer_alpha;
            dst[v].ablation = src[v].ablation;
        }
    };

    plan.kind = parsed.kind;
    plan.hash = parsed.hash;
    populate(parsed.attn, plan.attn);
    populate(parsed.mlp, plan.mlp);
    plan.device_owner = std::move(owner);
    return plan;
}

}  // namespace seppia::edit
