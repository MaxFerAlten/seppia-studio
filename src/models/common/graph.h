#pragma once

// Backend seam (P3.2c): seppia::Stream is the stream type on both backends
// (include/seppia/types.h); graph/capture API names are #ifdef-gated below.
// HIP mirrors the CUDA graph API 1:1 except hipGraphInstantiate, which takes
// 5 args; the flags form is hipGraphInstantiateWithFlags (verified against
// ROCm 7.2.4 headers on the build server).
#include "seppia/types.h"

#ifdef SEPPIA_HIP_BACKEND
#include "core/hip/check.h"

#include <hip/hip_runtime.h>
#else
#include "core/cuda/check.h"

#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <utility>
#include <variant>
#include <vector>

namespace seppia::model {

inline constexpr std::size_t k_max_graph_entries = 4;

enum class GraphReplay : std::uint8_t { hit, captured, fallback };

struct GraphCaptureResult {
    GraphReplay status = GraphReplay::fallback;
    const char* error = nullptr;
};

namespace detail {

inline bool is_capture_exception(const std::exception& e) noexcept {
    const char* msg = e.what();
    return msg &&
           (std::strstr(msg, "Capture") != nullptr || std::strstr(msg, "capture") != nullptr);
}

struct CaptureGuard {
    Stream stream = nullptr;
    bool active = false;

    explicit CaptureGuard(Stream s) noexcept : stream(s), active(true) {}
    ~CaptureGuard() noexcept {
        if (!active) return;
#ifdef SEPPIA_HIP_BACKEND
        hipGraph_t discarded = nullptr;
        (void)hipStreamEndCapture(stream, &discarded);
        if (discarded) (void)hipGraphDestroy(discarded);
        (void)hipGetLastError();
#else
        cudaGraph_t discarded = nullptr;
        (void)cudaStreamEndCapture(stream, &discarded);
        if (discarded) cudaGraphDestroy(discarded);
        (void)cudaGetLastError();
#endif
    }
    CaptureGuard(const CaptureGuard&) = delete;
    CaptureGuard& operator=(const CaptureGuard&) = delete;
    void disarm() noexcept { active = false; }
};

struct GraphHandle {
#ifdef SEPPIA_HIP_BACKEND
    hipGraph_t graph = nullptr;
#else
    cudaGraph_t graph = nullptr;
#endif
    GraphHandle() = default;
    ~GraphHandle() noexcept {
        if (graph) {
#ifdef SEPPIA_HIP_BACKEND
            (void)hipGraphDestroy(graph);
#else
            cudaGraphDestroy(graph);
#endif
        }
    }
    GraphHandle(const GraphHandle&) = delete;
    GraphHandle& operator=(const GraphHandle&) = delete;
};

struct GraphExecHandle {
#ifdef SEPPIA_HIP_BACKEND
    hipGraphExec_t exec = nullptr;
#else
    cudaGraphExec_t exec = nullptr;
#endif
    GraphExecHandle() = default;
    ~GraphExecHandle() noexcept {
        if (exec) {
#ifdef SEPPIA_HIP_BACKEND
            (void)hipGraphExecDestroy(exec);
#else
            cudaGraphExecDestroy(exec);
#endif
        }
    }
    GraphExecHandle(const GraphExecHandle&) = delete;
    GraphExecHandle& operator=(const GraphExecHandle&) = delete;
#ifdef SEPPIA_HIP_BACKEND
    hipGraphExec_t release() noexcept { return std::exchange(exec, nullptr); }
#else
    cudaGraphExec_t release() noexcept { return std::exchange(exec, nullptr); }
#endif
};

}

template <class Key, class Payload = std::monostate>
struct GraphCacheEntry {
    Key key{};
#ifdef SEPPIA_HIP_BACKEND
    hipGraphExec_t exec = nullptr;
#else
    cudaGraphExec_t exec = nullptr;
#endif
    Payload payload{};
    std::uint64_t last_use = 0;
};

template <class Key, class Payload = std::monostate, std::size_t MaxEntries = k_max_graph_entries>
struct GraphCache {
    std::vector<GraphCacheEntry<Key, Payload>> entries;
    std::uint64_t clock = 0;

    GraphCache() = default;
    ~GraphCache() noexcept { clear(); }
    GraphCache(const GraphCache&) = delete;
    GraphCache& operator=(const GraphCache&) = delete;

    bool contains(const Key& key) const {
        return std::any_of(entries.begin(), entries.end(),
                           [&](const auto& e) { return e.key == key; });
    }

    GraphCacheEntry<Key, Payload>* find(const Key& key) {
        for (auto& entry : entries) {
            if (entry.key == key) {
                entry.last_use = ++clock;
                return &entry;
            }
        }
        return nullptr;
    }

#ifdef SEPPIA_HIP_BACKEND
    GraphCacheEntry<Key, Payload>& insert(const Key& key, hipGraphExec_t exec,
                                          Payload payload = {}) {
#else
    GraphCacheEntry<Key, Payload>& insert(const Key& key, cudaGraphExec_t exec,
                                          Payload payload = {}) {
#endif
        if (entries.size() >= MaxEntries) {
            auto victim = std::min_element(entries.begin(), entries.end(),
                                           [](const auto& a, const auto& b) {
                                               return a.last_use < b.last_use;
                                           });
            if (victim->exec) {
#ifdef SEPPIA_HIP_BACKEND
                (void)hipGraphExecDestroy(victim->exec);
#else
                cudaGraphExecDestroy(victim->exec);
#endif
            }
            entries.erase(victim);
        }
        entries.push_back(GraphCacheEntry<Key, Payload>{key, exec, std::move(payload), ++clock});
        return entries.back();
    }

    void clear() noexcept {
        for (auto& entry : entries) {
            if (entry.exec) {
#ifdef SEPPIA_HIP_BACKEND
                (void)hipGraphExecDestroy(entry.exec);
#else
                cudaGraphExecDestroy(entry.exec);
#endif
                entry.exec = nullptr;
            }
        }
        entries.clear();
    }
};

template <class Key, class Payload, std::size_t MaxEntries, class RunFn, class MakePayloadFn>
GraphCaptureResult capture_or_replay(GraphCache<Key, Payload, MaxEntries>& cache, const Key& key,
                                     Stream stream, RunFn&& run_capture,
                                     MakePayloadFn&& make_payload,
                                     GraphCacheEntry<Key, Payload>** out_entry = nullptr) {
    if (auto* hit = cache.find(key)) {
#ifdef SEPPIA_HIP_BACKEND
        HIP_CHECK(hipGraphLaunch(hit->exec, stream));
#else
        CUDA_CHECK(cudaGraphLaunch(hit->exec, stream));
#endif
        if (out_entry) *out_entry = hit;
        return {GraphReplay::hit, nullptr};
    }
#ifdef SEPPIA_HIP_BACKEND
    const hipError_t begin_err =
        hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
    if (begin_err != hipSuccess) return {GraphReplay::fallback, hipGetErrorName(begin_err)};
#else
    const cudaError_t begin_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (begin_err != cudaSuccess) return {GraphReplay::fallback, cudaGetErrorName(begin_err)};
#endif

    detail::GraphHandle captured;
#ifdef SEPPIA_HIP_BACKEND
    hipError_t end_err = hipSuccess;
#else
    cudaError_t end_err = cudaSuccess;
#endif
    {
        detail::CaptureGuard cap_guard(stream);
        try {
            run_capture();
        } catch (const std::exception& e) {
#ifdef SEPPIA_HIP_BACKEND
            hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
            (void)hipStreamGetCaptureInfo(stream, &cap_status, nullptr);
            if (cap_status != hipStreamCaptureStatusInvalidated &&
                !detail::is_capture_exception(e)) {
                throw;
            }
            cap_guard.disarm();
            hipGraph_t discarded = nullptr;
            end_err = hipStreamEndCapture(stream, &discarded);
            if (discarded) (void)hipGraphDestroy(discarded);
            return {GraphReplay::fallback,
                    end_err != hipSuccess ? hipGetErrorName(end_err) : "capture_error"};
#else
            cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
            (void)cudaStreamGetCaptureInfo(stream, &cap_status, nullptr);
            if (cap_status != cudaStreamCaptureStatusInvalidated &&
                !detail::is_capture_exception(e)) {
                throw;
            }
            cap_guard.disarm();
            cudaGraph_t discarded = nullptr;
            end_err = cudaStreamEndCapture(stream, &discarded);
            if (discarded) cudaGraphDestroy(discarded);
            return {GraphReplay::fallback,
                    end_err != cudaSuccess ? cudaGetErrorName(end_err) : "capture_error"};
#endif
        }
        cap_guard.disarm();
#ifdef SEPPIA_HIP_BACKEND
        end_err = hipStreamEndCapture(stream, &captured.graph);
#else
        end_err = cudaStreamEndCapture(stream, &captured.graph);
#endif
    }
#ifdef SEPPIA_HIP_BACKEND
    if (end_err != hipSuccess || captured.graph == nullptr) {
        return {GraphReplay::fallback, hipGetErrorName(end_err)};
    }
#else
    if (end_err != cudaSuccess || captured.graph == nullptr) {
        return {GraphReplay::fallback, cudaGetErrorName(end_err)};
    }
#endif

    detail::GraphExecHandle exec_guard;
#ifdef SEPPIA_HIP_BACKEND
    const hipError_t inst_err =
        hipGraphInstantiateWithFlags(&exec_guard.exec, captured.graph, 0);
    if (inst_err != hipSuccess || exec_guard.exec == nullptr) {
        return {GraphReplay::fallback, hipGetErrorName(inst_err)};
    }
#else
    const cudaError_t inst_err = cudaGraphInstantiate(&exec_guard.exec, captured.graph, 0);
    if (inst_err != cudaSuccess || exec_guard.exec == nullptr) {
        return {GraphReplay::fallback, cudaGetErrorName(inst_err)};
    }
#endif

    auto& inserted = cache.insert(key, exec_guard.exec, make_payload());
#ifdef SEPPIA_HIP_BACKEND
    const hipGraphExec_t exec = exec_guard.release();
    HIP_CHECK(hipGraphLaunch(exec, stream));
#else
    const cudaGraphExec_t exec = exec_guard.release();
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
#endif
    if (out_entry) *out_entry = &inserted;
    return {GraphReplay::captured, nullptr};
}

template <class Key, class Payload, std::size_t MaxEntries, class RunFn>
GraphCaptureResult capture_or_replay(GraphCache<Key, Payload, MaxEntries>& cache, const Key& key,
                                     Stream stream, RunFn&& run_capture) {
    return capture_or_replay(cache, key, stream, std::forward<RunFn>(run_capture),
                             [] { return Payload{}; });
}

}
