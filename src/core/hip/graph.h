#pragma once

#include <hip/hip_runtime.h>

#include <functional>

namespace seppia::hip {

class Graph {
  public:
    Graph() noexcept = default;
    ~Graph() noexcept;

    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;
    Graph(Graph&& other) noexcept;
    Graph& operator=(Graph&& other) noexcept;

    void capture(hipStream_t stream, const std::function<void()>& body);
    void instantiate(hipStream_t upload_stream = nullptr);
    void launch(hipStream_t stream) const;
    void reset() noexcept;

    bool is_ready() const noexcept { return exec_ != nullptr; }

    // TODO(conditional graphs: AMD fallback at engine level)
    // CUDA's capture_switch (cudaGraphConditionalHandle + cudaGraphCondTypeSwitch)
    // has no HIP equivalent (verified: absent from ROCm headers); the per-width
    // replay fallback is an engine-integration concern, not a core one.

  private:
    hipGraph_t graph_ = nullptr;
    hipGraphExec_t exec_ = nullptr;
};

}  // namespace seppia::hip
