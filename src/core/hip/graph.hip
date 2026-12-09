#include "core/hip/graph.h"

#include "core/hip/check.h"

#include <stdexcept>
#include <utility>

namespace seppia::hip {

Graph::~Graph() noexcept { reset(); }

Graph::Graph(Graph&& other) noexcept
    : graph_(std::exchange(other.graph_, nullptr)),
      exec_(std::exchange(other.exec_, nullptr)) {}

Graph& Graph::operator=(Graph&& other) noexcept {
    if (this != &other) {
        reset();
        graph_ = std::exchange(other.graph_, nullptr);
        exec_ = std::exchange(other.exec_, nullptr);
    }
    return *this;
}

void Graph::capture(hipStream_t stream, const std::function<void()>& body) {
    reset();
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    try {
        body();
    } catch (...) {
        hipGraph_t discard = nullptr;
        (void)hipStreamEndCapture(stream, &discard);
        if (discard != nullptr) (void)hipGraphDestroy(discard);
        throw;
    }
    hipGraph_t captured = nullptr;
    const hipError_t err = hipStreamEndCapture(stream, &captured);
    if (err != hipSuccess) {
        if (captured != nullptr) (void)hipGraphDestroy(captured);
        HIP_CHECK(err);
    }
    graph_ = captured;
}

void Graph::instantiate(hipStream_t upload_stream) {
    if (graph_ == nullptr) throw std::logic_error("hip::Graph::instantiate: empty graph");
    if (exec_ != nullptr) {
        (void)hipGraphExecDestroy(exec_);
        exec_ = nullptr;
    }
    hipGraphExec_t instantiated = nullptr;
    const hipError_t err = hipGraphInstantiateWithFlags(&instantiated, graph_, 0);
    if (err != hipSuccess) {
        if (instantiated != nullptr) (void)hipGraphExecDestroy(instantiated);
        HIP_CHECK(err);
    }
    exec_ = instantiated;
    if (upload_stream != nullptr) HIP_CHECK(hipGraphUpload(exec_, upload_stream));
}

void Graph::launch(hipStream_t stream) const {
    if (exec_ == nullptr) throw std::logic_error("hip::Graph::launch: empty executable");
    HIP_CHECK(hipGraphLaunch(exec_, stream));
}

void Graph::reset() noexcept {
    if (exec_ != nullptr) {
        (void)hipGraphExecDestroy(exec_);
        exec_ = nullptr;
    }
    if (graph_ != nullptr) {
        (void)hipGraphDestroy(graph_);
        graph_ = nullptr;
    }
}

}  // namespace seppia::hip
