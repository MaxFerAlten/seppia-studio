#pragma once

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

namespace seppia::hip {

inline void check(hipError_t error, const char* expr, const char* file, int line) {
    if (error != hipSuccess) {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + expr +
                                 ": " + hipGetErrorName(error) + ": " +
                                 hipGetErrorString(error));
    }
}

inline void sync_download(hipStream_t stream) {
    check(hipStreamSynchronize(stream), "hipStreamSynchronize", __FILE__, __LINE__);
}

inline void sync_setup(hipStream_t stream) {
    check(hipStreamSynchronize(stream), "hipStreamSynchronize", __FILE__, __LINE__);
}

inline void drain_teardown(hipStream_t stream) noexcept {
    if (stream != nullptr) (void)hipStreamSynchronize(stream);
}

}  // namespace seppia::hip

#define HIP_CHECK(expr) ::seppia::hip::check((expr), #expr, __FILE__, __LINE__)
