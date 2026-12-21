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

class DeviceGuard {
  public:
    explicit DeviceGuard(int target_device) {
        if (target_device < 0) return;
        check(hipGetDevice(&prev_device_), "hipGetDevice", __FILE__, __LINE__);
        if (target_device != prev_device_) {
            check(hipSetDevice(target_device), "hipSetDevice", __FILE__, __LINE__);
            switched_ = true;
        }
    }
    ~DeviceGuard() noexcept {
        if (switched_ && hipSetDevice(prev_device_) != hipSuccess) {
            (void)hipGetLastError();
        }
    }
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;

  private:
    int prev_device_ = -1;
    bool switched_ = false;
};

class NothrowDeviceGuard {
  public:
    explicit NothrowDeviceGuard(int target_device) noexcept {
        if (target_device < 0) return;
        if (hipGetDevice(&prev_device_) != hipSuccess) {
            (void)hipGetLastError();
            return;
        }
        if (target_device != prev_device_) {
            if (hipSetDevice(target_device) == hipSuccess) {
                switched_ = true;
            } else {
                (void)hipGetLastError();
            }
        }
    }
    ~NothrowDeviceGuard() noexcept {
        if (switched_ && hipSetDevice(prev_device_) != hipSuccess) {
            (void)hipGetLastError();
        }
    }
    NothrowDeviceGuard(const NothrowDeviceGuard&) = delete;
    NothrowDeviceGuard& operator=(const NothrowDeviceGuard&) = delete;

  private:
    int prev_device_ = -1;
    bool switched_ = false;
};

}  // namespace seppia::hip

#define HIP_CHECK(expr) ::seppia::hip::check((expr), #expr, __FILE__, __LINE__)
