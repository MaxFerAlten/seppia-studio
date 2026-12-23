#pragma once

#include "core/hip/check.h"

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <utility>

namespace seppia::hip {

class OwnedStream {
  public:
    OwnedStream() noexcept = default;
    ~OwnedStream() noexcept { reset(); }

    OwnedStream(const OwnedStream&) = delete;
    OwnedStream& operator=(const OwnedStream&) = delete;

    OwnedStream(OwnedStream&& other) noexcept : stream_(std::exchange(other.stream_, nullptr)) {}
    OwnedStream& operator=(OwnedStream&& other) noexcept {
        if (this != &other) {
            reset();
            stream_ = std::exchange(other.stream_, nullptr);
        }
        return *this;
    }

    static OwnedStream create(bool high_priority = false) {
        OwnedStream out;
        if (high_priority) {
            int least = 0;
            int greatest = 0;
            HIP_CHECK(hipDeviceGetStreamPriorityRange(&least, &greatest));
            HIP_CHECK(hipStreamCreateWithPriority(&out.stream_, hipStreamNonBlocking, greatest));
        } else {
            HIP_CHECK(hipStreamCreateWithFlags(&out.stream_, hipStreamNonBlocking));
        }
        return out;
    }

    hipStream_t get() const noexcept { return stream_; }
    explicit operator bool() const noexcept { return stream_ != nullptr; }

    void reset() noexcept {
        if (stream_ != nullptr) {
            (void)hipStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

  private:
    hipStream_t stream_ = nullptr;
};

class Event {
  public:
    Event() noexcept = default;
    ~Event() noexcept { reset(); }

    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    Event(Event&& other) noexcept : event_(std::exchange(other.event_, nullptr)) {}
    Event& operator=(Event&& other) noexcept {
        if (this != &other) {
            reset();
            event_ = std::exchange(other.event_, nullptr);
        }
        return *this;
    }

    static Event create(unsigned int flags = hipEventDisableTiming) {
        Event out;
        HIP_CHECK(hipEventCreateWithFlags(&out.event_, flags));
        return out;
    }

    void record(hipStream_t stream) {
        if (event_ == nullptr) throw std::logic_error("hip::Event::record: empty event");
        HIP_CHECK(hipEventRecord(event_, stream));
    }

    void wait(hipStream_t stream) const {
        if (event_ == nullptr) throw std::logic_error("hip::Event::wait: empty event");
        HIP_CHECK(hipStreamWaitEvent(stream, event_, 0));
    }

    void sync() const {
        if (event_ == nullptr) throw std::logic_error("hip::Event::sync: empty event");
        HIP_CHECK(hipEventSynchronize(event_));
    }

    void sync_noexcept() const noexcept {
        if (event_ != nullptr) (void)hipEventSynchronize(event_);
    }

    hipEvent_t get() const noexcept { return event_; }
    explicit operator bool() const noexcept { return event_ != nullptr; }

    void reset() noexcept {
        if (event_ != nullptr) {
            (void)hipEventDestroy(event_);
            event_ = nullptr;
        }
    }

  private:
    hipEvent_t event_ = nullptr;
};

inline void sync_download(const Event& ev) { ev.sync(); }
inline void sync_stage(const Event& ev) { ev.sync(); }
inline void sync_setup(const Event& ev) { ev.sync(); }
inline void sync_diagnostic(const Event& ev) { ev.sync(); }
inline void drain_teardown(const Event& ev) noexcept { ev.sync_noexcept(); }

}  // namespace seppia::hip
