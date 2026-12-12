// Fail-loud stubs for the HIP-only loop (T>1) kernels; unreachable on CUDA (loop is inert).
#include "kernels/loop/loop_cuda_stub.h"

#include <stdexcept>

namespace seppia::kernels::loop {
namespace {
[[noreturn]] void unsupported() {
    throw std::runtime_error("loop (T>1) kernels are not supported on the CUDA backend");
}
}  // namespace

void cvt_bf16_to_f32(const __nv_bfloat16*, float*, int, cudaStream_t) { unsupported(); }
void cvt_f32_to_bf16(const float*, __nv_bfloat16*, int, cudaStream_t) { unsupported(); }

void lora_delta(const float*, const float*, const float*, float*, int, int, int, int, const float*,
                float, float*, cudaStream_t) {
    unsupported();
}

void cross_pass_mixer(float*, const float*, const float*, const float*, const float*, const float*,
                      int, int, int, float, float*, cudaStream_t) {
    unsupported();
}

}  // namespace seppia::kernels::loop
