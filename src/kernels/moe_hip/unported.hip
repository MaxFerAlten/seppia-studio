// SPDX-License-Identifier: MIT
// HIP fail-loud stubs for the moe kernels that have no gfx1151 port yet.
// The nvfp4 bf16-tensor-core decode launchers (kernels/moe/nvfp4_decode.cu),
// the fused s8tc decode launchers (kernels/moe/s8tc_decode.cu), the LoRA
// fused launchers (kernels/moe/lora_*.cu) and the nvfp4/mxfp4/mxfp4-w4a8/
// mxfp8-120a prefill GEMM families are CUDA-only. Their routing predicates
// (supports_*, wgemm_*_supported) answer false inline in kernels/moe_hip/
// moe.h, so guarded callers fall back to the bf16/exl3 paths; these throw
// only if an unguarded call path ever runs. See docs/HIP.md "Known
// limitations".

#include "core/check.h"
#include "kernels/moe_hip/nvfp4_decode.h"

namespace seppia::kernels::moe {

void up_nvfp4_bf16tc(const uint16_t* /*x_bf16*/, int /*m*/, const int32_t* /*idx*/,
                     const Expert& /*expert*/, uint16_t* /*out_bf16*/, const Workspace* /*ws*/,
                     const LaunchPolicy& /*policy*/, hipStream_t /*stream*/,
                     const Shape& /*shape*/, const float2* /*delta_gu*/) {
    SEPPIA_CHECK(false, "moe::up_nvfp4_bf16tc is not ported to the HIP backend");
}

void down_nvfp4_bf16tc(const uint16_t* /*act_bf16*/, int /*m*/, const int32_t* /*idx*/,
                       const float* /*wts*/, const Expert& /*expert*/, const float* /*conv_w*/,
                       float* /*conv_state*/, float* /*out_f32*/, float* /*conv_hist_f32*/,
                       const uint8_t* /*tree_mask*/, const Workspace& /*ws*/,
                       const LaunchPolicy& /*policy*/, hipStream_t /*stream*/,
                       const Shape& /*shape*/, const float* /*y_shared*/) {
    SEPPIA_CHECK(false, "moe::down_nvfp4_bf16tc is not ported to the HIP backend");
}

void down_nvfp4_bf16tc_hc_write(const uint16_t* /*act_bf16*/, int /*m*/, const int32_t* /*idx*/,
                                const float* /*wts*/, const Expert& /*expert*/,
                                const HcWrite& /*hc*/, const Workspace& /*ws*/,
                                const LaunchPolicy& /*policy*/, hipStream_t /*stream*/,
                                const Shape& /*shape*/) {
    SEPPIA_CHECK(false, "moe::down_nvfp4_bf16tc_hc_write is not ported to the HIP backend");
}

const float* up_down_nvfp4_slots(const uint16_t* /*x_bf16*/, int /*m*/, const int32_t* /*idx*/,
                                 const float* /*wts*/, const Expert& /*expert*/,
                                 const Workspace& /*ws*/, const LaunchPolicy& /*policy*/,
                                 hipStream_t /*stream*/, const Shape& /*shape*/,
                                 const float2* /*delta_gu*/) {
    SEPPIA_CHECK(false, "moe::up_down_nvfp4_slots is not ported to the HIP backend");
    return nullptr;
}

void up_down_s8tc(const uint16_t* /*x_bf16*/, int /*m*/, const int32_t* /*idx*/,
                  const float* /*wts*/, const Expert& /*expert*/, const float* /*conv_w*/,
                  float* /*conv_state*/, float* /*out_f32*/, float* /*conv_hist_f32*/,
                  const uint8_t* /*tree_mask*/, const Workspace& /*ws*/,
                  const LaunchPolicy& /*policy*/, hipStream_t /*stream*/,
                  const Shape& /*shape*/, const float2* /*delta_gu*/,
                  const int32_t* /*x_q8_qs*/, const float* /*x_q8_ds*/,
                  hipEvent_t /*down_ready*/) {
    SEPPIA_CHECK(false, "moe::up_down_s8tc is not ported to the HIP backend");
}

const float* up_down_s8tc_slots(const uint16_t* /*x_bf16*/, int /*m*/, const int32_t* /*idx*/,
                                const float* /*wts*/, const Expert& /*expert*/,
                                const Workspace& /*ws*/, const LaunchPolicy& /*policy*/,
                                hipStream_t /*stream*/, const Shape& /*shape*/,
                                const float2* /*delta_gu*/, const int32_t* /*x_q8_qs*/,
                                const float* /*x_q8_ds*/, const SharedExpert* /*shared*/,
                                hipEvent_t /*down_ready*/) {
    SEPPIA_CHECK(false, "moe::up_down_s8tc_slots is not ported to the HIP backend");
    return nullptr;
}

void lora_gate_up_decode(const uint16_t* /*x_bf16*/, int /*m*/, const int32_t* /*idx*/,
                         const ExpertLora& /*lora*/, float2* /*delta_gu*/, float* /*z_buf*/,
                         const Shape& /*shape*/, hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::lora_gate_up_decode is not ported to the HIP backend");
}

void lora_gate_up_prefill(const uint16_t* /*x_bf16*/, int /*tokens*/, const int32_t* /*idx*/,
                          const RouteWork& /*work*/, const ExpertLora& /*lora*/,
                          float2* /*delta_gu*/, float* /*z_buf*/, const Shape& /*shape*/,
                          hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::lora_gate_up_prefill is not ported to the HIP backend");
}

void lora_down_decode(const uint16_t* /*act_bf16*/, int /*m*/, const int32_t* /*idx*/,
                      const float* /*wts*/, const ExpertLora& /*lora*/, const float* /*conv_w*/,
                      float* /*conv_state*/, float* /*out_f32*/, float* /*conv_hist_f32*/,
                      const uint8_t* /*tree_mask*/, float* /*z_buf*/, float* /*z_sum*/,
                      const Shape& /*shape*/, hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::lora_down_decode is not ported to the HIP backend");
}

void lora_down_prefill(const uint16_t* /*act_bf16*/, int /*tokens*/, const int32_t* /*idx*/,
                       const float* /*wts*/, const RouteWork& /*work*/,
                       const ExpertLora& /*lora*/, uint16_t* /*out_bf16*/,
                       int32_t* /*slot_to_pos*/, float* /*z_buf*/, float* /*z_sum*/,
                       const Shape& /*shape*/, hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::lora_down_prefill is not ported to the HIP backend");
}

void quantize_nvfp4(const uint16_t* /*x_bf16*/, int /*rows*/, int /*cols*/, uint8_t* /*out_codes*/,
                    uint8_t* /*out_scales*/, float* /*out_factors*/, hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::quantize_nvfp4 is not ported to the HIP backend");
}

void wgemm_gate_up_nvfp4(const Expert& /*expert*/, const uint8_t* /*x_codes*/,
                         const uint8_t* /*x_scales*/, const float* /*x_factors*/, int /*tokens*/,
                         const RouteWork& /*work*/, uint16_t* /*act_bf16*/,
                         const LaunchPolicy& /*policy*/, hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::wgemm_gate_up_nvfp4 is not ported to the HIP backend");
}

void wgemm_down_nvfp4(const Expert& /*expert*/, const uint8_t* /*act_codes*/,
                      const uint8_t* /*act_scales*/, const float* /*act_factors*/, int /*tokens*/,
                      const RouteWork& /*work*/, uint16_t* /*down_bf16*/,
                      const LaunchPolicy& /*policy*/, hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::wgemm_down_nvfp4 is not ported to the HIP backend");
}

void quantize_mxfp4(const uint16_t* /*x_bf16*/, int /*rows*/, int /*cols*/, uint8_t* /*out_codes*/,
                    uint8_t* /*out_scales*/, hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::quantize_mxfp4 is not ported to the HIP backend");
}

void wgemm_gate_up_mxfp4(const Expert& /*expert*/, const uint8_t* /*x_codes*/,
                         const uint8_t* /*x_scales*/, int /*tokens*/, const RouteWork& /*work*/,
                         uint16_t* /*act_bf16*/, const LaunchPolicy& /*policy*/,
                         hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::wgemm_gate_up_mxfp4 is not ported to the HIP backend");
}

void wgemm_down_mxfp4(const Expert& /*expert*/, const uint8_t* /*act_codes*/,
                      const uint8_t* /*act_scales*/, int /*tokens*/, const RouteWork& /*work*/,
                      uint16_t* /*down_bf16*/, const LaunchPolicy& /*policy*/,
                      hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::wgemm_down_mxfp4 is not ported to the HIP backend");
}

void wgemm_gate_up_mxfp4_w4a8_quant(const Expert& /*expert*/, const uint8_t* /*x_codes*/,
                                     const uint8_t* /*x_scales*/, int /*tokens*/,
                                     const RouteWork& /*work*/, uint8_t* /*act_mx_codes*/,
                                     uint8_t* /*act_mx_scales*/, const LaunchPolicy& /*policy*/,
                                     hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::wgemm_gate_up_mxfp4_w4a8_quant is not ported to the HIP backend");
}

void wgemm_down_mxfp4_w4a8(const Expert& /*expert*/, const uint8_t* /*act_codes*/,
                           const uint8_t* /*act_scales*/, int /*tokens*/,
                           const RouteWork& /*work*/, uint16_t* /*down_bf16*/,
                           const LaunchPolicy& /*policy*/, hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::wgemm_down_mxfp4_w4a8 is not ported to the HIP backend");
}

void quantize_mxfp8(const uint16_t* /*x_bf16*/, int /*rows*/, int /*cols*/, uint8_t* /*out_codes*/,
                    uint8_t* /*out_scales*/, hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::quantize_mxfp8 is not ported to the HIP backend");
}

void wgemm_gate_up_mxfp8_120a(const Expert& /*expert*/, const uint8_t* /*x_codes*/,
                              const uint8_t* /*x_scales*/, int /*tokens*/,
                              const RouteWork& /*work*/, uint16_t* /*act_bf16*/,
                              const LaunchPolicy& /*policy*/, hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::wgemm_gate_up_mxfp8_120a is not ported to the HIP backend");
}

void wgemm_down_mxfp8_120a(const Expert& /*expert*/, const uint8_t* /*act_codes*/,
                           const uint8_t* /*act_scales*/, int /*tokens*/,
                           const RouteWork& /*work*/, uint16_t* /*down_bf16*/,
                           const LaunchPolicy& /*policy*/, hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "moe::wgemm_down_mxfp8_120a is not ported to the HIP backend");
}

}  // namespace seppia::kernels::moe