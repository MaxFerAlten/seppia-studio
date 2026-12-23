// SPDX-License-Identifier: MIT
// HIP fail-loud stubs for the qwen4 kernel families that have no gfx1151
// port yet: the fp8 HC prefill/write family (hc_norm_down_fp8, hc_mix_fp8,
// hc_write_fp8, hc_read_prefill, hc_silu_div_quant, hc_up_pre_mix_prefill
// + their supports_hc_* capability queries) and the PLE family
// (ple_dilated_conv1d_* deferred/commit variants, ple_uva_gather_dequant*)
// plus the QSA slot-mode idx prep. The CUDA implementations live in
// models/qwen4/kernels/{hc_cluster,ops,slots}.cu, which stay CUDA-only;
// see docs/HIP.md "Known limitations".
//
// The supports_hc_* queries answer the honest capability value (false)
// instead of throwing: forward.cpp's plan_hc_prefill / hc_uses_norm_down_fp8
// / hc_up_prefill_mode gates then route around the unported kernels (the
// generic HC path keeps working). The void launchers throw if ever reached.

#include "core/check.h"
#include "models/qwen4/kernels.h"

namespace seppia::models::qwen4::kernels_q4 {

// --- HC fp8 prefill/write family -------------------------------------------

bool supports_hc_norm_down_fp8(int /*tokens*/, int /*hidden*/, int /*hc_lowrank*/,
                               const weights::Dense& /*down*/,
                               const weights::Dense* /*inject*/) noexcept {
    return false;
}

void hc_norm_down_fp8(const __nv_bfloat16* /*hc_state*/, int /*tokens*/, int /*hidden*/,
                      int /*hc_lowrank*/, const float* /*hc_norm*/, const weights::Dense& /*down*/,
                      const weights::Dense* /*inject*/, float /*eps*/, __nv_bfloat16* /*xn_out*/,
                      __nv_bfloat16* /*lo_out*/, float* /*inject_out*/,
                      const kernels::dense::Fp8A16Workspace& /*ws*/, const gpu::Facts& /*facts*/,
                      const gpu::Paths& /*paths*/, cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "qwen4::hc_norm_down_fp8 is not ported to the HIP backend");
}

void hc_mix_fp8(const __nv_bfloat16* /*lo_bf16*/, const __nv_bfloat16* /*xn_bf16*/,
                int /*tokens*/, const weights::Dense& /*w_up*/, __nv_bfloat16* /*mixed_out*/,
                const kernels::dense::Fp8A16Workspace& /*ws*/, const gpu::Facts& /*facts*/,
                const gpu::Paths& /*paths*/, cudaStream_t /*stream*/, uint16_t* /*taps*/,
                int /*num_taps*/, int /*tap_slot*/) {
    SEPPIA_CHECK(false, "qwen4::hc_mix_fp8 is not ported to the HIP backend");
}

void hc_write_fp8(const __nv_bfloat16* /*x_bf16*/, int /*tokens*/, const weights::Dense& /*w_proj*/,
                  const HcWriteSpec& /*spec*/, const kernels::dense::Fp8A16Workspace& /*ws*/,
                  const gpu::Facts& /*facts*/, const gpu::Paths& /*paths*/,
                  cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "qwen4::hc_write_fp8 is not ported to the HIP backend");
}

bool supports_hc_read_prefill(int /*hidden*/, int /*hc_count*/) noexcept { return false; }

bool supports_hc_read_inject(const weights::Dense& /*w*/, int /*hc_count*/,
                             int /*hidden*/) noexcept {
    return false;
}

void hc_read_prefill(const HcReadPrefillArgs& /*args*/, cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "qwen4::hc_read_prefill is not ported to the HIP backend");
}

void hc_silu_div_quant(const __nv_bfloat16* /*raw_lo*/, int /*src_stride*/, void* /*lq_out*/,
                        float* /*ls_out*/, float* /*inject_out*/, int /*tokens*/, int /*lo_dim*/,
                        int /*hc_count*/, bool /*merged_inject*/, bool /*is_fp8*/,
                        cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "qwen4::hc_silu_div_quant is not ported to the HIP backend");
}

bool supports_hc_up_pre_mix_prefill(const weights::Dense& /*w_up*/, int /*hidden*/,
                                    int /*hc_count*/, int /*hc_lowrank*/,
                                    const gpu::Facts& /*facts*/) noexcept {
    return false;
}

void hc_up_pre_mix_prefill(const void* /*lo_q*/, const float* /*lo_s*/,
                           const weights::Dense& /*w_up*/, const __nv_bfloat16* /*hc_state*/,
                           const float* /*rs*/, const float* /*norm_w*/,
                           __nv_bfloat16* /*mixed_out*/, int /*tokens*/, int /*hidden*/,
                           int /*hc_count*/, int /*hc_lowrank*/, cudaStream_t /*stream*/,
                           uint16_t* /*taps*/, int /*num_taps*/, int /*tap_slot*/) {
    SEPPIA_CHECK(false, "qwen4::hc_up_pre_mix_prefill is not ported to the HIP backend");
}

// --- PLE family --------------------------------------------------------------

void ple_dilated_conv1d_silu_add_deferred(const __nv_bfloat16* /*x_norm*/,
                                           const __nv_bfloat16* /*gated_val*/,
                                           const float* /*conv_w*/, const float* /*state_in*/,
                                           __nv_bfloat16* /*hc_state*/,
                                           __nv_bfloat16* /*conv_in_stash*/, int /*tokens*/,
                                           int /*channels*/, int /*conv_k*/, int /*dilation*/,
                                           const kernels::TreeSpec* /*tree_spec*/,
                                           cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "qwen4::ple_dilated_conv1d_silu_add_deferred is not ported to the HIP "
                        "backend");
}

void ple_dilated_conv1d_commit(const __nv_bfloat16* /*conv_in_stash*/, float* /*state*/,
                                int /*channels*/, const kernels::TreeCommit* /*commit_dev*/,
                                int /*linear_count*/, cudaStream_t /*stream*/,
                                const int32_t* /*linear_count_dev*/) {
    SEPPIA_CHECK(false, "qwen4::ple_dilated_conv1d_commit is not ported to the HIP backend");
}

void ple_uva_gather_dequant(weights::Storage /*storage*/, const void* /*table_dev*/,
                            const PleDeviceParams& /*params*/, const int32_t* /*tokens_dev*/,
                            const int32_t* /*prev_tokens_dev*/, const int8_t* /*tree_parent_dev*/,
                            int /*tokens*/, __nv_bfloat16* /*out_bf16*/,
                            cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "qwen4::ple_uva_gather_dequant is not ported to the HIP backend");
}

void ple_dilated_conv1d_deferred_slots(const __nv_bfloat16* /*x_norm*/,
                                        const __nv_bfloat16* /*gated_val*/,
                                        const float* /*conv_w*/, const float* /*state_base*/,
                                        int64_t /*state_slot_stride_elems*/,
                                        __nv_bfloat16* /*hc_state*/,
                                        __nv_bfloat16* /*conv_in_stash*/,
                                        const kernels::SlotInput* /*slots_dev*/,
                                        int /*bucket_slots*/, int /*channels*/, int /*conv_k*/,
                                        int /*dilation*/, cudaStream_t /*stream*/,
                                        const kernels::TreeSpec* /*slot_trees_dev*/) {
    SEPPIA_CHECK(false, "qwen4::ple_dilated_conv1d_deferred_slots is not ported to the HIP "
                        "backend");
}

void ple_dilated_conv1d_commit_slots(const __nv_bfloat16* /*conv_in_stash*/, float* /*state_base*/,
                                     int64_t /*state_slot_stride_elems*/, int /*channels*/,
                                     const kernels::SlotInput* /*slots_dev*/,
                                     const int32_t* /*slot_accepted_dev*/, int /*bucket_slots*/,
                                     cudaStream_t /*stream*/,
                                     const kernels::SlotTreeCommit* /*slot_commits_dev*/) {
    SEPPIA_CHECK(false, "qwen4::ple_dilated_conv1d_commit_slots is not ported to the HIP backend");
}

void ple_uva_gather_dequant_slots(weights::Storage /*storage*/, const void* /*table_dev*/,
                                  const PleDeviceParams& /*params*/, const int32_t* /*tokens_dev*/,
                                  const int32_t* /*slot_prev_tokens_dev*/,
                                  int /*prev_stride_elems*/,
                                  const kernels::SlotInput* /*slots_dev*/, int /*bucket_slots*/,
                                  int /*max_rows*/, __nv_bfloat16* /*out_bf16*/,
                                  cudaStream_t /*stream*/,
                                  const kernels::TreeSpec* /*slot_trees_dev*/) {
    SEPPIA_CHECK(false, "qwen4::ple_uva_gather_dequant_slots is not ported to the HIP backend");
}

// --- QSA slot-mode idx prep ---------------------------------------------------

void qsa_idx_prep_slots_bf16(const __nv_bfloat16* /*qk_src*/, int /*src_row_stride*/,
                             const float* /*q_norm_w*/, __nv_bfloat16* /*q_out*/,
                             __nv_bfloat16* /*k_out*/, const kernels::SlotInput* /*slots_dev*/,
                             int /*bucket_slots*/, int /*max_rows*/, int /*idx_q_heads*/,
                             int /*idx_kv_heads*/, int /*head_dim*/, int /*rotary_dim*/,
                             float /*eps*/, float /*rope_theta*/, bool /*prepare_q*/,
                             bool /*copy_k*/, cudaStream_t /*stream*/,
                             const kernels::TreeSpec* /*slot_trees_dev*/) {
    SEPPIA_CHECK(false, "qwen4::qsa_idx_prep_slots_bf16 is not ported to the HIP backend");
}

}  // namespace seppia::models::qwen4::kernels_q4
