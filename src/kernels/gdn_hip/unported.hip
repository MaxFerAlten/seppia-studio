// SPDX-License-Identifier: MIT
// HIP fail-loud stubs for the gdn kernels that have no gfx1151 port yet.
// The deferred/spec-tree fused q8+slots families
// (recurrent_step_conv_norm_gated_q8, conv1d_recurrent_deferred_*,
// kernels/gdn/recurrent.cu + slots.cu) and the batched state-commit kernels
// (commit_all_layers, commit_all_layers_slots from kernels/gdn/
// slots_commit.cu) plus the fused prefill-conv path (kernels/gdn/prefill.cu)
// are CUDA-only; see docs/HIP.md "Known limitations". The noexcept
// prefill_conv_workspace_bytes sizer answers 0 because the matching launcher
// throws before touching scratch.

#include "core/check.h"
#include "kernels/gdn_hip/gdn.h"

namespace seppia::kernels::gdn {

bool recurrent_step_conv_norm_gated_q8(
    const Shape& /*shape*/, const __hip_bfloat16* /*qkv_raw*/, const float* /*conv_w*/,
    float* /*conv_state*/, const __hip_bfloat16* /*a*/, const __hip_bfloat16* /*b*/,
    const float* /*a_log*/, const float* /*dt_bias*/, bool /*a_is_neg_exp*/,
    const float* /*state_in*/, float* /*state_out*/, const __hip_bfloat16* /*z*/,
    const float* /*norm_w*/, __hip_bfloat16* /*out*/, int32_t* /*q8_qs*/, float* /*q8_ds*/,
    int32_t* /*head_counters*/, hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "gdn::recurrent_step_conv_norm_gated_q8 is not ported to the HIP backend");
    return false;
}

bool conv1d_recurrent_deferred_norm_gated_q8(
    const Shape& /*shape*/, const __hip_bfloat16* /*qkv_raw*/, int /*qkv_stride*/,
    const float* /*conv_w*/, const float* /*conv_state_in*/, __hip_bfloat16* /*qkv_conv_stash*/,
    __hip_bfloat16* /*conv_in_stash*/, const __hip_bfloat16* /*a*/, const __hip_bfloat16* /*b*/,
    const float* /*a_log*/, const float* /*dt_bias*/, bool /*a_is_neg_exp*/,
    const float* /*rec_state_in*/, const __hip_bfloat16* /*z*/, int /*z_stride*/,
    const float* /*norm_w*/, __hip_bfloat16* /*out*/, int32_t* /*q8_qs*/, float* /*q8_ds*/,
    int32_t* /*head_counters*/, int /*tokens*/, const TreeSpec* /*tree_spec*/,
    hipStream_t /*stream*/, int /*ba_stride*/) {
    SEPPIA_CHECK(false,
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8 is not ported to the HIP backend");
    return false;
}

bool conv1d_recurrent_deferred_norm_gated_q8(
    const Shape& /*shape*/, const __hip_bfloat16* /*qkv_raw*/, int /*qkv_stride*/,
    const float* /*conv_w*/, const __hip_bfloat16* /*a*/, const __hip_bfloat16* /*b*/,
    const float* /*a_log*/, const float* /*dt_bias*/, bool /*a_is_neg_exp*/, float* /*rec_state*/,
    const __hip_bfloat16* /*z*/, int /*z_stride*/, const float* /*norm_w*/,
    __hip_bfloat16* /*out*/, int32_t* /*q8_qs*/, float* /*q8_ds*/, int32_t* /*head_counters*/,
    int /*tokens*/, const TreeSpec* /*tree_spec*/, const DeferredBanks& /*banks*/,
    hipStream_t /*stream*/, int /*ba_stride*/) {
    SEPPIA_CHECK(false,
                 "gdn::conv1d_recurrent_deferred_norm_gated_q8 is not ported to the HIP backend");
    return false;
}

bool conv1d_recurrent_deferred_norm_gated_slots(
    const Shape& /*shape*/, const __hip_bfloat16* /*qkv_raw*/, int /*qkv_stride*/,
    const float* /*conv_w*/, const float* /*conv_state_base*/, int64_t /*conv_slot_stride_elems*/,
    __hip_bfloat16* /*qkv_conv_stash*/, __hip_bfloat16* /*conv_in_stash*/,
    const __hip_bfloat16* /*a*/, const __hip_bfloat16* /*b*/, const float* /*a_log*/,
    const float* /*dt_bias*/, bool /*a_is_neg_exp*/, const float* /*rec_state_base*/,
    int64_t /*rec_slot_stride_elems*/, const __hip_bfloat16* /*z*/, int /*z_stride*/,
    const float* /*norm_w*/, __hip_bfloat16* /*out*/, int32_t* /*q8_qs*/, float* /*q8_ds*/,
    int32_t* /*head_counters*/, const SlotInput* /*slots_dev*/, int /*bucket_slots*/,
    int /*total_rows*/, hipStream_t /*stream*/, int /*ba_stride*/,
    const TreeSpec* /*slot_trees*/) {
    SEPPIA_CHECK(false,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots is not ported to the HIP "
                 "backend");
    return false;
}

bool conv1d_recurrent_deferred_norm_gated_slots(
    const Shape& /*shape*/, const __hip_bfloat16* /*qkv_raw*/, int /*qkv_stride*/,
    const float* /*conv_w*/, int64_t /*conv_slot_stride_elems*/, const __hip_bfloat16* /*a*/,
    const __hip_bfloat16* /*b*/, const float* /*a_log*/, const float* /*dt_bias*/,
    bool /*a_is_neg_exp*/, float* /*rec_state_base*/, int64_t /*rec_slot_stride_elems*/,
    const __hip_bfloat16* /*z*/, int /*z_stride*/, const float* /*norm_w*/,
    __hip_bfloat16* /*out*/, int32_t* /*q8_qs*/, float* /*q8_ds*/, int32_t* /*head_counters*/,
    const SlotInput* /*slots_dev*/, int /*bucket_slots*/, int /*total_rows*/,
    const DeferredBanks& /*banks*/, hipStream_t /*stream*/, int /*ba_stride*/,
    const TreeSpec* /*slot_trees*/) {
    SEPPIA_CHECK(false,
                 "gdn::conv1d_recurrent_deferred_norm_gated_slots is not ported to the HIP "
                 "backend");
    return false;
}

void commit_all_layers(const Shape& /*shape*/, const CommitLayerDesc* /*layers_dev*/,
                       int /*num_layers*/, const TreeCommit* /*commit_dev*/,
                       int /*linear_count*/, hipStream_t /*stream*/,
                       const int32_t* /*linear_count_dev*/) {
    SEPPIA_CHECK(false, "gdn::commit_all_layers is not ported to the HIP backend");
}

void commit_all_layers_slots(const Shape& /*shape*/, const CommitLayerDesc* /*layers_dev*/,
                             int /*num_layers*/, const SlotInput* /*slots_dev*/,
                             const int32_t* /*slot_accepted_dev*/, int /*bucket_slots*/,
                             hipStream_t /*stream*/,
                             const SlotTreeCommit* /*slot_commits_dev*/) {
    SEPPIA_CHECK(false, "gdn::commit_all_layers_slots is not ported to the HIP backend");
}

std::size_t prefill_conv_workspace_bytes(const Shape& /*shape*/, int /*tokens*/) noexcept {
    return 0;
}

void prefill_conv(const Shape& /*shape*/, const PrefillConvArgs& /*args*/,
                  hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "gdn::prefill_conv is not ported to the HIP backend");
}

void rms_norm_gated_sigmoid_quant_fp8(const __hip_bfloat16* /*x*/, const __hip_bfloat16* /*z*/,
                                      int /*z_row_stride*/, const float* /*weight*/,
                                      int /*tokens*/, int /*padded_tokens*/, int /*v_heads*/,
                                      int /*head_dim*/, float /*eps*/, uint8_t* /*out_fp8*/,
                                      float* /*out_scales*/, hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "gdn::rms_norm_gated_sigmoid_quant_fp8 is not ported to the HIP backend");
}

void rms_norm_gated_sigmoid_quant_int8(const __hip_bfloat16* /*x*/, const __hip_bfloat16* /*z*/,
                                       int /*z_row_stride*/, const float* /*weight*/,
                                       int /*tokens*/, int /*v_heads*/, int /*head_dim*/,
                                       float /*eps*/, int8_t* /*out_i8*/, float* /*out_scales*/,
                                       hipStream_t /*stream*/) {
    SEPPIA_CHECK(false, "gdn::rms_norm_gated_sigmoid_quant_int8 is not ported to the HIP backend");
}

}  // namespace seppia::kernels::gdn