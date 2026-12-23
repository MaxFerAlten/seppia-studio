// SPDX-License-Identifier: MIT
// HIP fail-loud stubs for the head kernels that have no gfx1151 port yet.
// The fused slot kernels (kernels/head/slots.cu) and the q6k LM-head top-k
// projection (kernels/head/topk_lm_head.cu) are CUDA-only; see docs/HIP.md
// "Known limitations". supports_q6k_lm_head_topk answers false so the MTP
// drafter routes to the ported topk_candidates/topk_merge path instead.

#include "core/check.h"
#include "kernels/head/topk_lm_head.h"
#include "kernels/head_hip/head.h"

namespace seppia::kernels::head {

bool supports_q6k_lm_head_topk(const weights::Dense& /*w*/, int /*m*/,
                               int /*top_k*/) noexcept {
    return false;
}

void q6k_lm_head_topk(const void* /*x_bf16*/, int /*m*/, int /*k*/, const weights::Dense& /*w*/,
                      int /*valid_vocab*/, int /*top_k*/, int32_t* /*q8_qs_ws*/,
                      float* /*q8_d_ws*/, float* /*stage_vals*/, int32_t* /*stage_ids*/,
                      Stream /*stream*/) {
    SEPPIA_CHECK(false, "head::q6k_lm_head_topk is not ported to the HIP backend");
}

void apply_slot_modifiers_slots(float* /*logits_dev*/, int /*bucket_slots*/, int /*vocab*/,
                                int64_t /*logits_stride_elems*/, const SlotInput* /*slots_dev*/,
                                const SlotModifierDesc* /*modifiers_dev*/,
                                const int32_t* /*draft_tokens_dev*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "head::apply_slot_modifiers_slots is not ported to the HIP backend");
}

void verify_coupled_argmax_slots(const int32_t* /*target_argmax_dev*/, int /*bucket_slots*/,
                                 int /*vocab*/, const SlotInput* /*slots_dev*/,
                                 const SlotSampling* /*sampling_dev*/,
                                 const int32_t* /*draft_tokens_dev*/, int32_t* /*out_tokens_dev*/,
                                 int32_t* /*out_accepted_dev*/, SlotError* /*out_errors_dev*/,
                                 Stream /*stream*/, const TreeSpec* /*slot_trees_dev*/,
                                 SlotTreeCommit* /*out_commits_dev*/) {
    SEPPIA_CHECK(false, "head::verify_coupled_argmax_slots is not ported to the HIP backend");
}

void verify_coupled_topk_slots(const int32_t* /*topk_ids_dev*/, const float* /*topk_vals_dev*/,
                               int /*top_k*/, int /*bucket_slots*/, int /*vocab*/,
                               const SlotInput* /*slots_dev*/, const SlotSampling* /*sampling_dev*/,
                               const int32_t* /*draft_tokens_dev*/, int32_t* /*out_tokens_dev*/,
                               int32_t* /*out_accepted_dev*/, SlotError* /*out_errors_dev*/,
                               Stream /*stream*/, const TreeSpec* /*slot_trees_dev*/,
                               SlotTreeCommit* /*out_commits_dev*/) {
    SEPPIA_CHECK(false, "head::verify_coupled_topk_slots is not ported to the HIP backend");
}

void sample_slots(const float* /*logits_dev*/, int /*bucket_slots*/, int /*vocab*/,
                  int64_t /*logits_stride_elems*/, const SlotInput* /*slots_dev*/,
                  const SlotSampling* /*sampling_dev*/, const uint32_t* /*bitmasks_dev*/,
                  int /*bitmask_stride_words*/, int32_t* /*out_tokens_dev*/,
                  int32_t* /*out_accepted_dev*/, SlotError* /*out_errors_dev*/,
                  const Workspace& /*ws*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "head::sample_slots is not ported to the HIP backend");
}

void verify_coupled(const float* /*logits_dev*/, int /*bucket_slots*/, int /*total_rows*/,
                    int /*vocab*/, int64_t /*logits_stride_elems*/, const SlotInput* /*slots_dev*/,
                    const SlotSampling* /*sampling_dev*/, const int32_t* /*draft_tokens_dev*/,
                    const uint32_t* /*bitmasks_dev*/, int /*bitmask_stride_words*/,
                    int32_t* /*out_tokens_dev*/, int32_t* /*out_accepted_dev*/,
                    SlotError* /*out_errors_dev*/, const Workspace& /*ws*/, Stream /*stream*/,
                    const TreeSpec* /*slot_trees_dev*/, SlotTreeCommit* /*out_commits_dev*/) {
    SEPPIA_CHECK(false, "head::verify_coupled is not ported to the HIP backend");
}

}  // namespace seppia::kernels::head