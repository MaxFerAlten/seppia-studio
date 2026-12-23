// SPDX-License-Identifier: MIT
// HIP fail-loud stubs for the attn kernels that have no gfx1151 port yet.
// The paged/slots/batch QSA+GQA paths (kernels/attn/gqa_pack_paged.cu,
// gqa_decode_paged.cu, qsa_append.cu batch/slots variants, pack_paged.cu)
// and the SealKV win backup/restore are CUDA-only; see docs/HIP.md
// "Known limitations". The noexcept scratch sizers answer 0 because the
// matching launchers throw before touching scratch.

#include "core/check.h"
#include "kernels/attn/gqa_qsa.h"

namespace seppia::kernels::attn {

void gqa_pack_kv_paged(const GqaPackKvPaged& /*args*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "attn::gqa_pack_kv_paged is not ported to the HIP backend");
}

void gqa_pack_kv_slots(const GqaPackKvSlots& /*args*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "attn::gqa_pack_kv_slots is not ported to the HIP backend");
}

void gqa_seal_step_slots(const GqaSealStepSlots& /*args*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "attn::gqa_seal_step_slots is not ported to the HIP backend");
}

void gqa_seal_commit_slots(const GqaSealCommitSlots& /*args*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "attn::gqa_seal_commit_slots is not ported to the HIP backend");
}

void gqa_compact_kv(const GqaCompactKv& /*args*/, const TreeCommit* /*commit_dev*/,
                    Stream /*stream*/) {
    SEPPIA_CHECK(false, "attn::gqa_compact_kv is not ported to the HIP backend");
}

void gqa_compact_kv_slots(const GqaCompactKvSlots& /*args*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "attn::gqa_compact_kv_slots is not ported to the HIP backend");
}

std::size_t gqa_decode_paged_scratch_bytes(int /*max_rows*/, const GqaShape& /*shape*/) noexcept {
    return 0;
}

bool gqa_decode_paged(const GqaDecodePaged& /*args*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "attn::gqa_decode_paged is not ported to the HIP backend");
    return false;
}

void qsa_index_append_paged(const QsaIndexAppendPaged& /*args*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "attn::qsa_index_append_paged is not ported to the HIP backend");
}

void qsa_index_append_batch(const QsaIndexAppendBatch& /*args*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "attn::qsa_index_append_batch is not ported to the HIP backend");
}

void qsa_index_append_slots(const QsaIndexAppendSlots& /*args*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "attn::qsa_index_append_slots is not ported to the HIP backend");
}

std::size_t qsa_index_select_slots_scratch_bytes(int /*max_rows*/,
                                                  int /*max_blocks*/) noexcept {
    return 0;
}

void qsa_index_select_slots(const QsaIndexSelectSlots& /*args*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "attn::qsa_index_select_slots is not ported to the HIP backend");
}

void patch_block_tables(int32_t* /*block_tables_dev*/, int /*max_pages_per_slot*/,
                        const SlotInput* /*slots_dev*/, int /*bucket_slots*/,
                        Stream /*stream*/) {
    SEPPIA_CHECK(false, "attn::patch_block_tables is not ported to the HIP backend");
}

void gqa_backup_seal_win(const GqaSealWinCopy& /*args*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "attn::gqa_backup_seal_win is not ported to the HIP backend");
}

void gqa_restore_seal_win(const GqaSealWinCopy& /*args*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "attn::gqa_restore_seal_win is not ported to the HIP backend");
}

}  // namespace seppia::kernels::attn