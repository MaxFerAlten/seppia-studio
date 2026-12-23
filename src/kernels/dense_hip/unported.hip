// SPDX-License-Identifier: MIT
// HIP fail-loud stubs for the dense kernels that have no gfx1151 port yet.
// The wide-gemv, small-gemm q8/gated-mix, bf16 row1-dot, mx-MMA decode,
// block-gemm 120a, fp8-a16, w8a8/q8-tc tensor-core, s8tc repack/topk, nvfp4
// swizzled quantize and mxfp8 row-quantize families (kernels/dense/*.cu) are
// CUDA-only. Their routing predicates (supports_*) answer false inline in
// kernels/dense_hip/dense.h, so guarded callers fall back to the gemv/
// dequant paths; the scratch sizers answer 0 (mirroring the CUDA-side
// non-sm_120a fallback in kernels/dense/small_gemm.cu); these throw only if
// an unguarded call path ever runs. See docs/HIP.md "Known limitations".

#include "core/check.h"
#include "kernels/dense_hip/dense.h"
#include "kernels/dense_hip/grouped_proj.h"

namespace seppia::kernels::dense {

void gemv_bf16_wide(const void* /*x_bf16*/, int /*m*/, int /*cols*/, const weights::Dense& /*w*/,
                    void* /*out_bf16*/, const gpu::Facts& /*facts*/, const gpu::Paths& /*paths*/,
                    Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::gemv_bf16_wide is not ported to the HIP backend");
}

std::size_t small_gemm_q8_scratch_bytes(int /*m*/, int /*cols*/) noexcept { return 0; }

void prepare_small_gemm_q8(const void* /*x_bf16*/, int /*m*/, int /*cols*/, bool /*needs_sum*/,
                           void* /*ws*/, std::size_t /*ws_bytes*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::prepare_small_gemm_q8 is not ported to the HIP backend");
}

void small_gemm_bf16(const void* /*x_bf16*/, int /*m*/, int /*cols*/, const weights::Dense& /*w*/,
                     void* /*out_bf16*/, void* /*ws*/, std::size_t /*ws_bytes*/,
                     bool /*x_q8_ready*/, const gpu::Facts& /*facts*/,
                     const gpu::Paths& /*paths*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::small_gemm_bf16 is not ported to the HIP backend");
}

std::size_t small_gemm_gated_mix_scratch_bytes(int /*m*/, int /*in_cols*/, int /*down_rows*/,
                                               int /*silu_rows*/) noexcept {
    return 0;
}

void small_gemm_gated_mix(const void* /*xn_bf16*/, int /*m*/, int /*in_cols*/,
                          const weights::Dense& /*down_w*/, const weights::Dense& /*up_w*/,
                          int /*silu_rows*/, int /*tail_rows*/, int /*groups*/, int /*group_dim*/,
                          float /*pre_scale*/, float /*tail_scale*/, float* /*tail_out*/,
                          void* /*out_bf16*/, void* /*tap_out*/, std::size_t /*tap_row_elems*/,
                          std::size_t /*tap_col_offset*/, void* /*ws*/, std::size_t /*ws_bytes*/,
                          const gpu::Facts& /*facts*/, const gpu::Paths& /*paths*/,
                          Stream /*stream*/, int /*q8_out_slot*/) {
    SEPPIA_CHECK(false, "dense::small_gemm_gated_mix is not ported to the HIP backend");
}

void bf16_row1_dot(const void* /*x_bf16*/, int /*m*/, const weights::Dense& /*w*/,
                   void* /*out_bf16*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::bf16_row1_dot is not ported to the HIP backend");
}

std::size_t mx_mma_scratch_bytes(int /*rows*/, int /*cols*/, int /*m*/, const gpu::Facts& /*facts*/,
                                 bool /*pair_rows*/) noexcept {
    return 0;
}

void mx_mma_bf16(const void* /*x_bf16*/, int /*m*/, const weights::Dense& /*w*/,
                 void* /*out_bf16*/, const gpu::Facts& /*facts*/, const gpu::Paths& /*paths*/,
                 Stream /*stream*/, const MxMmaWorkspace& /*ws*/, DenseEpilogue /*epi*/) {
    SEPPIA_CHECK(false, "dense::mx_mma_bf16 is not ported to the HIP backend");
}

void mx_mma_gate_up_bf16(const void* /*x_bf16*/, int /*m*/, const weights::Dense& /*w_gate*/,
                         const weights::Dense& /*w_up*/, void* /*out_bf16*/,
                         const gpu::Facts& /*facts*/, const gpu::Paths& /*paths*/,
                         Stream /*stream*/, const MxMmaWorkspace& /*ws*/) {
    SEPPIA_CHECK(false, "dense::mx_mma_gate_up_bf16 is not ported to the HIP backend");
}

std::size_t block_gemm_120a_scratch_bytes(const weights::Dense& /*w*/, int /*m*/) noexcept {
    return 0;
}

void block_gemm_120a(const void* /*x_bf16*/, int /*m*/, const weights::Dense& /*w*/,
                     void* /*out_bf16*/, void* /*ws*/, std::size_t /*ws_bytes*/,
                     const gpu::Facts& /*facts*/, const gpu::Paths& /*paths*/, Stream /*stream*/,
                     DenseEpilogue /*epi*/) {
    SEPPIA_CHECK(false, "dense::block_gemm_120a is not ported to the HIP backend");
}

std::size_t fp8_a16_scratch_bytes(int /*rows*/, int /*cols*/, int /*m*/,
                                  const gpu::Facts& /*facts*/, bool /*pair_rows*/) noexcept {
    return 0;
}

void fp8_a16_bf16(const void* /*x_bf16*/, int /*m*/, const weights::Dense& /*w*/,
                  void* /*out_bf16*/, int /*out_ld*/, const Fp8A16Workspace& /*ws*/,
                  const gpu::Facts& /*facts*/, const gpu::Paths& /*paths*/, Stream /*stream*/,
                  DenseEpilogue /*epi*/) {
    SEPPIA_CHECK(false, "dense::fp8_a16_bf16 is not ported to the HIP backend");
}

void fp8_a16_f32(const void* /*x_bf16*/, int /*m*/, const weights::Dense& /*w*/, float* /*out_f32*/,
                 int /*out_ld*/, bool /*round_to_bf16*/, float /*logit_softcap*/,
                 const Fp8A16Workspace& /*ws*/, const gpu::Facts& /*facts*/,
                 const gpu::Paths& /*paths*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::fp8_a16_f32 is not ported to the HIP backend");
}

void fp8_a16_swiglu_bf16(const void* /*x_bf16*/, int /*m*/, const weights::Dense& /*w_gate*/,
                         const weights::Dense& /*w_up*/, void* /*out_bf16*/, int /*out_ld*/,
                         const Fp8A16Workspace& /*ws*/, const gpu::Facts& /*facts*/,
                         const gpu::Paths& /*paths*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::fp8_a16_swiglu_bf16 is not ported to the HIP backend");
}

void fp8_a16_silu_tail(const void* /*x_bf16*/, int /*m*/, const weights::Dense& /*w*/,
                       const SiluQ8Spec& /*spec*/, void* /*silu_bf16_out*/, float* /*tail_out*/,
                       const Fp8A16Workspace& /*ws*/, const gpu::Facts& /*facts*/,
                       const gpu::Paths& /*paths*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::fp8_a16_silu_tail is not ported to the HIP backend");
}

void dequant_int8_rows(const weights::Dense& /*w*/, int8_t* /*out_i8*/, float* /*out_scales*/,
                       Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::dequant_int8_rows is not ported to the HIP backend");
}

void w8a8_gemm(const W8A8Gemm& /*args*/, const gpu::Facts& /*facts*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::w8a8_gemm is not ported to the HIP backend");
}

void quantize_act_q8_tc(const void* /*x_bf16*/, int /*m*/, int /*k*/, int8_t* /*out_i8*/,
                        float* /*out_d*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::quantize_act_q8_tc is not ported to the HIP backend");
}

void q8_tc_gemm(const Q8TcGemm& /*args*/, const gpu::Facts& /*facts*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::q8_tc_gemm is not ported to the HIP backend");
}

void pack_bf16_to_q8_0(const void* /*src_bf16*/, int /*rows*/, int /*cols*/, void* /*dst_raw*/,
                       Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::pack_bf16_to_q8_0 is not ported to the HIP backend");
}

void repack_to_s8tc(const void* /*src_raw*/, weights::DenseFormat /*fmt*/, int /*rows*/,
                    int /*cols*/, void* /*dst_tiles*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::repack_to_s8tc is not ported to the HIP backend");
}

void exl3_dequant_int8_rows(const weights::Dense& /*w*/, int8_t* /*out_i8*/, float* /*out_scales*/,
                            void* /*stage_bf16*/, std::size_t /*stage_bytes*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::exl3_dequant_int8_rows is not ported to the HIP backend");
}

void quantize_bf16_to_nvfp4_swz(const void* /*x_bf16*/, int /*m*/, int /*k*/,
                                float /*inv_act_scale*/, void* /*out_fp4*/,
                                uint8_t* /*out_scales_swz*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::quantize_bf16_to_nvfp4_swz is not ported to the HIP backend");
}

void swizzle_nvfp4_scales_128x4(const uint8_t* /*scales_flat*/, int /*rows*/, int /*cols*/,
                                uint8_t* /*scales_swz*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::swizzle_nvfp4_scales_128x4 is not ported to the HIP backend");
}

void quantize_mxfp8_rows(const void* /*x_bf16*/, int /*rows*/, int /*rows_pad*/, int /*cols*/,
                         uint8_t* /*out_fp8*/, uint8_t* /*out_scales_linear*/,
                         uint8_t* /*out_scales_swz*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::quantize_mxfp8_rows is not ported to the HIP backend");
}

void scale_bf16_unpad(const void* /*src*/, int /*src_ld*/, void* /*dst*/, int /*dst_ld*/,
                      const float* /*row_scales*/, const float* /*col_scales*/, int /*rows*/,
                      int /*cols*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::scale_bf16_unpad is not ported to the HIP backend");
}

void pack_dense_to_q4_0(const weights::Dense& /*src*/, void* /*out_q4_0*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::pack_dense_to_q4_0 is not ported to the HIP backend");
}

void pack_dense_to_q4_0_s8tc_chunked(const weights::Dense& /*src*/, void* /*dst_s8tc*/,
                                     Stream /*stream*/, int /*chunk_rows*/) {
    SEPPIA_CHECK(false, "dense::pack_dense_to_q4_0_s8tc_chunked is not ported to the HIP backend");
}

std::size_t s8tc_q6k_topk_scratch_bytes(int /*m*/, int /*cols*/, int /*valid_vocab*/,
                                         int /*top_k*/) noexcept {
    return 0;
}

void s8tc_q6k_topk(const void* /*x_bf16*/, int /*m*/, const weights::Dense& /*w*/,
                   int /*valid_vocab*/, int /*top_k*/, int32_t* /*ids_out*/, float* /*vals_out*/,
                   void* /*scratch*/, std::size_t /*scratch_bytes*/, const gpu::Facts& /*facts*/,
                   const gpu::Paths& /*paths*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::s8tc_q6k_topk is not ported to the HIP backend");
}

void grouped_proj(const GroupedProjArgs& /*args*/, Stream /*stream*/) {
    SEPPIA_CHECK(false, "dense::grouped_proj is not ported to the HIP backend");
}

}  // namespace seppia::kernels::dense