// SPDX-License-Identifier: MIT
// HIP fail-loud stubs for the CUDA-only SpillMoe (expert-spill) surface.
// The real pimpl lives in models/common/spill/forward.cpp, which stays
// CUDA-only: the spill pipeline depends on unported MX-MMA/quantized expert
// kernels. SpillMoe::create is the only entry reachable from the HIP closure
// (qwen4 load.cpp gates it on the hybrid spill memory plan), so it throws;
// every other method is a link placeholder reachable only if that guard is
// ever bypassed. is_fallback_vmm answers the honest capability value (true)
// instead of throwing. See docs/HIP.md "Known limitations".

#include "core/check.h"
// lora.h relies on the seppia::cuda -> seppia::hip alias from cuda_check.h.
#include "core/cuda_check.h"
#include "lora/lora.h"
#include "models/common/hybrid.h"
#include "models/common/spill_moe.h"
#include "models/common/vision/vit_merger.h"
#include "seppia/draft.h"

#include <filesystem>
#include <optional>
#include <vector>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace seppia::models {

// The real pimpl lives in spill/forward.cpp (CUDA-only). An empty definition
// here is enough for the defaulted ctor/dtor to instantiate
// unique_ptr<Impl>; it is never heap-allocated because create() throws
// before storing anything and the dtor only releases the (null) pointer.
struct SpillMoe::Impl {};

SpillMoe::SpillMoe() noexcept = default;

SpillMoe::~SpillMoe() noexcept {
    // The pimpl is never allocated on HIP (create() throws before storing
    // anything); release() drops the pointer without needing a complete Impl.
    (void)impl_.release();
}

std::unique_ptr<SpillMoe> SpillMoe::create(const SpillMoeConfig& /*cfg*/,
                                            const gpu::Facts& /*facts*/, Stream /*setup_stream*/,
                                            cuda::VmmReservoir* /*reservoir*/) {
    SEPPIA_CHECK(false, "SpillMoe::create is not ported to the HIP backend");
    return nullptr;
}

kernels::Expert SpillMoe::layer_gpu_view(int /*layer_index*/) const noexcept {
    SEPPIA_CHECK(false, "SpillMoe::layer_gpu_view is not ported to the HIP backend");
    return kernels::Expert{};
}

void SpillMoe::begin_window(Stream /*compute_stream*/) {
    SEPPIA_CHECK(false, "SpillMoe::begin_window is not ported to the HIP backend");
}

void SpillMoe::record_layer_ring(int /*layer_index*/, int /*rows*/, const int32_t* /*ids_dev*/,
                                 int32_t* /*remapped_ids_dev*/, const uint16_t* /*x_bf16_dev*/,
                                 Stream /*moe_stream*/, bool /*enable_pdl*/) {
    SEPPIA_CHECK(false, "SpillMoe::record_layer_ring is not ported to the HIP backend");
}

void SpillMoe::record_layer_merge(int /*layer_index*/, int /*rows*/, const int32_t* /*ids_dev*/,
                                  const float* /*wts_dev*/, float* /*out_f32_dev*/,
                                  bool /*is_per_slot_output*/, const void* /*next_dense_weight*/,
                                  std::size_t /*next_dense_bytes*/, Stream /*moe_stream*/,
                                  bool /*enable_pdl*/) {
    SEPPIA_CHECK(false, "SpillMoe::record_layer_merge is not ported to the HIP backend");
}

void SpillMoe::after_graph_launch(Stream /*compute_stream*/) {
    SEPPIA_CHECK(false, "SpillMoe::after_graph_launch is not ported to the HIP backend");
}

void SpillMoe::settle_accepted(int /*accepted_rows*/) {
    SEPPIA_CHECK(false, "SpillMoe::settle_accepted is not ported to the HIP backend");
}

SpillMoe::PrefillGuard SpillMoe::begin_prefill(int /*prompt_tokens*/,
                                               std::size_t /*need_scratch_bytes*/,
                                               Stream /*compute_stream*/, int /*chunk_tokens*/,
                                               std::size_t /*per_token_state_bytes*/) {
    SEPPIA_CHECK(false, "SpillMoe::begin_prefill is not ported to the HIP backend");
    return PrefillGuard{};
}

void SpillMoe::abort() noexcept {
    SEPPIA_CHECK(false, "SpillMoe::abort is not ported to the HIP backend");
}

void SpillMoe::recover(Stream /*compute_stream*/) {
    SEPPIA_CHECK(false, "SpillMoe::recover is not ported to the HIP backend");
}

std::size_t SpillMoe::set_kv_lend_bytes(std::size_t /*target_lent_bytes*/,
                                        Stream /*compute_stream*/) {
    SEPPIA_CHECK(false, "SpillMoe::set_kv_lend_bytes is not ported to the HIP backend");
    return 0;
}

void SpillMoe::set_reservoir(cuda::VmmReservoir* /*reservoir*/) noexcept {
    SEPPIA_CHECK(false, "SpillMoe::set_reservoir is not ported to the HIP backend");
}

SpillStats SpillMoe::stats() const noexcept {
    SEPPIA_CHECK(false, "SpillMoe::stats is not ported to the HIP backend");
    return SpillStats{};
}

int SpillMoe::layer_count() const noexcept {
    SEPPIA_CHECK(false, "SpillMoe::layer_count is not ported to the HIP backend");
    return 0;
}

int SpillMoe::live_slots(int /*layer_index*/) const noexcept {
    SEPPIA_CHECK(false, "SpillMoe::live_slots is not ported to the HIP backend");
    return 0;
}

int SpillMoe::max_slots(int /*layer_index*/) const noexcept {
    SEPPIA_CHECK(false, "SpillMoe::max_slots is not ported to the HIP backend");
    return 0;
}

int SpillMoe::crossover_tokens() const noexcept {
    SEPPIA_CHECK(false, "SpillMoe::crossover_tokens is not ported to the HIP backend");
    return 0;
}

double SpillMoe::measured_pcie_gbps() const noexcept {
    SEPPIA_CHECK(false, "SpillMoe::measured_pcie_gbps is not ported to the HIP backend");
    return 0.0;
}

std::size_t SpillMoe::lent_bytes() const noexcept {
    SEPPIA_CHECK(false, "SpillMoe::lent_bytes is not ported to the HIP backend");
    return 0;
}

bool SpillMoe::is_fallback_vmm() const noexcept { return true; }

SpillMoe::PrefillGuard::~PrefillGuard() noexcept = default;

SpillMoe::PrefillGuard::PrefillGuard(SpillMoe::PrefillGuard&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)),
      stream_(std::exchange(other.stream_, nullptr)),
      is_staged_(std::exchange(other.is_staged_, false)),
      span_plan_(std::exchange(other.span_plan_, PrefillSpanPlan{})) {}

SpillMoe::PrefillGuard& SpillMoe::PrefillGuard::operator=(SpillMoe::PrefillGuard&& other) noexcept {
    if (this != &other) {
        owner_ = std::exchange(other.owner_, nullptr);
        stream_ = std::exchange(other.stream_, nullptr);
        is_staged_ = std::exchange(other.is_staged_, false);
        span_plan_ = std::exchange(other.span_plan_, PrefillSpanPlan{});
    }
    return *this;
}

kernels::PrefillMissStage SpillMoe::PrefillGuard::stage_layer(int /*layer_index*/,
                                                               Stream /*compute_stream*/) {
    SEPPIA_CHECK(false, "SpillMoe::PrefillGuard::stage_layer is not ported to the HIP backend");
    return kernels::PrefillMissStage{};
}

void SpillMoe::PrefillGuard::prefetch_pass_start(Stream /*compute_stream*/) {
    SEPPIA_CHECK(false, "SpillMoe::PrefillGuard::prefetch_pass_start is not ported to the HIP backend");
}

void SpillMoe::PrefillGuard::record_pe128(int /*layer_index*/, int /*tokens*/,
                                          const int32_t* /*ids_dev*/, Stream /*compute_stream*/) {
    SEPPIA_CHECK(false, "SpillMoe::PrefillGuard::record_pe128 is not ported to the HIP backend");
}

}  // namespace seppia::models

// ---------------------------------------------------------------------------
// hybrid_ops launchers (models/common/hybrid.h): the CUDA implementations
// live in hybrid/kernels/ops.cu, which stays CUDA-only. qwen4's forward path
// reaches these through the kernels_q4 re-exports in models/qwen4/kernels.h,
// so each one gets a fail-loud link stub here (docs/HIP.md "Known
// limitations"). The ported subset (hc_*/gdn_*/qsa_qkv_prep_bf16/split_*/...)
// is defined by models/qwen4/qwen4_kernels.hip instead.
// ---------------------------------------------------------------------------

namespace seppia::models::hybrid_ops {

void apply_solo_step_args(const SoloStepArgs* /*args_dev*/, int64_t* /*dev_pos*/,
                          int32_t* /*dev_ple_prev*/, int /*ple_prev_cap*/,
                          cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "hybrid_ops::apply_solo_step_args is not ported to the HIP backend");
}

void compact_batch_rows_u16(uint16_t* const* /*bufs_dev*/, int /*num_bufs*/, int /*row_elems*/,
                            const kernels::TreeCommit* /*commit_dev*/, cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "hybrid_ops::compact_batch_rows_u16 is not ported to the HIP backend");
}

void compact_rows_u16(uint16_t* /*buf*/, int /*row_elems*/,
                      const kernels::TreeCommit* /*commit_dev*/, cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "hybrid_ops::compact_rows_u16 is not ported to the HIP backend");
}

void copy_strided_bf16(const __nv_bfloat16* /*src*/, int /*src_row_stride*/,
                       __nv_bfloat16* /*dst*/, int /*dst_row_stride*/, int /*rows*/, int /*cols*/,
                       cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "hybrid_ops::copy_strided_bf16 is not ported to the HIP backend");
}

void mask_inactive_router_rows(int32_t* /*top_idx*/, float* /*top_wts*/, int /*tokens*/,
                               int /*top_k*/, const int32_t* /*active_rows_dev*/,
                               cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "hybrid_ops::mask_inactive_router_rows is not ported to the HIP backend");
}

void patch_batch_draft_tokens(int32_t* /*batch_tokens*/, int32_t* /*sampler_draft_tokens*/,
                              const kernels::SlotInput* /*slots_dev*/, int /*bucket_slots*/,
                              const int32_t* const* /*src_tokens_ptr_dev*/,
                              const int32_t* /*src_stride_dev*/,
                              const int8_t* /*src_slot_idx_dev*/, int /*max_rows*/,
                              cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "hybrid_ops::patch_batch_draft_tokens is not ported to the HIP backend");
}

void patch_batch_tree_specs(int32_t* /*batch_tokens*/, kernels::TreeSpec* /*dst_trees_dev*/,
                             const kernels::SlotInput* /*slots_dev*/, int /*bucket_slots*/,
                             const kernels::TreeSpec* const* /*src_trees_ptr_dev*/,
                             const int8_t* /*src_slot_idx_dev*/, int /*max_rows*/,
                             cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "hybrid_ops::patch_batch_tree_specs is not ported to the HIP backend");
}

void qsa_qkv_prep_slots_bf16(const __nv_bfloat16* /*qg*/, int /*qg_row_stride*/,
                              const __nv_bfloat16* /*k_src*/, int /*k_row_stride*/,
                              const __nv_bfloat16* /*v_src*/, int /*v_row_stride*/,
                              const float* /*q_norm_w*/, const float* /*k_norm_w*/,
                              __nv_bfloat16* /*q_out*/, __nv_bfloat16* /*k_out*/,
                              __nv_bfloat16* /*v_out*/, const kernels::SlotInput* /*slots_dev*/,
                              int /*bucket_slots*/, int /*max_rows*/, int /*q_heads*/,
                              int /*kv_heads*/, int /*head_dim*/, int /*rotary_dim*/,
                              float /*eps*/, float /*rope_theta*/, bool /*apply_rope*/,
                              cudaStream_t /*stream*/, const QsaDirectKvStore* /*kv_store*/,
                              const kernels::TreeSpec* /*slot_trees_dev*/,
                              const int64_t* /*slot_rope_deltas_dev*/) {
    SEPPIA_CHECK(false, "hybrid_ops::qsa_qkv_prep_slots_bf16 is not ported to the HIP backend");
}

void select_last_row_bf16(const __nv_bfloat16* /*src*/, const int32_t* /*active_rows_dev*/,
                          int /*max_rows*/, int /*cols*/, __nv_bfloat16* /*dst*/,
                          cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "hybrid_ops::select_last_row_bf16 is not ported to the HIP backend");
}

void verify_accept_tree_topk_dev(const int32_t* /*topk_ids*/, const float* /*topk_vals*/,
                                  int /*top_k*/, const kernels::TreeSpec* /*tree_spec_dev*/,
                                  const SoloStepArgs* /*args_dev*/,
                                  kernels::head::AcceptResult* /*accept_out*/,
                                  kernels::TreeCommit* /*commit_out*/, int32_t* /*emitted_out*/,
                                  cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "hybrid_ops::verify_accept_tree_topk_dev is not ported to the HIP backend");
}

void zero_inactive_rows_bf16(__nv_bfloat16* /*rows_bf16*/,
                             const kernels::SlotInput* /*slots_dev*/, int /*bucket_slots*/,
                             int /*batch_rows*/, int /*cols*/, cudaStream_t /*stream*/) {
    SEPPIA_CHECK(false, "hybrid_ops::zero_inactive_rows_bf16 is not ported to the HIP backend");
}

}  // namespace seppia::models::hybrid_ops

// ---------------------------------------------------------------------------
// GPU vision tower (models/common/vision/vit_merger.h): the CUDA
// implementation lives in vision/vit_merger.cpp + vision/kernels/vit_merger.cu,
// which stay CUDA-only (docs/HIP.md "Known limitations": use --no-vision).
// find_vision_weights answers the honest capability value (nullopt) so
// Qwen4Runtime stays on the text-only path instead of constructing the
// encoder; an explicit vision_path that reaches the encoder fails loud.
// ---------------------------------------------------------------------------

namespace seppia::models::vision {

std::optional<std::filesystem::path> find_vision_weights(
    const std::filesystem::path& /*model_path*/) {
    return std::nullopt;
}

VitMergerEncoder::VitMergerEncoder(const std::filesystem::path& /*path*/,
                                   const gpu::Facts& /*facts*/, const gpu::Paths& /*paths*/,
                                   gpu::VisionFormat /*fmt*/, Stream /*stream*/,
                                   bool /*allow_resident*/, VitMergerConfig /*cfg*/) {
    SEPPIA_CHECK(false, "vision::VitMergerEncoder is not ported to the HIP backend");
}

cuda::DeviceBuffer VitMergerEncoder::encode(const uint8_t* /*rgb*/, int /*height_px*/,
                                            int /*width_px*/) {
    SEPPIA_CHECK(false, "vision::VitMergerEncoder::encode is not ported to the HIP backend");
    return {};
}

}  // namespace seppia::models::vision

// ---------------------------------------------------------------------------
// draft::make (seppia/draft.h): the dflash2/suffix/hybrid GPU drafter
// libraries stay CUDA-only (docs/HIP.md "Known limitations": only native MTP
// works, and it is created via ModelRuntime::make_native_drafter, not here).
// Kind::none stays a truthful no-op; every GPU-backed kind fails loud.
// ---------------------------------------------------------------------------

namespace seppia::draft {

std::unique_ptr<Drafter> make(Kind kind, const Settings& /*settings*/,
                              const gpu::Facts& /*facts*/, bool /*use_cuda_graphs*/,
                              const std::filesystem::path& /*model_path*/,
                              const SharedWeights* /*shared_weights*/, int /*max_ctx_tokens*/,
                              Stream /*stream*/) {
    if (kind == Kind::none) return nullptr;
    SEPPIA_CHECK(false,
                 "draft::make: dflash2/suffix/hybrid drafters are not ported to the HIP backend; "
                 "use the family-native MTP drafter");
    return nullptr;
}

}  // namespace seppia::draft

// ---------------------------------------------------------------------------
// GPU LoRA fold path (lora/lora.h): fold.cu's kernel suite (fold_impl and
// the adapter kernels) stays CUDA-only. The fold path is only reached when
// loading with LoRA adapters; without them the loader never calls these.
// ---------------------------------------------------------------------------

namespace seppia::lora {

std::vector<Factors> read_factors(const Stack& /*stack*/, Apply /*apply*/,
                                  std::string_view /*key*/, void* /*memory*/, Stream /*stream*/,
                                  cuda::Uploader* /*uploader*/) {
    SEPPIA_CHECK(false,
                 "lora::read_factors: the GPU LoRA fold path is not ported to the HIP backend");
    return {};
}

void fold_bf16(void* /*w_bf16*/, int /*rows*/, int /*cols*/,
               std::span<const Factors> /*factors*/, Stream /*stream*/, void* /*scratch*/,
               std::size_t /*scratch_bytes*/) {
    SEPPIA_CHECK(false,
                 "lora::fold_bf16: the GPU LoRA fold path is not ported to the HIP backend");
}

}  // namespace seppia::lora
