#pragma once

#include "seppia/bf16.h"
#include "seppia/types.h"

#include <cstddef>
#include <cstdint>

namespace seppia::models::mistral5::kern {

inline constexpr int k_gdp_qk_dim = 128;
inline constexpr int k_gdp_v_dim = 64;
inline constexpr int k_gdp_householder = 3;
inline constexpr int k_attn_head_dim = 256;
inline constexpr int k_attn_parts = 8;
inline constexpr int k_max_wide = 8;
inline constexpr int k_max_top_k = 16;
inline constexpr int k_max_gemv_tokens = 8;
inline constexpr int k_q8_block_elems = 32;
inline constexpr std::size_t k_q8_block_bytes = 34;
inline constexpr std::size_t k_mxfp4_block_bytes = 17;

constexpr std::size_t q8_row_bytes(int cols) noexcept {
    return static_cast<std::size_t>(cols / k_q8_block_elems) * k_q8_block_bytes;
}

inline constexpr unsigned k_q8p_chunk_cols = 512;

inline constexpr int k_max_out_segs = 6;

struct OutSegs {
    float* out[k_max_out_segs] = {};
    unsigned end[k_max_out_segs] = {};
    unsigned count = 0;
};

constexpr bool q8_packable(int cols) noexcept { return cols > 0 && cols % 256 == 0; }

constexpr std::size_t mxfp4_row_bytes(int cols) noexcept {
    return static_cast<std::size_t>(cols / k_q8_block_elems) * k_mxfp4_block_bytes;
}

constexpr std::size_t attn_partial_floats(int tokens, int heads) noexcept {
    return static_cast<std::size_t>(tokens) * heads * k_attn_parts * (k_attn_head_dim + 2);
}

void embed_wide(float* wide, const int32_t* tokens, const void* table_q8, int n_tokens, int hidden,
                int vocab, int wide_n, Stream stream);

void wide_read_norm(float* out, const float* wide, const float* read_logit, const float* norm_w,
                    int n_tokens, int hidden, int wide_n, float eps, Stream stream);

void wide_write(float* wide, const float* u, const float* u_add, const float* write_logit,
                const float* retain_logit, int n_tokens, int hidden, int wide_n, float max_forget,
                Stream stream);

void rms_norm(float* out, const float* x, const float* w, int rows, int cols, int out_row_offset,
              float eps, Stream stream);

void rms_norm_strided(float* out, int out_stride, const float* x, const float* w, int rows, int cols, float eps,
                      Stream stream);

void layer_norm(float* out, const float* x, const float* gamma, const float* beta, int rows,
                int cols, int out_row_offset, const int32_t* row_offset_dev, float eps,
                Stream stream);

void sqrelu(float* x, std::size_t count, float clamp_scale, Stream stream);

void conv_silu(float* out, float* hist, float* hist_snap, const float* x, const float* weight,
               int n_tokens, int channels, int kernel, Stream stream);

void gdp_scan(float* out, float* state, float* state_snap, float* q, float* k, const float* v, float* decay_raw,
              float* beta_raw, const float* a_log, const float* dt_bias, int n_tokens, int heads, float decay_floor,
              Stream stream);

void gated_norm(float* out, const float* o, const float* gate, const float* weight, int n_tokens,
                int groups, int group_dim, float eps, Stream stream);

void kv_store(__nv_bfloat16* k_cache, __nv_bfloat16* v_cache, const float* k, const float* v,
              int n_tokens, int kv_dim, int pos0, const int32_t* pos_dev, Stream stream);

void dsa_select(int32_t* sel, float* scores, const float* qi, const float* wi, const float* keys,
                int n_tokens, int pos0, const int32_t* pos_dev, int heads, int dim, int top_k,
                int stride, Stream stream);

void attend(float* out, float* partials, const float* q, const __nv_bfloat16* k_cache,
            const __nv_bfloat16* v_cache, const int32_t* sel, int n_tokens, int pos0,
            const int32_t* pos_dev, int heads, int kv_heads, int top_k, Stream stream);

void route(int32_t* idx, float* wts, const float* logits, const float* bias, int n_tokens,
           int experts, int top_k, bool bias_logit, float routed_scale, Stream stream);

void gemv_q8(float* out, const void* w, const float* x, int n_tokens, int cols, int rows,
             Stream stream);

void gemv_f32(float* out, const float* w, const float* x, int n_tokens, int cols, int rows,
              Stream stream);

void repack_q8(void* dst, const void* src, int rows, int cols, Stream stream);

void gemv_q8_packed(float* out, const void* w, const float* x, int n_tokens, int cols, int rows,
                    Stream stream);

void gemv_q8_packed_segs(const OutSegs& segs, const void* w, const float* x, int n_tokens, int cols, int rows,
                         Stream stream);

void experts_up(float* h, const float* latent, const int32_t* idx, const void* w_up, int n_tokens,
                int top_k, int latent_dim, int ff, float clamp_scale, Stream stream);

void experts_down(float* out, const float* h, const int32_t* idx, const float* wts,
                  const void* w_down, int n_tokens, int top_k, int ff, int latent_dim,
                  Stream stream);

void build_lists(int32_t* lists, int32_t* counts, const int32_t* idx, int n_tokens, int top_k,
                 int experts, Stream stream);

void experts_mm(float* out, const float* x, const int32_t* lists, const int32_t* counts,
                const void* w, int n_tokens, int top_k, int experts, int cols, int rows, bool up,
                float clamp_scale, Stream stream);

inline constexpr int k_planes_count = 1;

bool experts_planes_supported(int latent_dim, int ff);

void experts_up_planes(__nv_bfloat16* h_planes, __nv_bfloat16* x_planes, const float* latent,
                       const int32_t* lists, const int32_t* counts, const void* w, int n_tokens, int top_k,
                       int experts, int latent_dim, int ff, float clamp_scale, Stream stream);

void experts_down_planes(float* parts, const __nv_bfloat16* h_planes, const int32_t* lists,
                         const int32_t* counts, const void* w, int n_tokens, int top_k, int experts, int ff,
                         int latent_dim, Stream stream);

void reduce_routes(float* out, const float* parts, const float* wts, int n_tokens, int top_k,
                   int dim, Stream stream);

void dequant_q8(__nv_bfloat16* out, const void* w, std::size_t count, Stream stream);

void to_bf16(__nv_bfloat16* out, const float* x, std::size_t count, Stream stream);

void add(float* x, const float* y, std::size_t count, Stream stream);

void argmax(int32_t* out, const float* logits, int vocab, Stream stream);

}  // namespace seppia::models::mistral5::kern
