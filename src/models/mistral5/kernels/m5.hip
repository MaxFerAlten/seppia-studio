// SPDX-License-Identifier: MIT
// Kernels adapted from antirez/ds4 ds4_mistral5_cuda.cuh and rocm/ds4_rocm_qwen4.cuh
// (Copyright (c) 2026 The ds4.c authors, MIT).
#include "models/mistral5/kernels/m5.h"

#include "core/hip/check.h"
#include "core/check.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cstring>

namespace seppia::models::mistral5::kern {
namespace {

using float8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor(x, d, 32);
    return x;
}

__device__ __forceinline__ float block_sum(float x, float* shared) {
    x = warp_sum(x);
    if ((threadIdx.x & 31u) == 0u) shared[threadIdx.x / 32u] = x;
    __syncthreads();
    float result = 0.0f;
    for (unsigned i = 0; i < blockDim.x / 32u; ++i) result += shared[i];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float sigmoidf(float x) {
    const float e = expf(-fabsf(x));
    return x >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

__device__ __forceinline__ float softplusf(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float logsigmoidf(float x) {
    return x >= 0.0f ? -log1pf(expf(-x)) : (x - log1pf(expf(x)));
}

__device__ __forceinline__ float siluf(float x) { return x * sigmoidf(x); }

__device__ __forceinline__ float clamp_sqreluf(float x, float clamp_scale) {
    if (clamp_scale > 0.0f) x = clamp_scale * tanhf(x / clamp_scale);
    return x > 0.0f ? x * x : 0.0f;
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float q8_value(const char* row, unsigned i) {
    const char* b = row + (i / 32u) * k_q8_block_bytes;
    return __half2float(*reinterpret_cast<const __half*>(b)) *
           static_cast<float>(reinterpret_cast<const int8_t*>(b)[2 + i % 32u]);
}

__device__ __forceinline__ float mxfp4_scale(uint8_t e8) {
    return e8 == 0u ? 0x1p-127f : __uint_as_float(static_cast<unsigned>(e8) << 23);
}

__device__ __forceinline__ float4 mxfp4_value4(const char* row, unsigned i) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(row) + (i / 32u) * k_mxfp4_block_bytes;
    const float scale = mxfp4_scale(b[0]);
    unsigned packed;
    __builtin_memcpy(&packed, b + 1 + i % 16u, 4);
    float4 out;
    float* v = reinterpret_cast<float*>(&out);
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        const unsigned q = (packed >> (k * 8u + (i % 32u / 16u) * 4u)) & 15u;
        const unsigned mag = q & 7u;
        const float level =
            mag < 2u ? 0.5f * mag : __uint_as_float(((mag / 2u + 126u) << 23) | ((mag & 1u) << 22));
        v[k] = (q & 8u ? -level : level) * scale;
    }
    return out;
}

// All eight E2M1 magnitudes have a zero low byte in binary16; two byte permutes rebuild them
// without a per-lane table lookup.
__device__ __forceinline__ float mxfp4_dot8(const uint8_t* q, float4 lo, float4 hi) {
    const uint32_t v = static_cast<uint32_t>(q[0]) | static_cast<uint32_t>(q[1]) << 8 |
                       static_cast<uint32_t>(q[2]) << 16 | static_cast<uint32_t>(q[3]) << 24;
    const uint32_t l =
        __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, v & 0x07070707u) | ((v & 0x08080808u) << 4);
    const uint32_t h =
        __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, (v >> 4) & 0x07070707u) | (v & 0x80808080u);
    float2 w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i].x = __half2float(__ushort_as_half(static_cast<unsigned short>(((l >> (i * 8)) & 255u) << 8)));
        w[i].y = __half2float(__ushort_as_half(static_cast<unsigned short>(((h >> (i * 8)) & 255u) << 8)));
    }
    return fmaf(lo.x, w[0].x, fmaf(lo.y, w[1].x, fmaf(lo.z, w[2].x, fmaf(lo.w, w[3].x,
           fmaf(hi.x, w[0].y, fmaf(hi.y, w[1].y, fmaf(hi.z, w[2].y, hi.w * w[3].y)))))));
}

__device__ __forceinline__ float2 mxfp4_dot2(const char* row0, const char* row1, bool has1,
                                             const float* x, unsigned in_dim) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned nb = in_dim >> 5;
    const unsigned ix = lane >> 2;
    const unsigned it = lane & 3u;
    float a0 = 0.0f;
    float a1 = 0.0f;
    for (unsigned ib = ix; ib < nb; ib += 8u) {
        const float* xb = x + (ib << 5) + (it << 2);
        const float4 xlo = *reinterpret_cast<const float4*>(xb);
        const float4 xhi = *reinterpret_cast<const float4*>(xb + 16u);
        const uint8_t* b0 = reinterpret_cast<const uint8_t*>(row0 + static_cast<uint64_t>(ib) * 17u);
        a0 = fmaf(mxfp4_scale(b0[0]), mxfp4_dot8(b0 + 1u + (it << 2), xlo, xhi), a0);
        if (has1) {
            const uint8_t* b1 = reinterpret_cast<const uint8_t*>(row1 + static_cast<uint64_t>(ib) * 17u);
            a1 = fmaf(mxfp4_scale(b1[0]), mxfp4_dot8(b1 + 1u + (it << 2), xlo, xhi), a1);
        }
    }
    return make_float2(warp_sum(a0), has1 ? warp_sum(a1) : 0.0f);
}

__device__ __forceinline__ int read_pos(const int32_t* pos_dev, int pos0) {
    return pos_dev != nullptr ? *pos_dev : pos0;
}

__global__ void embed_wide_kernel(float* wide, const int32_t* tokens, const char* table,
                                  uint64_t stride, unsigned n_tokens, unsigned hidden,
                                  unsigned vocab, unsigned wide_n) {
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned t = blockIdx.y;
    if (t >= n_tokens || d >= hidden) return;
    int32_t id = tokens[t];
    if (id < 0 || static_cast<unsigned>(id) >= vocab) id = 0;
    const float v = q8_value(table + static_cast<uint64_t>(id) * stride, d);
    for (unsigned s = 0; s < wide_n; ++s) wide[(static_cast<uint64_t>(t) * wide_n + s) * hidden + d] = v;
}

__global__ void wide_read_norm_kernel(float* out, const float* wide, const float* read_logit,
                                      const float* norm_w, unsigned hidden, unsigned wide_n,
                                      float eps) {
    const unsigned t = blockIdx.x;
    __shared__ float weight[k_max_wide];
    __shared__ float red[32];
    if (threadIdx.x < wide_n) weight[threadIdx.x] = sigmoidf(read_logit[threadIdx.x]);
    __syncthreads();
    const float4* src = reinterpret_cast<const float4*>(wide + static_cast<uint64_t>(t) * wide_n * hidden);
    const unsigned quads = hidden >> 2;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const unsigned d4 = threadIdx.x;
    if (d4 < quads) {
        for (unsigned s = 0; s < wide_n; ++s) {
            const float w = weight[s];
            const float4 v = src[static_cast<uint64_t>(s) * quads + d4];
            acc.x += w * v.x;
            acc.y += w * v.y;
            acc.z += w * v.z;
            acc.w += w * v.w;
        }
    }
    const float ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
    const float inv = rsqrtf(block_sum(d4 < quads ? ss : 0.0f, red) / static_cast<float>(hidden) + eps);
    if (d4 < quads) {
        const float4 nw = reinterpret_cast<const float4*>(norm_w)[d4];
        reinterpret_cast<float4*>(out + static_cast<uint64_t>(t) * hidden)[d4] =
            make_float4(acc.x * inv * nw.x, acc.y * inv * nw.y, acc.z * inv * nw.z, acc.w * inv * nw.w);
    }
}

__global__ void wide_write_kernel(float* wide, const float* u, const float* u_add,
                                  const float* write_logit, const float* retain_logit,
                                  unsigned n_tokens, unsigned hidden, unsigned wide_n,
                                  float max_forget) {
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned t = blockIdx.y;
    __shared__ float gain[k_max_wide];
    __shared__ float keep[k_max_wide];
    if (threadIdx.x < wide_n) {
        gain[threadIdx.x] = 2.0f * sigmoidf(write_logit[threadIdx.x]);
        keep[threadIdx.x] = 1.0f - max_forget * sigmoidf(-retain_logit[threadIdx.x]);
    }
    __syncthreads();
    if (t >= n_tokens || d >= hidden) return;
    const uint64_t at = static_cast<uint64_t>(t) * hidden + d;
    const float val = u[at] + (u_add != nullptr ? u_add[at] : 0.0f);
    float* row = wide + static_cast<uint64_t>(t) * wide_n * hidden;
    for (unsigned s = 0; s < wide_n; ++s) {
        const uint64_t i = static_cast<uint64_t>(s) * hidden + d;
        row[i] = keep[s] * row[i] + gain[s] * val;
    }
}

__global__ void rms_norm_kernel(float* out, const float* x, const float* w, unsigned cols,
                                unsigned out_row_offset, unsigned out_stride, float eps) {
    const unsigned t = blockIdx.x;
    __shared__ float red[32];
    const float* xt = x + static_cast<uint64_t>(t) * cols;
    float* yt = out + static_cast<uint64_t>(out_row_offset + t) * out_stride;
    float ss = 0.0f;
    for (unsigned d = threadIdx.x; d < cols; d += blockDim.x) ss += xt[d] * xt[d];
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(cols) + eps);
    for (unsigned d = threadIdx.x; d < cols; d += blockDim.x) yt[d] = xt[d] * inv * w[d];
}

__global__ void layer_norm_kernel(float* out, const float* x, const float* gamma,
                                  const float* beta, unsigned cols, unsigned out_row_offset,
                                  const int32_t* row_offset_dev, float eps) {
    const unsigned t = blockIdx.x;
    const unsigned row_off =
        row_offset_dev != nullptr ? static_cast<unsigned>(*row_offset_dev) : out_row_offset;
    __shared__ float red[32];
    const float* xt = x + static_cast<uint64_t>(t) * cols;
    float* yt = out + static_cast<uint64_t>(row_off + t) * cols;
    float s1 = 0.0f;
    for (unsigned d = threadIdx.x; d < cols; d += blockDim.x) s1 += xt[d];
    const float mean = block_sum(s1, red) / static_cast<float>(cols);
    float s2 = 0.0f;
    for (unsigned d = threadIdx.x; d < cols; d += blockDim.x) {
        const float diff = xt[d] - mean;
        s2 += diff * diff;
    }
    const float inv = rsqrtf(block_sum(s2, red) / static_cast<float>(cols) + eps);
    for (unsigned d = threadIdx.x; d < cols; d += blockDim.x) {
        yt[d] = (xt[d] - mean) * inv * gamma[d] + beta[d];
    }
}

__global__ void sqrelu_kernel(float* x, uint64_t count, float clamp_scale) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) x[i] = clamp_sqreluf(x[i], clamp_scale);
}

__global__ void conv_silu_tiled_kernel(float* out, float* hist, const float* x, const float* cw,
                                       unsigned n_tokens, unsigned channels) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const unsigned first = blockIdx.y * 8u;
    const float* prev = first != 0u ? x + static_cast<uint64_t>(first - 3u) * channels : hist;
    float a = prev[c];
    float b = prev[channels + c];
    float d = prev[2u * channels + c];
    const float* w = cw + static_cast<uint64_t>(c) * 4u;
    for (unsigned t = first; t < n_tokens && t < first + 8u; ++t) {
        const float v = x[static_cast<uint64_t>(t) * channels + c];
        out[static_cast<uint64_t>(t) * channels + c] = siluf(a * w[0] + b * w[1] + d * w[2] + v * w[3]);
        a = b;
        b = d;
        d = v;
    }
    if (first == 0u) {
        for (unsigned j = 0; j < 3u; ++j) hist[j * channels + c] = x[static_cast<uint64_t>(n_tokens - 3u + j) * channels + c];
    }
}

__global__ void conv_silu_kernel(float* out, float* hist, float* hist_snap, const float* x,
                                 const float* cw, unsigned n_tokens, unsigned channels,
                                 unsigned kernel) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const unsigned taps = kernel - 1u;
    float buf[7];
    for (unsigned j = 0; j < taps; ++j) buf[j] = hist[static_cast<uint64_t>(j) * channels + c];
    const float* wc = cw + static_cast<uint64_t>(c) * kernel;
    for (unsigned t = 0; t < n_tokens; ++t) {
        const float cur = x[static_cast<uint64_t>(t) * channels + c];
        float acc = 0.0f;
        for (unsigned j = 0; j < taps; ++j) acc += buf[j] * wc[j];
        acc += cur * wc[taps];
        out[static_cast<uint64_t>(t) * channels + c] = siluf(acc);
        for (unsigned j = 0; j + 1u < taps; ++j) buf[j] = buf[j + 1u];
        if (taps > 0u) buf[taps - 1u] = cur;
        if (t == 0u && hist_snap != nullptr) {
            for (unsigned j = 0; j < taps; ++j) hist_snap[static_cast<uint64_t>(j) * channels + c] = buf[j];
        }
    }
    for (unsigned j = 0; j < taps; ++j) hist[static_cast<uint64_t>(j) * channels + c] = buf[j];
}

// One warp owns a 128-element state column (4 floats per lane); the three Householder updates
// stay sequential in float to keep the reference reduction order.
__global__ __launch_bounds__(128) void gdp_prep_kernel(float4* q, float4* k, float* dec, float* beta,
                                                       const float* a_log, const float* dt_bias, unsigned heads,
                                                       float decay_floor) {
    const unsigned row = blockIdx.x;
    const unsigned h = row % heads;
    const unsigned lane = threadIdx.x % 32u;
    const unsigned wave = threadIdx.x / 32u;
    if (wave < 3u) {
        const unsigned step = 3u * row + wave;
        float4 key = k[step * 32u + lane];
        const float norm = rsqrtf(warp_sum(key.x * key.x + key.y * key.y + key.z * key.z + key.w * key.w) + 1e-6f);
        key.x *= norm;
        key.y *= norm;
        key.z *= norm;
        key.w *= norm;
        k[step * 32u + lane] = key;
        if (lane == 0u) beta[step] = sigmoidf(beta[step]);
    } else {
        float4 query = q[row * 32u + lane];
        const float norm =
            rsqrtf(warp_sum(query.x * query.x + query.y * query.y + query.z * query.z + query.w * query.w) + 1e-6f) *
            rsqrtf(128.0f);
        query.x *= norm;
        query.y *= norm;
        query.z *= norm;
        query.w *= norm;
        q[row * 32u + lane] = query;
        if (lane == 0u) {
            const float ld = -expf(a_log[h]) * softplusf(dec[row] + dt_bias[h]);
            dec[row] = expf(decay_floor < 0.0f ? fmaxf(ld, decay_floor) : ld);
        }
    }
}

__global__ void gdp_scan_kernel(float* out, float* state, float* snap, const float4* q, const float4* k,
                                const float* v, const float* decay, const float* gain, unsigned n_tokens,
                                unsigned heads) {
    const unsigned lane = threadIdx.x % 32u;
    const unsigned h = blockIdx.y;
    const unsigned col = blockIdx.x * 4u + threadIdx.x / 32u;
    float* base = state + (h * 128u + 4u * lane) * 64u + col;
    float sx = base[0];
    float sy = base[64];
    float sz = base[128];
    float sw = base[192];
    for (unsigned t = 0; t < n_tokens; ++t) {
        const unsigned row = t * heads + h;
        const float d = decay[row];
        sx *= d;
        sy *= d;
        sz *= d;
        sw *= d;
#pragma unroll
        for (unsigned u = 0; u < 3u; ++u) {
            const unsigned step = 3u * row + u;
            const float4 key = k[step * 32u + lane];
            const float pred = warp_sum(sx * key.x + sy * key.y + sz * key.z + sw * key.w);
            const float delta = gain[step] * (v[step * 64u + col] - pred);
            sx += key.x * delta;
            sy += key.y * delta;
            sz += key.z * delta;
            sw += key.w * delta;
        }
        if (snap != nullptr && t == 0u) {
            float* saved = snap + (base - state);
            saved[0] = sx;
            saved[64] = sy;
            saved[128] = sz;
            saved[192] = sw;
        }
        const float4 query = q[row * 32u + lane];
        const float value = warp_sum(sx * query.x + sy * query.y + sz * query.z + sw * query.w);
        if (lane == 0u) out[row * 64u + col] = value;
    }
    base[0] = sx;
    base[64] = sy;
    base[128] = sz;
    base[192] = sw;
}

__global__ void gated_norm_kernel(float* out, const float* o, const float* gate, const float* w,
                                  unsigned groups, unsigned group_dim, float eps) {
    const unsigned g = blockIdx.x;
    const unsigned t = blockIdx.y;
    __shared__ float red[32];
    const uint64_t base = static_cast<uint64_t>(t) * groups * group_dim + static_cast<uint64_t>(g) * group_dim;
    const float* wg = w + static_cast<uint64_t>(g) * group_dim;
    float ss = 0.0f;
    for (unsigned i = threadIdx.x; i < group_dim; i += blockDim.x) {
        const float v = o[base + i] * siluf(gate[base + i]);
        out[base + i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(group_dim) + eps);
    for (unsigned i = threadIdx.x; i < group_dim; i += blockDim.x) out[base + i] = out[base + i] * inv * wg[i];
}

__global__ void kv_store_kernel(__nv_bfloat16* k_cache, __nv_bfloat16* v_cache, const float* k,
                                const float* v, unsigned n_tokens, unsigned kv_dim, int pos0,
                                const int32_t* pos_dev) {
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned t = blockIdx.y;
    if (t >= n_tokens || d >= kv_dim) return;
    const uint64_t dst = static_cast<uint64_t>(read_pos(pos_dev, pos0) + static_cast<int>(t)) * kv_dim + d;
    const uint64_t src = static_cast<uint64_t>(t) * kv_dim + d;
    k_cache[dst] = __float2bfloat16(k[src]);
    v_cache[dst] = __float2bfloat16(v[src]);
}

template <int NH, int R>
__global__ void dsa_scores_tiled_kernel(float* scores, const float* qi, const float* wi,
                                        const float* keys, unsigned n_tokens, unsigned pos0,
                                        unsigned top_k, unsigned stride) {
    const unsigned first = blockIdx.x * 32u;
    const unsigned end = pos0 + min(n_tokens, blockIdx.y * (8u * R) + 8u * R);
    if (end <= top_k || first >= end) return;
    const unsigned lane = threadIdx.x % 32u;
    const unsigned warp = threadIdx.x / 32u;
    __shared__ float key[32][129];
#pragma unroll
    for (unsigned r = warp; r < 32u; r += 8u) {
        if (first + r < end) {
            const float4 v = reinterpret_cast<const float4*>(keys)[(first + r) * 32u + lane];
            key[r][4 * lane] = v.x;
            key[r][4 * lane + 1] = v.y;
            key[r][4 * lane + 2] = v.z;
            key[r][4 * lane + 3] = v.w;
        }
    }
    __syncthreads();
    const unsigned t = blockIdx.y * (8u * R) + warp;
    const unsigned j = first + lane;
    if (t >= n_tokens || j >= end) return;
    float prod[R][NH] = {};
#pragma unroll 4
    for (int d = 0; d < 128; d += 4) {
        const float k0 = key[lane][d];
        const float k1 = key[lane][d + 1];
        const float k2 = key[lane][d + 2];
        const float k3 = key[lane][d + 3];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const unsigned qrow = min(t + 8u * r, n_tokens - 1u);
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const float4 v = *reinterpret_cast<const float4*>(qi + (qrow * NH + h) * 128u + d);
                prod[r][h] += v.x * k0;
                prod[r][h] += v.y * k1;
                prod[r][h] += v.z * k2;
                prod[r][h] += v.w * k3;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const unsigned qrow = t + 8u * r;
        if (qrow >= n_tokens || pos0 + qrow < top_k || j > pos0 + qrow) continue;
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            if (prod[r][h] > 0.0f) s += wi[qrow * NH + h] * prod[r][h];
        }
        scores[static_cast<uint64_t>(qrow) * stride + j] = s;
    }
}

__global__ void dsa_scores_kernel(float* scores, const float* qi, const float* wi,
                                  const float* keys, unsigned n_tokens, int pos0,
                                  const int32_t* pos_dev, unsigned heads, unsigned dim,
                                  unsigned top_k, unsigned stride) {
    const unsigned t = blockIdx.y;
    if (t >= n_tokens) return;
    const unsigned seq_len = static_cast<unsigned>(read_pos(pos_dev, pos0)) + t + 1u;
    if (seq_len <= top_k) return;
    const float* qt = qi + static_cast<uint64_t>(t) * heads * dim;
    const float* wt = wi + static_cast<uint64_t>(t) * heads;
    const unsigned step = gridDim.x * blockDim.x;
    for (unsigned j = blockIdx.x * blockDim.x + threadIdx.x; j < seq_len; j += step) {
        const float* kj = keys + static_cast<uint64_t>(j) * dim;
        float s = 0.0f;
        for (unsigned h = 0; h < heads; ++h) {
            const float* qh = qt + static_cast<uint64_t>(h) * dim;
            float dot = 0.0f;
            for (unsigned d = 0; d < dim; ++d) dot += qh[d] * kj[d];
            if (dot > 0.0f) s += wt[h] * dot;
        }
        scores[static_cast<uint64_t>(t) * stride + j] = s;
    }
}

__device__ __forceinline__ uint32_t f32_to_ord(float f) {
    if (!(f == f)) f = -FLT_MAX;
    const uint32_t u = f == 0.0f ? 0u : __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ unsigned vote32(bool take) {
    return static_cast<unsigned>(__ballot(take) >> (threadIdx.x % warpSize & 32u));
}

// Radix select over the order-preserving key, then emit winners in position order; the last
// ties go to the lowest positions, matching the CPU insertion sort.
__global__ void dsa_topk_kernel(int32_t* sel, const float* scores, unsigned n_tokens, int pos0,
                                const int32_t* pos_dev, unsigned top_k, unsigned stride) {
    const unsigned t = blockIdx.x;
    if (t >= n_tokens) return;
    const unsigned seq_len = static_cast<unsigned>(read_pos(pos_dev, pos0)) + t + 1u;
    if (seq_len <= top_k) return;
    int32_t* dst = sel + static_cast<uint64_t>(t) * top_k;
    const float* sc = scores + static_cast<uint64_t>(t) * stride;
    const unsigned tid = threadIdx.x;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_need;
    if (tid == 0u) {
        sh_prefix = 0u;
        sh_need = top_k;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        __syncthreads();
        const uint32_t prefix = sh_prefix;
        const uint32_t mask = shift == 24 ? 0u : (~0u << (shift + 8));
        for (unsigned j = tid; j < seq_len; j += blockDim.x) {
            const uint32_t u = f32_to_ord(sc[j]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t need = sh_need;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (c < need) {
                    need -= c;
                } else {
                    sh_prefix = prefix | (static_cast<uint32_t>(b) << shift);
                    sh_need = need;
                    break;
                }
            }
        }
        __syncthreads();
    }
    const uint32_t thresh = sh_prefix;
    const unsigned warp = tid / 32u;
    const unsigned lane = tid % 32u;
    const unsigned span = ((seq_len + 255u) / 256u) * 32u;
    const unsigned begin = warp * span;
    const unsigned end = min(begin + span, seq_len);
    unsigned wins = 0;
    unsigned ties = 0;
    for (unsigned j = begin; j < end; j += 32u) {
        const unsigned p = j + lane;
        const unsigned key = p < end ? f32_to_ord(sc[p]) : 0u;
        wins += __popc(vote32(p < end && key > thresh));
        ties += __popc(vote32(p < end && key == thresh));
    }
    if (lane == 0u) {
        hist[warp] = wins;
        hist[warp + 8u] = ties;
    }
    __syncthreads();
    unsigned win = 0;
    unsigned tie = top_k - sh_need;
    for (unsigned w = 0; w < warp; ++w) {
        win += hist[w];
        tie += hist[w + 8u];
    }
    const unsigned before = (1u << lane) - 1u;
    for (unsigned j = begin; j < end; j += 32u) {
        const unsigned p = j + lane;
        const unsigned key = p < end ? f32_to_ord(sc[p]) : 0u;
        const unsigned above = vote32(p < end && key > thresh);
        const unsigned equal = vote32(p < end && key == thresh);
        if (p < end && key > thresh) dst[win + __popc(above & before)] = static_cast<int32_t>(p);
        const unsigned rank = tie + __popc(equal & before);
        if (p < end && key == thresh && rank < top_k) dst[rank] = static_cast<int32_t>(p);
        win += __popc(above);
        tie += __popc(equal);
    }
}

// Each warp owns a disjoint key subsequence; with one KV head neighbouring query heads share every
// K/V load. blockDim.x == 256 == head_dim.
template <int H>
__global__ void attend_kernel(float* out, const float* q, const __nv_bfloat16* k_cache,
                              const __nv_bfloat16* v_cache, const int32_t* sel, int pos0,
                              const int32_t* pos_dev, unsigned heads, unsigned kv_heads,
                              unsigned top_k, bool split) {
    const unsigned h = blockIdx.x * H;
    const unsigned t = blockIdx.y;
    const unsigned d = threadIdx.x;
    const unsigned kh = h / (heads / kv_heads);
    const unsigned kv_dim = kv_heads * 256u;
    const unsigned seq_len = static_cast<unsigned>(read_pos(pos_dev, pos0)) + t + 1u;
    const bool sparse = sel != nullptr && seq_len > top_k;
    const unsigned n_iter = sparse ? top_k : seq_len;
    const float scale = rsqrtf(256.0f);
    const unsigned lane = d % 32u;
    const unsigned warp = d / 32u;
    const uint64_t row = (static_cast<uint64_t>(t) * heads + h) * 256u;
    float query[H][8];
    float accum[H][8] = {};
    float peak[H];
    float den[H] = {};
#pragma unroll
    for (int u = 0; u < H; ++u) {
        peak[u] = -FLT_MAX;
#pragma unroll
        for (int i = 0; i < 8; ++i) query[u][i] = q[row + 256 * u + 32 * i + lane] * scale;
    }
    const unsigned parts = (!split || n_iter <= 256u) ? 1u : gridDim.z;
    const unsigned first = blockIdx.z < parts ? blockIdx.z * 8u + warp : n_iter;
    for (unsigned it = first; it < n_iter; it += parts * 8u) {
        const unsigned pos = sparse ? static_cast<unsigned>(sel[static_cast<uint64_t>(t) * top_k + it]) : it;
        if (pos >= seq_len) continue;
        const uint64_t base = static_cast<uint64_t>(pos) * kv_dim + kh * 256u + lane;
        float dot[H] = {};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float key = bf16_to_f32(k_cache[base + 32 * i]);
#pragma unroll
            for (int u = 0; u < H; ++u) dot[u] += query[u][i] * key;
        }
#pragma unroll
        for (int u = 0; u < H; ++u) {
            const float score = warp_sum(dot[u]);
            const float next = fmaxf(peak[u], score);
            const float a = expf(peak[u] - next);
            const float b = expf(score - next);
#pragma unroll
            for (int i = 0; i < 8; ++i) accum[u][i] = accum[u][i] * a + b * bf16_to_f32(v_cache[base + 32 * i]);
            den[u] = den[u] * a + b;
            peak[u] = next;
        }
    }
    __shared__ float part[H][8][256];
    __shared__ float high[H][8];
    __shared__ float weight[H][8];
#pragma unroll
    for (int u = 0; u < H; ++u) {
        if (lane == 0u) {
            high[u][warp] = peak[u];
            weight[u][warp] = den[u];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) part[u][warp][32 * i + lane] = accum[u][i];
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < H; ++u) {
        float m = high[u][0];
#pragma unroll
        for (int i = 1; i < 8; ++i) m = fmaxf(m, high[u][i]);
        float total = 0.0f;
        float val = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = expf(high[u][i] - m);
            total += a * weight[u][i];
            val += a * part[u][i][d];
        }
        if (!split) {
            out[row + 256 * u + d] = total > 0.0f ? val / total : 0.0f;
        } else {
            float* p = out + ((static_cast<uint64_t>(t) * heads + h + u) * gridDim.z + blockIdx.z) * 258u;
            p[d] = val;
            if (d == 0u) {
                p[256] = m;
                p[257] = total;
            }
        }
    }
}

__global__ void attend_merge_kernel(float* out, const float* parts) {
    const unsigned d = threadIdx.x;
    const unsigned row = blockIdx.x;
    const float* p = parts + static_cast<uint64_t>(row) * k_attn_parts * 258u;
    float peak = -FLT_MAX;
    for (int i = 0; i < k_attn_parts; ++i) peak = fmaxf(peak, p[i * 258 + 256]);
    float den = 0.0f;
    float val = 0.0f;
    for (int i = 0; i < k_attn_parts; ++i, p += 258) {
        const float a = expf(p[256] - peak);
        val += a * p[d];
        den += a * p[257];
    }
    out[static_cast<uint64_t>(row) * 256u + d] = den > 0.0f ? val / den : 0.0f;
}

__global__ void route_kernel(int32_t* idx, float* wts, const float* logits, const float* bias,
                             unsigned experts, unsigned top_k, bool bias_logit,
                             float routed_scale) {
    const unsigned t = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const float* lt = logits + static_cast<uint64_t>(t) * experts;
    __shared__ float score[512];
    __shared__ float best_v[8];
    __shared__ unsigned best_i[8];
    __shared__ unsigned picked[k_max_top_k];
    const unsigned lane = tid & 31u;
    const unsigned warp = tid >> 5u;
    const unsigned warps = blockDim.x >> 5u;
    for (unsigned e = tid; e < experts; e += blockDim.x) {
        score[e] = (bias_logit ? lt[e] : sigmoidf(lt[e])) + bias[e];
    }
    __syncthreads();
    for (unsigned k = 0; k < top_k; ++k) {
        float best = -FLT_MAX;
        unsigned best_e = 0xffffffffu;
        for (unsigned e = tid; e < experts; e += blockDim.x) {
            const float s = score[e];
            if (s > best || (s == best && e < best_e)) {
                best = s;
                best_e = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down(best, off, 32);
            const unsigned oi = __shfl_down(best_e, off, 32);
            if (ov > best || (ov == best && oi < best_e)) {
                best = ov;
                best_e = oi;
            }
        }
        if (lane == 0u) {
            best_v[warp] = best;
            best_i[warp] = best_e;
        }
        __syncthreads();
        if (tid == 0u) {
            float bv = best_v[0];
            unsigned be = best_i[0];
            for (unsigned w = 1; w < warps; ++w) {
                if (best_v[w] > bv || (best_v[w] == bv && best_i[w] < be)) {
                    bv = best_v[w];
                    be = best_i[w];
                }
            }
            picked[k] = be;
            if (be < experts) score[be] = -FLT_MAX;
        }
        __syncthreads();
    }
    if (tid == 0u) {
        float ls[k_max_top_k];
        float mx = -FLT_MAX;
        for (unsigned k = 0; k < top_k; ++k) {
            ls[k] = logsigmoidf(lt[picked[k]]);
            mx = fmaxf(mx, ls[k]);
        }
        float denom = 0.0f;
        for (unsigned k = 0; k < top_k; ++k) {
            ls[k] = expf(ls[k] - mx);
            denom += ls[k];
        }
        const float mult = denom > 0.0f ? routed_scale / denom : 0.0f;
        for (unsigned k = 0; k < top_k; ++k) {
            idx[static_cast<uint64_t>(t) * top_k + k] = static_cast<int32_t>(picked[k]);
            wts[static_cast<uint64_t>(t) * top_k + k] = ls[k] * mult;
        }
    }
}

// One- and two-token launches are exact fits; a runtime tail check in their inner loop stalls the
// next weight loads on RDNA.
template <unsigned ROWS>
__global__ void gemv_q8_kernel(float* out, const char* __restrict__ w, const float* __restrict__ x,
                               unsigned n_tokens, unsigned cols, unsigned rows, uint64_t stride) {
    const unsigned row = blockIdx.x * 4u + threadIdx.x / 32u;
    const unsigned lane = threadIdx.x & 31u;
    if (row >= rows) return;
    const char* wr = w + static_cast<uint64_t>(row) * stride;
    float acc[ROWS] = {};
    constexpr int unroll = ROWS <= 2 ? 4 : 1;
#pragma unroll unroll
    for (unsigned i = lane * 4u; i < cols; i += 128u) {
        const char* b = wr + (i / 32u) * k_q8_block_bytes;
        const float scale = __half2float(*reinterpret_cast<const __half*>(b));
        const uint16_t* qv = reinterpret_cast<const uint16_t*>(b + 2 + i % 32u);
        const unsigned q01 = qv[0];
        const unsigned q23 = qv[1];
#pragma unroll
        for (unsigned t = 0; t < ROWS; ++t) {
            if (ROWS <= 2 || t < n_tokens) {
                const float4 v = *reinterpret_cast<const float4*>(x + static_cast<uint64_t>(t) * cols + i);
                float part = static_cast<float>(static_cast<int8_t>(q01)) * v.x;
                part += static_cast<float>(static_cast<int8_t>(q01 >> 8)) * v.y;
                part += static_cast<float>(static_cast<int8_t>(q23)) * v.z;
                part += static_cast<float>(static_cast<int8_t>(q23 >> 8)) * v.w;
                acc[t] += part * scale;
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < ROWS; ++t) {
        if (ROWS <= 2 || t < n_tokens) {
            const float v = warp_sum(acc[t]);
            if (lane == 0u) out[static_cast<uint64_t>(t) * rows + row] = v;
        }
    }
}

__device__ __forceinline__ uint32_t q8p_chunk_k(unsigned cols, unsigned c) {
    const unsigned rem = cols - c * k_q8p_chunk_cols;
    return rem >= k_q8p_chunk_cols ? 4u : rem / 128u;
}

__global__ void repack_q8_kernel(char* dst, const char* src, unsigned rows, unsigned cols, uint64_t stride) {
    const uint64_t g = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    const unsigned groups = cols / 4u;
    if (g >= static_cast<uint64_t>(rows) * groups) return;
    const unsigned row = static_cast<unsigned>(g / groups);
    const unsigned i = static_cast<unsigned>(g % groups) * 4u;
    const char* sr = src + static_cast<uint64_t>(row) * stride;
    char* dr = dst + static_cast<uint64_t>(row) * stride;
    const unsigned c = i / k_q8p_chunk_cols;
    const unsigned r = i % k_q8p_chunk_cols;
    const unsigned kk = r / 128u;
    const unsigned lane = (r % 128u) / 4u;
    const unsigned K = q8p_chunk_k(cols, c);
    const char* b = sr + (i / 32u) * k_q8_block_bytes;
    std::memcpy(dr + c * k_q8p_chunk_cols + lane * 4u * K + kk * 4u, b + 2 + i % 32u, 4);
    if (i % 32u == 0u) {
        const unsigned blk = (i % k_q8p_chunk_cols) / 32u;
        const unsigned scale_at = c * 16u + (blk % 4u) * K + blk / 4u;
        std::memcpy(dr + cols + scale_at * 2u, b, 2);
    }
}

__device__ __forceinline__ float q8p_scale(uint32_t pair, unsigned hi) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(hi ? pair >> 16 : pair & 0xffffu)));
}

__device__ __forceinline__ float q8p_dot4(uint32_t q, float4 v) {
    float part = static_cast<float>(static_cast<int8_t>(q)) * v.x;
    part += static_cast<float>(static_cast<int8_t>(q >> 8)) * v.y;
    part += static_cast<float>(static_cast<int8_t>(q >> 16)) * v.z;
    part += static_cast<float>(static_cast<int8_t>(q >> 24)) * v.w;
    return part;
}

template <unsigned ROWS>
__global__ void gemv_q8p_kernel(OutSegs segs, const char* __restrict__ w, const float* __restrict__ x,
                                unsigned n_tokens, unsigned cols, unsigned rows, uint64_t stride) {
    const unsigned row = blockIdx.x * 4u + threadIdx.x / 32u;
    const unsigned lane = threadIdx.x & 31u;
    if (row >= rows) return;
    const char* wr = w + static_cast<uint64_t>(row) * stride;
    const char* sc = wr + cols;
    float acc[ROWS] = {};
    const unsigned full = cols / k_q8p_chunk_cols;
    for (unsigned c = 0; c < full; ++c) {
        const uint4 q = *reinterpret_cast<const uint4*>(wr + c * k_q8p_chunk_cols + lane * 16u);
        const uint2 s = *reinterpret_cast<const uint2*>(sc + (c * 16u + (lane / 8u) * 4u) * 2u);
        const unsigned i = c * k_q8p_chunk_cols + lane * 4u;
        float4 xv[ROWS][4];
#pragma unroll
        for (unsigned t = 0; t < ROWS; ++t) {
            if (ROWS <= 2 || t < n_tokens) {
#pragma unroll
                for (unsigned kk = 0; kk < 4u; ++kk) {
                    xv[t][kk] = *reinterpret_cast<const float4*>(x + static_cast<uint64_t>(t) * cols + i + kk * 128u);
                }
            }
        }
        const uint32_t qk[4] = {q.x, q.y, q.z, q.w};
        const float sk[4] = {q8p_scale(s.x, 0), q8p_scale(s.x, 1), q8p_scale(s.y, 0), q8p_scale(s.y, 1)};
#pragma unroll
        for (unsigned kk = 0; kk < 4u; ++kk) {
#pragma unroll
            for (unsigned t = 0; t < ROWS; ++t) {
                if (ROWS <= 2 || t < n_tokens) acc[t] += q8p_dot4(qk[kk], xv[t][kk]) * sk[kk];
            }
        }
    }
    const unsigned K = q8p_chunk_k(cols, full);
    for (unsigned kk = 0; kk < K; ++kk) {
        const unsigned base = full * k_q8p_chunk_cols;
        const uint32_t q = *reinterpret_cast<const uint32_t*>(wr + base + lane * 4u * K + kk * 4u);
        const unsigned short sb =
            *reinterpret_cast<const unsigned short*>(sc + (full * 16u + (lane / 8u) * K + kk) * 2u);
        const float scale = __half2float(__ushort_as_half(sb));
        const unsigned i = base + kk * 128u + lane * 4u;
#pragma unroll
        for (unsigned t = 0; t < ROWS; ++t) {
            if (ROWS <= 2 || t < n_tokens) {
                acc[t] += q8p_dot4(q, *reinterpret_cast<const float4*>(x + static_cast<uint64_t>(t) * cols + i)) * scale;
            }
        }
    }
    unsigned seg = 0;
    while (seg + 1u < segs.count && row >= segs.end[seg]) ++seg;
    const unsigned seg_start = seg == 0u ? 0u : segs.end[seg - 1u];
    const unsigned seg_rows = segs.end[seg] - seg_start;
    float* const out = segs.out[seg];
#pragma unroll
    for (unsigned t = 0; t < ROWS; ++t) {
        if (ROWS <= 2 || t < n_tokens) {
            const float v = warp_sum(acc[t]);
            if (lane == 0u) out[static_cast<uint64_t>(t) * seg_rows + (row - seg_start)] = v;
        }
    }
}

template <unsigned T, unsigned U>
__global__ void gemv_f32_kernel(float* out, const float* __restrict__ w, const float* __restrict__ x,
                                unsigned n_tokens, unsigned cols, unsigned rows) {
    const unsigned row = blockIdx.x * 4u + threadIdx.x / 32u;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned t0 = blockIdx.y * T;
    if (row >= rows) return;
    const float* wr = w + static_cast<uint64_t>(row) * cols;
    float acc[T] = {};
    for (unsigned i0 = lane; i0 < cols; i0 += 32u * U) {
        float wv[U];
#pragma unroll
        for (unsigned u = 0; u < U; ++u) wv[u] = wr[i0 + 32u * u];
#pragma unroll
        for (unsigned u = 0; u < U; ++u) {
            const unsigned i = i0 + 32u * u;
#pragma unroll
            for (unsigned t = 0; t < T; ++t) {
                if (T <= 2 || t0 + t < n_tokens) acc[t] = fmaf(wv[u], x[static_cast<uint64_t>(t0 + t) * cols + i], acc[t]);
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < T; ++t) {
        if (T <= 2 || t0 + t < n_tokens) {
            const float v = warp_sum(acc[t]);
            if (lane == 0u) out[static_cast<uint64_t>(t0 + t) * rows + row] = v;
        }
    }
}

template <unsigned TM, unsigned RM>
__global__ __launch_bounds__(256) void gemm_f32_kernel(float* out, const float* __restrict__ w,
                                                       const float* __restrict__ x, unsigned n_tokens,
                                                       unsigned cols, unsigned rows) {
    constexpr unsigned k_bk = 32;
    constexpr unsigned k_tt = TM / 16u;
    constexpr unsigned k_rt = RM / 16u;
    __shared__ float xs[k_bk][TM + 4];
    __shared__ float ws[k_bk][RM + 4];
    const unsigned tid = threadIdx.x;
    const unsigned t0 = blockIdx.y * TM;
    const unsigned r0 = blockIdx.x * RM;
    const unsigned tx = tid % 16u;
    const unsigned ty = tid / 16u;
    float acc[k_tt][k_rt] = {};
    for (unsigned k0 = 0; k0 < cols; k0 += k_bk) {
        for (unsigned i = tid; i < TM * k_bk / 4u; i += 256u) {
            const unsigned t = i / (k_bk / 4u);
            const unsigned kk = (i % (k_bk / 4u)) * 4u;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t0 + t < n_tokens) v = *reinterpret_cast<const float4*>(x + static_cast<uint64_t>(t0 + t) * cols + k0 + kk);
            xs[kk + 0u][t] = v.x;
            xs[kk + 1u][t] = v.y;
            xs[kk + 2u][t] = v.z;
            xs[kk + 3u][t] = v.w;
        }
        for (unsigned i = tid; i < RM * k_bk / 4u; i += 256u) {
            const unsigned r = i / (k_bk / 4u);
            const unsigned kk = (i % (k_bk / 4u)) * 4u;
            const float4 v = *reinterpret_cast<const float4*>(w + static_cast<uint64_t>(r0 + r) * cols + k0 + kk);
            ws[kk + 0u][r] = v.x;
            ws[kk + 1u][r] = v.y;
            ws[kk + 2u][r] = v.z;
            ws[kk + 3u][r] = v.w;
        }
        __syncthreads();
        float part[k_tt][k_rt] = {};
#pragma unroll 8
        for (unsigned kk = 0; kk < k_bk; ++kk) {
            float xv[k_tt];
            float wv[k_rt];
#pragma unroll
            for (unsigned a = 0; a < k_tt; ++a) xv[a] = xs[kk][ty + 16u * a];
#pragma unroll
            for (unsigned b = 0; b < k_rt; ++b) wv[b] = ws[kk][tx + 16u * b];
#pragma unroll
            for (unsigned a = 0; a < k_tt; ++a) {
#pragma unroll
                for (unsigned b = 0; b < k_rt; ++b) part[a][b] = fmaf(xv[a], wv[b], part[a][b]);
            }
        }
#pragma unroll
        for (unsigned a = 0; a < k_tt; ++a) {
#pragma unroll
            for (unsigned b = 0; b < k_rt; ++b) acc[a][b] += part[a][b];
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned a = 0; a < k_tt; ++a) {
        const unsigned t = t0 + ty + 16u * a;
        if (t >= n_tokens) continue;
#pragma unroll
        for (unsigned b = 0; b < k_rt; ++b) out[static_cast<uint64_t>(t) * rows + r0 + tx + 16u * b] = acc[a][b];
    }
}

__global__ void experts_up_kernel(float* h, const float* latent, const int32_t* idx,
                                  const char* w_up, unsigned n_tokens, unsigned top_k,
                                  unsigned latent_dim, unsigned ff, uint64_t row_stride,
                                  uint64_t exp_stride, float clamp_scale) {
    const unsigned row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
    const unsigned tk = blockIdx.y;
    if (tk >= n_tokens * top_k || row0 >= ff) return;
    const bool has1 = row0 + 1u < ff;
    const int32_t e = idx[tk];
    if (e < 0) return;
    const char* wbase = w_up + static_cast<uint64_t>(e) * exp_stride + static_cast<uint64_t>(row0) * row_stride;
    const float2 v = mxfp4_dot2(wbase, wbase + row_stride, has1,
                                latent + static_cast<uint64_t>(tk / top_k) * latent_dim, latent_dim);
    if ((threadIdx.x & 31u) == 0u) {
        const uint64_t at = static_cast<uint64_t>(tk) * ff + row0;
        h[at] = clamp_sqreluf(v.x, clamp_scale);
        if (has1) h[at + 1u] = clamp_sqreluf(v.y, clamp_scale);
    }
}

__global__ void experts_down_kernel(float* out, const float* h, const int32_t* idx,
                                    const float* wts, const char* w_down, unsigned top_k,
                                    unsigned ff, unsigned latent_dim, uint64_t row_stride,
                                    uint64_t exp_stride) {
    const unsigned row0 = blockIdx.x * 2u;
    const unsigned t = blockIdx.y;
    if (row0 >= latent_dim) return;
    const bool has1 = row0 + 1u < latent_dim;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned lane = threadIdx.x & 31u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (unsigned k = warp; k < top_k; k += 4u) {
        const unsigned tk = t * top_k + k;
        const int32_t e = idx[tk];
        if (e < 0) continue;
        const float wk = wts[tk];
        const char* wbase = w_down + static_cast<uint64_t>(e) * exp_stride + static_cast<uint64_t>(row0) * row_stride;
        const float2 v = mxfp4_dot2(wbase, wbase + row_stride, has1, h + static_cast<uint64_t>(tk) * ff, ff);
        acc0 = fmaf(wk, v.x, acc0);
        acc1 = fmaf(wk, v.y, acc1);
    }
    __shared__ float sh0[4];
    __shared__ float sh1[4];
    if (lane == 0u) {
        sh0[warp] = acc0;
        sh1[warp] = acc1;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint64_t at = static_cast<uint64_t>(t) * latent_dim + row0;
        out[at] = (sh0[0] + sh0[1]) + (sh0[2] + sh0[3]);
        if (has1) out[at + 1u] = (sh1[0] + sh1[1]) + (sh1[2] + sh1[3]);
    }
}

__global__ void build_lists_kernel(int32_t* lists, int32_t* counts, const int32_t* idx,
                                   unsigned slots, unsigned list_cap) {
    const unsigned e = blockIdx.x;
    const unsigned lane = threadIdx.x;
    unsigned written = 0;
    for (unsigned base = 0; base < slots; base += 32u) {
        const unsigned s = base + lane;
        const bool take = s < slots && idx[s] == static_cast<int32_t>(e);
        const unsigned mask = vote32(take);
        if (take) lists[static_cast<uint64_t>(e) * list_cap + written + __popc(mask & ((1u << lane) - 1u))] = static_cast<int32_t>(s);
        written += __popc(mask);
    }
    if (lane == 0u) counts[e] = static_cast<int32_t>(written);
}

__global__ __launch_bounds__(128) void experts_mm_fma_kernel(float* out, const float* x,
                                                             const int32_t* lists,
                                                             const int32_t* counts,
                                                             const char* weights,
                                                             unsigned list_cap, unsigned top_k,
                                                             unsigned cols, unsigned rows,
                                                             uint64_t stride, bool up,
                                                             float clamp_scale) {
    const unsigned e = blockIdx.y;
    const unsigned count = static_cast<unsigned>(counts[e]);
    if (blockIdx.z * 16u >= count) return;
    const int32_t* list = lists + static_cast<uint64_t>(e) * list_cap;
    const unsigned tid = threadIdx.x;
    const unsigned row = blockIdx.x * 64u;
    const char* base = weights + (static_cast<uint64_t>(e) * rows + row) * stride;
    __shared__ float w[64][33];
    __shared__ float a[16][33];
    for (unsigned first = blockIdx.z * 16u; first < count; first += 16u * gridDim.z) {
        const unsigned item = first + tid / 8u;
        const unsigned p = item < count ? static_cast<unsigned>(list[item]) : 0u;
        const uint64_t src = static_cast<uint64_t>(up ? p / top_k : p) * cols;
        float acc[2][4] = {};
        for (unsigned k = 0; k < cols; k += 32u) {
            const unsigned col = (tid % 8u) * 4u;
            const float4 v = *reinterpret_cast<const float4*>(x + src + k + col);
#pragma unroll
            for (unsigned i = 0; i < 4u; ++i) a[tid / 8u][col + i] = reinterpret_cast<const float*>(&v)[i];
#pragma unroll
            for (unsigned r = tid / 8u; r < 64u; r += 16u) {
                const float4 b = mxfp4_value4(base + r * stride, k + col);
#pragma unroll
                for (unsigned i = 0; i < 4u; ++i) w[r][col + i] = reinterpret_cast<const float*>(&b)[i];
            }
            __syncthreads();
#pragma unroll
            for (unsigned i = 0; i < 32u; ++i) {
#pragma unroll
                for (unsigned r = 0; r < 4u; ++r) {
#pragma unroll
                    for (unsigned t = 0; t < 2u; ++t) acc[t][r] += w[tid % 16u + 16u * r][i] * a[tid / 16u + 8u * t][i];
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (unsigned t = 0; t < 2u; ++t) {
            const unsigned at = first + tid / 16u + 8u * t;
            if (at >= count) continue;
#pragma unroll
            for (unsigned r = 0; r < 4u; ++r) {
                const float y = acc[t][r];
                out[static_cast<uint64_t>(list[at]) * rows + row + tid % 16u + 16u * r] =
                    up ? clamp_sqreluf(y, clamp_scale) : y;
            }
        }
    }
}

inline constexpr unsigned k_planes = k_planes_count;
inline constexpr int k_gemm_f32_min_tokens = 32;
inline constexpr unsigned k_planes_chunks = 4;
inline constexpr unsigned k_planes_groups = 2;
inline constexpr int k_planes_rows = 64 * k_planes_groups;

unsigned grouped_split(int n_tokens) { return n_tokens >= 2048 ? 4u : n_tokens >= 512 ? 2u : 1u; }

__device__ __forceinline__ uint32_t byte_window(const uint32_t* r, unsigned offset) {
    return offset % 4u == 0u ? r[offset / 4u] : __builtin_amdgcn_alignbyte(r[offset / 4u + 1u], r[offset / 4u], offset % 4u);
}

__device__ __forceinline__ void e2m1_bf16x4(uint32_t n, uint32_t& w01, uint32_t& w23) {
    const uint32_t mag = n & 0x07070707u;
    const uint32_t hi = __builtin_amdgcn_perm(0x40404040u, 0x3f3f3f00u, mag) | ((n & 0x08080808u) << 4);
    const uint32_t lo = __builtin_amdgcn_perm(0xc0804000u, 0xc0800000u, mag);
    w01 = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
    w23 = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
}

template <unsigned P, unsigned CH, unsigned RG, bool UP>
__global__ __launch_bounds__(128) void experts_planes_kernel(void* out, const __bf16* xp, uint64_t x_plane,
                                                           const int32_t* lists, const int32_t* counts,
                                                           const char* weights, unsigned list_cap,
                                                           unsigned top_k, unsigned cols, unsigned rows,
                                                           uint64_t stride, uint64_t out_plane,
                                                           float clamp_scale) {
#if defined(__GFX11__)
    using b16 = __bf16 __attribute__((ext_vector_type(16)));
    constexpr unsigned k_routes = 16u * CH;
    constexpr unsigned k_blocks = 4u;
    const unsigned e = blockIdx.y;
    const unsigned count = static_cast<unsigned>(counts[e]);
    if (blockIdx.z * k_routes >= count) return;
    const int32_t* list = lists + static_cast<uint64_t>(e) * list_cap;
    const unsigned lane = threadIdx.x % 32u;
    const unsigned wave = threadIdx.x / 32u;
    const unsigned row0 = blockIdx.x * 64u * RG + wave * 16u * RG;
    const char* wrow[RG];
#pragma unroll
    for (unsigned g = 0; g < RG; ++g) {
        wrow[g] = weights + (static_cast<uint64_t>(e) * rows + row0 + g * 16u + lane % 16u) * stride;
    }
    for (unsigned first = blockIdx.z * k_routes; first < count; first += k_routes * gridDim.z) {
        const unsigned chunks = min((count - first + 15u) / 16u, CH);
        const __bf16* src[CH];
#pragma unroll
        for (unsigned c = 0; c < CH; ++c) {
            const unsigned item = first + c * 16u + lane % 16u;
            const unsigned p = item < count ? static_cast<unsigned>(list[item]) : 0u;
            src[c] = xp + static_cast<uint64_t>(UP ? p / top_k : p) * cols;
        }
        float8 acc[RG][CH] = {};
        for (unsigned kb = 0; kb < cols / 32u; kb += k_blocks) {
            uint32_t r[RG][17];
#pragma unroll
            for (unsigned g = 0; g < RG; ++g) {
                const uintptr_t at = reinterpret_cast<uintptr_t>(wrow[g]) + kb * k_mxfp4_block_bytes;
                const unsigned sh = static_cast<unsigned>(at & 3u);
                const uint32_t* d = reinterpret_cast<const uint32_t*>(at - sh);
                uint32_t raw[18];
#pragma unroll
                for (unsigned q = 0; q < 17u; ++q) raw[q] = d[q];
                raw[17] = sh != 0u ? d[17] : 0u;
#pragma unroll
                for (unsigned q = 0; q < 17u; ++q) r[g][q] = __builtin_amdgcn_alignbyte(raw[q + 1u], raw[q], sh);
            }
#pragma unroll
            for (unsigned b = 0; b < k_blocks; ++b) {
                b16 wlo[RG];
                b16 whi[RG];
                float scale[RG];
#pragma unroll
                for (unsigned g = 0; g < RG; ++g) {
                    scale[g] = mxfp4_scale(static_cast<uint8_t>(byte_window(r[g], b * 17u) & 255u));
                    uint32_t lo[8];
                    uint32_t hi[8];
#pragma unroll
                    for (unsigned q = 0; q < 4u; ++q) {
                        const uint32_t n = byte_window(r[g], b * 17u + 1u + q * 4u);
                        e2m1_bf16x4(n & 0x0f0f0f0fu, lo[2u * q], lo[2u * q + 1u]);
                        e2m1_bf16x4((n >> 4) & 0x0f0f0f0fu, hi[2u * q], hi[2u * q + 1u]);
                    }
                    __builtin_memcpy(&wlo[g], lo, sizeof(lo));
                    __builtin_memcpy(&whi[g], hi, sizeof(hi));
                }
#pragma unroll
                for (unsigned c = 0; c < CH; ++c) {
                    if (c >= chunks) continue;
                    float8 blk[RG] = {};
#pragma unroll
                    for (unsigned j = 0; j < P; ++j) {
                        const __bf16* xs = src[c] + j * x_plane + (kb + b) * 32u;
                        b16 x0;
                        b16 x1;
                        __builtin_memcpy(&x0, xs, sizeof(x0));
                        __builtin_memcpy(&x1, xs + 16, sizeof(x1));
#pragma unroll
                        for (unsigned g = 0; g < RG; ++g) {
                            blk[g] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x0, wlo[g], blk[g]);
                            blk[g] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(x1, whi[g], blk[g]);
                        }
                    }
#pragma unroll
                    for (unsigned g = 0; g < RG; ++g) {
#pragma unroll
                        for (unsigned i = 0; i < 8u; ++i) acc[g][c][i] = fmaf(scale[g], blk[g][i], acc[g][c][i]);
                    }
                }
            }
        }
#pragma unroll
        for (unsigned c = 0; c < CH; ++c) {
            if (c >= chunks) continue;
#pragma unroll
            for (unsigned i = 0; i < 8u; ++i) {
                const unsigned at = first + c * 16u + i * 2u + lane / 16u;
                if (at >= count) continue;
                const uint64_t slot = static_cast<uint64_t>(list[at]);
#pragma unroll
                for (unsigned g = 0; g < RG; ++g) {
                    const uint64_t o = slot * rows + row0 + g * 16u + lane % 16u;
                    if constexpr (UP) {
                        float y = clamp_sqreluf(acc[g][c][i], clamp_scale);
#pragma unroll
                        for (unsigned j = 0; j < P; ++j) {
                            const __bf16 piece = static_cast<__bf16>(y);
                            static_cast<__bf16*>(out)[j * out_plane + o] = piece;
                            y -= static_cast<float>(piece);
                        }
                    } else {
                        static_cast<float*>(out)[o] = acc[g][c][i];
                    }
                }
            }
        }
    }
#else
    (void)out; (void)xp; (void)x_plane; (void)lists; (void)counts; (void)weights; (void)list_cap;
    (void)top_k; (void)cols; (void)rows; (void)stride; (void)out_plane; (void)clamp_scale;
#endif
}

template <unsigned P>
__global__ void split_planes_kernel(__bf16* out, const float* x, uint64_t n) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float f = x[i];
#pragma unroll
    for (unsigned j = 0; j < P; ++j) {
        const __bf16 piece = static_cast<__bf16>(f);
        out[j * n + i] = piece;
        f -= static_cast<float>(piece);
    }
}

__global__ void reduce_routes_kernel(float* out, const float* parts, const float* wts,
                                     unsigned top_k, unsigned dim) {
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned t = blockIdx.y;
    if (d >= dim) return;
    float acc = 0.0f;
    for (unsigned k = 0; k < top_k; ++k) {
        const uint64_t slot = static_cast<uint64_t>(t) * top_k + k;
        acc += wts[slot] * parts[slot * dim + d];
    }
    out[static_cast<uint64_t>(t) * dim + d] = acc;
}

__global__ void dequant_q8_kernel(__nv_bfloat16* out, const char* w, uint64_t count) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out[i] = __float2bfloat16(q8_value(w + (i / 32u) * k_q8_block_bytes, static_cast<unsigned>(i % 32u)));
}

__global__ void to_bf16_kernel(__nv_bfloat16* out, const float* x, uint64_t count) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __float2bfloat16(x[i]);
}

__global__ void add_kernel(float* x, const float* y, uint64_t count) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) x[i] += y[i];
}

__global__ void argmax_kernel(int32_t* out, const float* logits, unsigned vocab) {
    __shared__ float best_v[32];
    __shared__ int best_i[32];
    float best = -FLT_MAX;
    int best_e = 0x7fffffff;
    for (unsigned i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = logits[i];
        if (v > best || (v == best && static_cast<int>(i) < best_e)) {
            best = v;
            best_e = static_cast<int>(i);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down(best, off, 32);
        const int oi = __shfl_down(best_e, off, 32);
        if (ov > best || (ov == best && oi < best_e)) {
            best = ov;
            best_e = oi;
        }
    }
    if ((threadIdx.x & 31u) == 0u) {
        best_v[threadIdx.x / 32u] = best;
        best_i[threadIdx.x / 32u] = best_e;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        for (unsigned w = 1; w < blockDim.x / 32u; ++w) {
            if (best_v[w] > best_v[0] || (best_v[w] == best_v[0] && best_i[w] < best_i[0])) {
                best_v[0] = best_v[w];
                best_i[0] = best_i[w];
            }
        }
        *out = best_i[0];
    }
}

bool device_has_wmma() {
    int device = 0;
    HIP_CHECK(hipGetDevice(&device));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, device));
    return std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
}

unsigned blocks_for(std::size_t count, unsigned threads) noexcept {
    return static_cast<unsigned>((count + threads - 1) / threads);
}

void launched() { HIP_CHECK(hipGetLastError()); }

}  // namespace

void embed_wide(float* wide, const int32_t* tokens, const void* table_q8, int n_tokens, int hidden,
                int vocab, int wide_n, Stream stream) {
    SEPPIA_CHECK(n_tokens > 0 && hidden % 32 == 0 && wide_n > 0 && wide_n <= k_max_wide,
                 "mistral5::embed_wide: bad shape");
    embed_wide_kernel<<<dim3(blocks_for(hidden, 256), n_tokens), 256, 0, stream>>>(
        wide, tokens, static_cast<const char*>(table_q8), q8_row_bytes(hidden), n_tokens, hidden, vocab,
        wide_n);
    launched();
}

void wide_read_norm(float* out, const float* wide, const float* read_logit, const float* norm_w,
                    int n_tokens, int hidden, int wide_n, float eps, Stream stream) {
    SEPPIA_CHECK(n_tokens > 0 && hidden % 4 == 0 && hidden / 4 <= 1024 && wide_n <= k_max_wide,
                 "mistral5::wide_read_norm: bad shape");
    wide_read_norm_kernel<<<n_tokens, 1024, 0, stream>>>(out, wide, read_logit, norm_w, hidden, wide_n,
                                                        eps);
    launched();
}

void wide_write(float* wide, const float* u, const float* u_add, const float* write_logit,
                const float* retain_logit, int n_tokens, int hidden, int wide_n, float max_forget,
                Stream stream) {
    SEPPIA_CHECK(n_tokens > 0 && wide_n <= k_max_wide, "mistral5::wide_write: bad shape");
    wide_write_kernel<<<dim3(blocks_for(hidden, 256), n_tokens), 256, 0, stream>>>(
        wide, u, u_add, write_logit, retain_logit, n_tokens, hidden, wide_n, max_forget);
    launched();
}

void rms_norm(float* out, const float* x, const float* w, int rows, int cols, int out_row_offset,
              float eps, Stream stream) {
    if (rows <= 0) return;
    rms_norm_kernel<<<rows, 256, 0, stream>>>(out, x, w, cols, out_row_offset, cols, eps);
    launched();
}

void rms_norm_strided(float* out, int out_stride, const float* x, const float* w, int rows, int cols, float eps,
                      Stream stream) {
    SEPPIA_CHECK(out_stride >= cols, "mistral5::rms_norm_strided: bad stride");
    if (rows <= 0) return;
    rms_norm_kernel<<<rows, 256, 0, stream>>>(out, x, w, cols, 0, out_stride, eps);
    launched();
}

void layer_norm(float* out, const float* x, const float* gamma, const float* beta, int rows,
                int cols, int out_row_offset, const int32_t* row_offset_dev, float eps,
                Stream stream) {
    if (rows <= 0) return;
    layer_norm_kernel<<<rows, 256, 0, stream>>>(out, x, gamma, beta, cols, out_row_offset,
                                               row_offset_dev, eps);
    launched();
}

void sqrelu(float* x, std::size_t count, float clamp_scale, Stream stream) {
    if (count == 0) return;
    sqrelu_kernel<<<blocks_for(count, 256), 256, 0, stream>>>(x, count, clamp_scale);
    launched();
}

void conv_silu(float* out, float* hist, float* hist_snap, const float* x, const float* weight,
               int n_tokens, int channels, int kernel, Stream stream) {
    SEPPIA_CHECK(n_tokens > 0 && kernel >= 2 && kernel <= 8, "mistral5::conv_silu: bad shape");
    const unsigned grid = blocks_for(channels, 256);
    if (kernel == 4 && n_tokens >= 16 && hist_snap == nullptr) {
        const unsigned tiles = static_cast<unsigned>((n_tokens + 7) / 8);
        conv_silu_tiled_kernel<<<dim3(grid, tiles), 256, 0, stream>>>(out, hist, x, weight, n_tokens,
                                                                    channels);
        launched();
        return;
    }
    conv_silu_kernel<<<grid, 256, 0, stream>>>(out, hist, hist_snap, x, weight, n_tokens, channels,
                                              kernel);
    launched();
}

void gdp_scan(float* out, float* state, float* state_snap, float* q, float* k, const float* v, float* decay_raw,
              float* beta_raw, const float* a_log, const float* dt_bias, int n_tokens, int heads, float decay_floor,
              Stream stream) {
    SEPPIA_CHECK(n_tokens > 0 && heads > 0, "mistral5::gdp_scan: bad shape");
    gdp_prep_kernel<<<static_cast<unsigned>(n_tokens * heads), 128, 0, stream>>>(
        reinterpret_cast<float4*>(q), reinterpret_cast<float4*>(k), decay_raw, beta_raw, a_log, dt_bias,
        static_cast<unsigned>(heads), decay_floor);
    gdp_scan_kernel<<<dim3(k_gdp_v_dim / 4, heads), 128, 0, stream>>>(
        out, state, state_snap, reinterpret_cast<const float4*>(q), reinterpret_cast<const float4*>(k), v,
        decay_raw, beta_raw, n_tokens, heads);
    launched();
}

void gated_norm(float* out, const float* o, const float* gate, const float* weight, int n_tokens,
                int groups, int group_dim, float eps, Stream stream) {
    gated_norm_kernel<<<dim3(groups, n_tokens), 256, 0, stream>>>(out, o, gate, weight, groups,
                                                                 group_dim, eps);
    launched();
}

void kv_store(__nv_bfloat16* k_cache, __nv_bfloat16* v_cache, const float* k, const float* v,
              int n_tokens, int kv_dim, int pos0, const int32_t* pos_dev, Stream stream) {
    kv_store_kernel<<<dim3(blocks_for(kv_dim, 256), n_tokens), 256, 0, stream>>>(
        k_cache, v_cache, k, v, n_tokens, kv_dim, pos0, pos_dev);
    launched();
}

void dsa_select(int32_t* sel, float* scores, const float* qi, const float* wi, const float* keys,
                int n_tokens, int pos0, const int32_t* pos_dev, int heads, int dim, int top_k,
                int stride, Stream stream) {
    SEPPIA_CHECK(n_tokens > 0 && dim == 128 && top_k > 0, "mistral5::dsa_select: bad shape");
    if (pos_dev == nullptr && pos0 + n_tokens <= top_k) return;
    if (pos_dev == nullptr && n_tokens >= 8 && heads == 4) {
        const unsigned cols = static_cast<unsigned>((pos0 + n_tokens + 31) / 32);
        dsa_scores_tiled_kernel<4, 4><<<dim3(cols, static_cast<unsigned>((n_tokens + 31) / 32)), 256, 0,
                                        stream>>>(scores, qi, wi, keys, n_tokens, pos0, top_k, stride);
    } else {
        const unsigned span = pos_dev != nullptr ? static_cast<unsigned>(stride)
                                                 : static_cast<unsigned>(pos0 + n_tokens);
        const unsigned bx = std::min(blocks_for(span, 256), 64u);
        dsa_scores_kernel<<<dim3(bx > 0 ? bx : 1u, n_tokens), 256, 0, stream>>>(
            scores, qi, wi, keys, n_tokens, pos0, pos_dev, heads, dim, top_k, stride);
    }
    launched();
    dsa_topk_kernel<<<n_tokens, 256, 0, stream>>>(sel, scores, n_tokens, pos0, pos_dev, top_k, stride);
    launched();
}

void attend(float* out, float* partials, const float* q, const __nv_bfloat16* k_cache,
            const __nv_bfloat16* v_cache, const int32_t* sel, int n_tokens, int pos0,
            const int32_t* pos_dev, int heads, int kv_heads, int top_k, Stream stream) {
    SEPPIA_CHECK(n_tokens > 0 && heads % kv_heads == 0, "mistral5::attend: bad shape");
    const bool split = n_tokens <= 2 && partials != nullptr;
    const bool paired = kv_heads == 1 && heads % 2 == 0 && n_tokens >= 32;
    const dim3 grid(paired ? heads / 2 : heads, n_tokens, split ? k_attn_parts : 1);
    float* dst = split ? partials : out;
    if (paired) {
        attend_kernel<2><<<grid, 256, 0, stream>>>(dst, q, k_cache, v_cache, sel, pos0, pos_dev,
                                                  heads, kv_heads, top_k, split);
    } else {
        attend_kernel<1><<<grid, 256, 0, stream>>>(dst, q, k_cache, v_cache, sel, pos0, pos_dev,
                                                  heads, kv_heads, top_k, split);
    }
    launched();
    if (split) {
        attend_merge_kernel<<<heads * n_tokens, 256, 0, stream>>>(out, partials);
        launched();
    }
}

void route(int32_t* idx, float* wts, const float* logits, const float* bias, int n_tokens,
           int experts, int top_k, bool bias_logit, float routed_scale, Stream stream) {
    SEPPIA_CHECK(n_tokens > 0 && experts <= 512 && top_k <= k_max_top_k, "mistral5::route: bad shape");
    route_kernel<<<n_tokens, 256, 0, stream>>>(idx, wts, logits, bias, experts, top_k, bias_logit,
                                              routed_scale);
    launched();
}

void gemv_q8(float* out, const void* w, const float* x, int n_tokens, int cols, int rows,
             Stream stream) {
    SEPPIA_CHECK(n_tokens > 0 && n_tokens <= k_max_gemv_tokens && cols % 128 == 0,
                 "mistral5::gemv_q8: bad shape");
    const char* wp = static_cast<const char*>(w);
    const uint64_t stride = q8_row_bytes(cols);
    const unsigned grid = blocks_for(rows, 4);
    if (n_tokens == 1) {
        gemv_q8_kernel<1><<<grid, 128, 0, stream>>>(out, wp, x, n_tokens, cols, rows, stride);
    } else if (n_tokens == 2) {
        gemv_q8_kernel<2><<<grid, 128, 0, stream>>>(out, wp, x, n_tokens, cols, rows, stride);
    } else if (n_tokens <= 4) {
        gemv_q8_kernel<4><<<grid, 128, 0, stream>>>(out, wp, x, n_tokens, cols, rows, stride);
    } else {
        gemv_q8_kernel<8><<<grid, 128, 0, stream>>>(out, wp, x, n_tokens, cols, rows, stride);
    }
    launched();
}

void gemv_f32(float* out, const float* w, const float* x, int n_tokens, int cols, int rows,
              Stream stream) {
    SEPPIA_CHECK(n_tokens > 0 && cols > 0 && rows > 0, "mistral5::gemv_f32: bad shape");
    const unsigned grid_x = blocks_for(rows, 4);
    if (n_tokens == 1 && cols % 768 == 0) {
        gemv_f32_kernel<1, 24><<<grid_x, 128, 0, stream>>>(out, w, x, n_tokens, cols, rows);
    } else if (n_tokens == 2 && cols % 256 == 0) {
        gemv_f32_kernel<2, 8><<<grid_x, 128, 0, stream>>>(out, w, x, n_tokens, cols, rows);
    } else if (n_tokens >= k_gemm_f32_min_tokens && cols % 32 == 0 && rows % 64 == 0) {
        gemm_f32_kernel<64, 64><<<dim3(rows / 64, blocks_for(n_tokens, 64)), 256, 0, stream>>>(out, w, x, n_tokens,
                                                                                            cols, rows);
    } else {
        gemv_f32_kernel<8, 1><<<dim3(grid_x, blocks_for(n_tokens, 8)), 128, 0, stream>>>(out, w, x, n_tokens,
                                                                                        cols, rows);
    }
    launched();
}

void repack_q8(void* dst, const void* src, int rows, int cols, Stream stream) {
    SEPPIA_CHECK(q8_packable(cols) && rows > 0, "mistral5::repack_q8: bad shape");
    const uint64_t groups = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols / 4);
    repack_q8_kernel<<<blocks_for(groups, 256), 256, 0, stream>>>(static_cast<char*>(dst),
                                                                  static_cast<const char*>(src), rows, cols,
                                                                  q8_row_bytes(cols));
    launched();
}

void gemv_q8_packed_segs(const OutSegs& segs, const void* w, const float* x, int n_tokens, int cols, int rows,
                         Stream stream) {
    SEPPIA_CHECK(n_tokens > 0 && n_tokens <= k_max_gemv_tokens && q8_packable(cols) && segs.count >= 1 &&
                     segs.count <= static_cast<unsigned>(k_max_out_segs) &&
                     segs.end[segs.count - 1] == static_cast<unsigned>(rows),
                 "mistral5::gemv_q8_packed: bad shape");
    const char* wp = static_cast<const char*>(w);
    const uint64_t stride = q8_row_bytes(cols);
    const unsigned grid = blocks_for(rows, 4);
    if (n_tokens == 1) {
        gemv_q8p_kernel<1><<<grid, 128, 0, stream>>>(segs, wp, x, n_tokens, cols, rows, stride);
    } else if (n_tokens == 2) {
        gemv_q8p_kernel<2><<<grid, 128, 0, stream>>>(segs, wp, x, n_tokens, cols, rows, stride);
    } else if (n_tokens <= 4) {
        gemv_q8p_kernel<4><<<grid, 128, 0, stream>>>(segs, wp, x, n_tokens, cols, rows, stride);
    } else {
        gemv_q8p_kernel<8><<<grid, 128, 0, stream>>>(segs, wp, x, n_tokens, cols, rows, stride);
    }
    launched();
}

void gemv_q8_packed(float* out, const void* w, const float* x, int n_tokens, int cols, int rows,
                    Stream stream) {
    OutSegs segs{};
    segs.out[0] = out;
    segs.end[0] = static_cast<unsigned>(rows);
    segs.count = 1;
    gemv_q8_packed_segs(segs, w, x, n_tokens, cols, rows, stream);
}

void experts_up(float* h, const float* latent, const int32_t* idx, const void* w_up, int n_tokens,
                int top_k, int latent_dim, int ff, float clamp_scale, Stream stream) {
    SEPPIA_CHECK(latent_dim % 32 == 0, "mistral5::experts_up: latent_dim must be a multiple of 32");
    const uint64_t row_stride = mxfp4_row_bytes(latent_dim);
    experts_up_kernel<<<dim3(blocks_for(ff, 8), n_tokens * top_k), 128, 0, stream>>>(
        h, latent, idx, static_cast<const char*>(w_up), n_tokens, top_k, latent_dim, ff, row_stride,
        row_stride * ff, clamp_scale);
    launched();
}

void experts_down(float* out, const float* h, const int32_t* idx, const float* wts,
                  const void* w_down, int n_tokens, int top_k, int ff, int latent_dim,
                  Stream stream) {
    SEPPIA_CHECK(ff % 32 == 0, "mistral5::experts_down: ff must be a multiple of 32");
    const uint64_t row_stride = mxfp4_row_bytes(ff);
    experts_down_kernel<<<dim3(blocks_for(latent_dim, 2), n_tokens), 128, 0, stream>>>(
        out, h, idx, wts, static_cast<const char*>(w_down), top_k, ff, latent_dim, row_stride,
        row_stride * latent_dim);
    launched();
}

void build_lists(int32_t* lists, int32_t* counts, const int32_t* idx, int n_tokens, int top_k,
                 int experts, Stream stream) {
    build_lists_kernel<<<experts, 32, 0, stream>>>(lists, counts, idx, n_tokens * top_k, n_tokens);
    launched();
}

void experts_mm(float* out, const float* x, const int32_t* lists, const int32_t* counts,
                const void* w, int n_tokens, int top_k, int experts, int cols, int rows, bool up,
                float clamp_scale, Stream stream) {
    SEPPIA_CHECK(cols % 128 == 0 && rows % 64 == 0, "mistral5::experts_mm: bad shape");
    const uint64_t stride = mxfp4_row_bytes(cols);
    const dim3 grid(rows / 64, experts, grouped_split(n_tokens));
    experts_mm_fma_kernel<<<grid, 128, 0, stream>>>(out, x, lists, counts, static_cast<const char*>(w),
                                                   n_tokens, top_k, cols, rows, stride, up, clamp_scale);
    launched();
}

bool experts_planes_supported(int latent_dim, int ff) {
    static const bool has_wmma = device_has_wmma();
    return has_wmma && latent_dim % k_planes_rows == 0 && ff % k_planes_rows == 0;
}

void experts_up_planes(__nv_bfloat16* h_planes, __nv_bfloat16* x_planes, const float* latent,
                       const int32_t* lists, const int32_t* counts, const void* w, int n_tokens, int top_k,
                       int experts, int latent_dim, int ff, float clamp_scale, Stream stream) {
    SEPPIA_CHECK(experts_planes_supported(latent_dim, ff), "mistral5::experts_up_planes: unsupported");
    const uint64_t x_plane = static_cast<uint64_t>(n_tokens) * latent_dim;
    split_planes_kernel<k_planes><<<static_cast<unsigned>((x_plane + 255u) / 256u), 256, 0, stream>>>(
        reinterpret_cast<__bf16*>(x_planes), latent, x_plane);
    experts_planes_kernel<k_planes, k_planes_chunks, k_planes_groups, true>
        <<<dim3(ff / k_planes_rows, experts, grouped_split(n_tokens)), 128, 0, stream>>>(
            h_planes, reinterpret_cast<const __bf16*>(x_planes), x_plane, lists, counts,
            static_cast<const char*>(w), n_tokens, top_k, latent_dim, ff, mxfp4_row_bytes(latent_dim),
            static_cast<uint64_t>(n_tokens) * top_k * ff, clamp_scale);
    launched();
}

void experts_down_planes(float* parts, const __nv_bfloat16* h_planes, const int32_t* lists,
                         const int32_t* counts, const void* w, int n_tokens, int top_k, int experts, int ff,
                         int latent_dim, Stream stream) {
    SEPPIA_CHECK(experts_planes_supported(latent_dim, ff), "mistral5::experts_down_planes: unsupported");
    experts_planes_kernel<k_planes, k_planes_chunks, k_planes_groups, false>
        <<<dim3(latent_dim / k_planes_rows, experts, grouped_split(n_tokens)), 128, 0, stream>>>(
            parts, reinterpret_cast<const __bf16*>(h_planes), static_cast<uint64_t>(n_tokens) * top_k * ff,
            lists, counts, static_cast<const char*>(w), n_tokens, top_k, ff, latent_dim, mxfp4_row_bytes(ff), 0,
            0.0f);
    launched();
}

void reduce_routes(float* out, const float* parts, const float* wts, int n_tokens, int top_k,
                   int dim, Stream stream) {
    reduce_routes_kernel<<<dim3(blocks_for(dim, 256), n_tokens), 256, 0, stream>>>(out, parts, wts,
                                                                                 top_k, dim);
    launched();
}

void dequant_q8(__nv_bfloat16* out, const void* w, std::size_t count, Stream stream) {
    dequant_q8_kernel<<<blocks_for(count, 256), 256, 0, stream>>>(out, static_cast<const char*>(w), count);
    launched();
}

void to_bf16(__nv_bfloat16* out, const float* x, std::size_t count, Stream stream) {
    to_bf16_kernel<<<blocks_for(count, 256), 256, 0, stream>>>(out, x, count);
    launched();
}

void add(float* x, const float* y, std::size_t count, Stream stream) {
    add_kernel<<<blocks_for(count, 256), 256, 0, stream>>>(x, y, count);
    launched();
}

void argmax(int32_t* out, const float* logits, int vocab, Stream stream) {
    argmax_kernel<<<1, 1024, 0, stream>>>(out, logits, vocab);
    launched();
}

}  // namespace seppia::models::mistral5::kern
