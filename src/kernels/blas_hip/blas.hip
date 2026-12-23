// HIP mirror of src/kernels/blas/blas.cpp (cuBLASLt -> hipBLASLt), phase P1.3.
// Public API, heuristic cache and control flow mirror the CUDA original. Parts with no
// hipBLASLt equivalent are marked TODO(verify) below: pinned-algo config (no
// hipblasLtMatmulAlgoInit/AlgoConfig*/AlgoCheck), fp8 fast-accum attribute, reduction-scheme
// preference and the fp8 tile scan. API names verified 2026-12-09 against ROCm/hipBLASLt,
// ROCm/hipBLAS-common and ROCm/hip develop-branch headers (target: hipBLASLt 1.4, ROCm 7.16).
#include "kernels/blas_hip/blas.h"

#include "core/check.h"
#include "core/hip/stream.h"
#include "core/perf.h"

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace seppia::kernels::blas {
namespace {

inline constexpr std::size_t k_max_cached_algos = 1024;
inline constexpr int k_tune_candidates = 16;
inline constexpr int k_tune_reps = 2;
inline constexpr float k_tune_keep_rank_ratio = 1.15f;
inline constexpr int k_tune_min_m = 65;
inline constexpr double k_tune_min_flops = 1e9;
inline constexpr int k_pinned_min_k = 1024;

void check(hipblasStatus_t status, const char* what) {
    if (status != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("hipBLASLt ") + what + " failed with status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

hipblasLtHandle_t handle() {
    struct SharedHandle {
        hipblasLtHandle_t value = nullptr;
        SharedHandle() { check(hipblasLtCreate(&value), "hipblasLtCreate"); }
        ~SharedHandle() {
            if (value != nullptr) hipblasLtDestroy(value);
        }
    };
    static const SharedHandle shared;
    return shared.value;
}

struct Gemm {
    const void* w = nullptr;
    const void* x = nullptr;
    void* y = nullptr;
    int m = 0;
    int n = 0;
    int k = 0;
    hipDataType ab_type = HIP_R_16BF;
    hipDataType cd_type = HIP_R_16BF;
    hipblasComputeType_t compute = HIPBLAS_COMPUTE_32F;
    int64_t ldw = 0;
    int64_t ldx = 0;
    int64_t ldy = 0;
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0;
    bool fast_accum = false;
    gpu::PrefillGemmPath gemm_path = gpu::PrefillGemmPath::heuristic;
    int sms = 0;
};

int64_t tile_grid_count(int m, int n, int tm, int tn) noexcept {
    return static_cast<int64_t>((m + tm - 1) / tm) * static_cast<int64_t>((n + tn - 1) / tn);
}

bool qualifies_for_pinned(const Gemm& g) noexcept {
    if (g.gemm_path != gpu::PrefillGemmPath::pinned_algo || g.k < k_pinned_min_k) return false;
    if (g.ab_type == HIP_R_8F_E4M3) return g.m >= 128 && g.n >= 256;
    if (g.ab_type == HIP_R_16BF && g.cd_type != HIP_R_16BF) return false;
    return g.sms <= 0 || tile_grid_count(g.m, g.n, 128, 128) > static_cast<int64_t>(g.sms / 2);
}

struct Descs {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t w = nullptr;
    hipblasLtMatrixLayout_t x = nullptr;
    hipblasLtMatrixLayout_t y = nullptr;
    hipblasLtMatmulPreference_t pref = nullptr;

    Descs() = default;
    Descs(const Descs&) = delete;
    Descs& operator=(const Descs&) = delete;

    Descs(Descs&& o) noexcept
        : op(std::exchange(o.op, nullptr)),
          w(std::exchange(o.w, nullptr)),
          x(std::exchange(o.x, nullptr)),
          y(std::exchange(o.y, nullptr)),
          pref(std::exchange(o.pref, nullptr)) {}

    Descs& operator=(Descs&& o) noexcept {
        if (this != &o) {
            reset();
            op = std::exchange(o.op, nullptr);
            w = std::exchange(o.w, nullptr);
            x = std::exchange(o.x, nullptr);
            y = std::exchange(o.y, nullptr);
            pref = std::exchange(o.pref, nullptr);
        }
        return *this;
    }

    void reset() noexcept {
        if (pref != nullptr) hipblasLtMatmulPreferenceDestroy(pref);
        if (y != nullptr) hipblasLtMatrixLayoutDestroy(y);
        if (x != nullptr) hipblasLtMatrixLayoutDestroy(x);
        if (w != nullptr) hipblasLtMatrixLayoutDestroy(w);
        if (op != nullptr) hipblasLtMatmulDescDestroy(op);
        pref = nullptr;
        y = nullptr;
        x = nullptr;
        w = nullptr;
        op = nullptr;
    }

    ~Descs() { reset(); }
};

struct AlgoKey {
    int device = 0;
    int m = 0;
    int n = 0;
    int k = 0;
    int64_t ldw = 0;
    int64_t ldx = 0;
    int64_t ldy = 0;
    int ab_type = 0;
    int cd_type = 0;
    int compute = 0;
    std::size_t workspace_bytes = 0;
    bool fast_accum = false;
    bool want_pinned = false;

    bool operator==(const AlgoKey&) const = default;
};

struct AlgoKeyHash {
    std::size_t operator()(const AlgoKey& a) const noexcept {
        std::size_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
        mix(static_cast<uint64_t>(a.device));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(a.m)) |
            (static_cast<uint64_t>(static_cast<uint32_t>(a.n)) << 32));
        mix(static_cast<uint64_t>(a.k));
        mix(static_cast<uint64_t>(a.ldw));
        mix(static_cast<uint64_t>(a.ldx));
        mix(static_cast<uint64_t>(a.ldy));
        mix((static_cast<uint64_t>(a.ab_type) << 16) | (static_cast<uint64_t>(a.cd_type) << 8) |
            static_cast<uint64_t>(a.compute));
        mix((static_cast<uint64_t>(a.fast_accum) << 1) | static_cast<uint64_t>(a.want_pinned));
        mix(static_cast<uint64_t>(a.workspace_bytes));
        return h;
    }
};

struct CachedAlgo {
    bool found = false;
    bool used_pinned = false;
    hipblasLtMatmulAlgo_t algo{};
    Descs descs{};
};

void build_descs(const Gemm& g, Descs& d, int64_t ldw, int64_t ldx, int64_t ldy) {
    const hipDataType scale_type = g.compute == HIPBLAS_COMPUTE_32I ? HIP_R_32I : HIP_R_32F;
    check(hipblasLtMatmulDescCreate(&d.op, g.compute, scale_type), "hipblasLtMatmulDescCreate");
    const hipblasOperation_t op_w = HIPBLAS_OP_T;
    const hipblasOperation_t op_x = HIPBLAS_OP_N;
    check(hipblasLtMatmulDescSetAttribute(d.op, HIPBLASLT_MATMUL_DESC_TRANSA, &op_w, sizeof(op_w)),
          "TRANSA");
    check(hipblasLtMatmulDescSetAttribute(d.op, HIPBLASLT_MATMUL_DESC_TRANSB, &op_x, sizeof(op_x)),
          "TRANSB");
    // TODO(verify): the CUDA original sets CUBLASLT_MATMUL_DESC_FAST_ACCUM for fp8 inputs;
    // hipBLASLt has no HIPBLASLT_MATMUL_DESC_FAST_ACCUM attribute (verified in develop
    // headers). gfx1100 has no hardware fp8 anyway; the future software fp8 path must not
    // rely on this attribute.
    check(hipblasLtMatrixLayoutCreate(&d.w, g.ab_type, g.k, g.n, ldw), "MatrixLayoutW");
    check(hipblasLtMatrixLayoutCreate(&d.x, g.ab_type, g.k, g.m, ldx), "MatrixLayoutX");
    check(hipblasLtMatrixLayoutCreate(&d.y, g.cd_type, g.n, g.m, ldy), "MatrixLayoutY");
}

struct TuneArgs {
    const Gemm* g = nullptr;
    Stream stream = nullptr;
    int* bucket_index = nullptr;
};

int m_bucket(int m) noexcept {
    int b = 16;
    while (b < m) b <<= 1;
    return b;
}

CachedAlgo select_algo(Descs& d, std::size_t ws_bytes, bool want_pinned, const TuneArgs& tune) {
    CachedAlgo entry{};
    if (want_pinned) {
        // TODO(verify): pinned-algo selection has no hipBLASLt equivalent. Verified against
        // ROCm/hipBLASLt develop headers: no hipblasLtMatmulAlgoInit, no
        // hipblasLtMatmulAlgoConfigSetAttribute/GetAttribute, no hipblasLtMatmulAlgoCheck,
        // and no HIPBLASLT_ALGO_CONFIG_TILE_ID/STAGES_ID/SPLITK_NUM/REDUCTION_SCHEME enums
        // (cuBLASLt CUBLASLT_ALGO_CONFIG_*, CUBLASLT_MATMUL_TILE_*, CUBLASLT_MATMUL_STAGES_*
        // have no mapping). Fall back to the heuristic algorithm.
        perf::state().prefill_gemm_pin.hit(false, "hipblaslt_no_algo_config");
    }

    check(hipblasLtMatmulPreferenceCreate(&d.pref), "hipblasLtMatmulPreferenceCreate");
    if (ws_bytes > 0) {
        check(hipblasLtMatmulPreferenceSetAttribute(
                  d.pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)),
              "PREF_WORKSPACE");
    }
    // TODO(verify): the CUDA original sets CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK
    // (COMPUTE_TYPE) for bf16 here; hipBLASLt has no reduction-scheme preference
    // (only SEARCH_MODE and MAX_WORKSPACE_BYTES), so split-k reduction behaviour is
    // left to the hipBLASLt heuristic.

    hipblasLtMatmulHeuristicResult_t picks[k_tune_candidates]{};
    int found = 0;
    const hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(handle(), d.op, d.w, d.x, d.y, d.y, d.pref,
                                                              k_tune_candidates, picks, &found);
    entry.found = (st == HIPBLAS_STATUS_SUCCESS && found > 0);
    if (!entry.found) return entry;
    entry.algo = picks[0].algo;
    if (found == 1 || tune.g == nullptr || tune.g->m < k_tune_min_m) return entry;
    if (2.0 * tune.g->m * tune.g->n * tune.g->k < k_tune_min_flops) return entry;
    if (tune.bucket_index != nullptr && *tune.bucket_index >= 0) {
        for (int i = 0; i < found; ++i) {
            if (hipblaslt_ext::getIndexFromAlgo(picks[i].algo) == *tune.bucket_index) {
                entry.algo = picks[i].algo;
                return entry;
            }
        }
    }

    const Gemm& g = *tune.g;
    const auto hs = reinterpret_cast<hipStream_t>(tune.stream);
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    HIP_CHECK(hipStreamIsCapturing(hs, &capture));
    if (capture != hipStreamCaptureStatusNone) return entry;
    const bool is_i32 = (g.compute == HIPBLAS_COMPUTE_32I);
    const float alpha_f = 1.0f;
    const float beta_f = 0.0f;
    const int32_t alpha_i = 1;
    const int32_t beta_i = 0;
    const void* alpha_ptr = is_i32 ? static_cast<const void*>(&alpha_i) : &alpha_f;
    const void* beta_ptr = is_i32 ? static_cast<const void*>(&beta_i) : &beta_f;
    auto launch = [&](const hipblasLtMatmulAlgo_t& algo) {
        return hipblasLtMatmul(handle(), d.op, alpha_ptr, g.w, d.w, g.x, d.x, beta_ptr, g.y, d.y, g.y, d.y, &algo,
                               g.workspace, ws_bytes, hs);
    };
    hip::Event t0 = hip::Event::create(hipEventDefault);
    hip::Event t1 = hip::Event::create(hipEventDefault);
    float best_ms = 0.0f;
    float times[k_tune_candidates]{};
    bool ok[k_tune_candidates]{};
    for (int i = 0; i < found; ++i) {
        if (launch(picks[i].algo) != HIPBLAS_STATUS_SUCCESS) continue;
        t0.record(hs);
        bool all = true;
        for (int r = 0; r < k_tune_reps && all; ++r) all = launch(picks[i].algo) == HIPBLAS_STATUS_SUCCESS;
        t1.record(hs);
        hip::sync_setup(t1);
        if (!all) continue;
        HIP_CHECK(hipEventElapsedTime(&times[i], t0.get(), t1.get()));
        ok[i] = true;
        if (best_ms == 0.0f || times[i] < best_ms) best_ms = times[i];
    }
    for (int i = 0; i < found; ++i) {
        if (ok[i] && times[i] <= best_ms * k_tune_keep_rank_ratio) {
            entry.algo = picks[i].algo;
            if (tune.bucket_index != nullptr) *tune.bucket_index = hipblaslt_ext::getIndexFromAlgo(picks[i].algo);
            break;
        }
    }
    return entry;
}

bool run_gemm(const Gemm& g, Stream stream) {
    if (g.m == 0 || g.n == 0 || g.k == 0) return true;
    SEPPIA_CHECK(g.m >= 0 && g.n >= 0 && g.k >= 0, "blas::run_gemm: negative dims");
    SEPPIA_CHECK(g.w != nullptr && g.x != nullptr && g.y != nullptr,
                 "blas::run_gemm: null matrix pointer");

    const int64_t ldw = g.ldw > 0 ? g.ldw : g.k;
    const int64_t ldx = g.ldx > 0 ? g.ldx : g.k;
    const int64_t ldy = g.ldy > 0 ? g.ldy : g.n;

    int device = 0;
    const hipError_t dev_status = hipGetDevice(&device);
    SEPPIA_CHECK(dev_status == hipSuccess, "hipGetDevice");
    const std::size_t ws_bytes = g.workspace != nullptr ? g.workspace_bytes : 0;
    const bool want_pinned = qualifies_for_pinned(g);
    const AlgoKey key{device,
                      g.m,
                      g.n,
                      g.k,
                      ldw,
                      ldx,
                      ldy,
                      static_cast<int>(g.ab_type),
                      static_cast<int>(g.cd_type),
                      static_cast<int>(g.compute),
                      ws_bytes,
                      g.fast_accum,
                      want_pinned};

    thread_local std::unordered_map<AlgoKey, CachedAlgo, AlgoKeyHash> algo_cache;
    thread_local std::unordered_map<AlgoKey, int, AlgoKeyHash> bucket_choice;
    auto it = algo_cache.find(key);
    if (it == algo_cache.end()) {
        Descs built;
        build_descs(g, built, ldw, ldx, ldy);
        AlgoKey bucket_key = key;
        bucket_key.m = m_bucket(g.m);
        int& bucket_index = bucket_choice.try_emplace(bucket_key, -1).first->second;
        CachedAlgo entry = select_algo(built, ws_bytes, want_pinned, TuneArgs{&g, stream, &bucket_index});
        if (entry.found) {
            if (built.pref != nullptr) {
                hipblasLtMatmulPreferenceDestroy(built.pref);
                built.pref = nullptr;
            }
            entry.descs = std::move(built);
        }
        if (algo_cache.size() >= k_max_cached_algos) algo_cache.clear();
        it = algo_cache.emplace(key, std::move(entry)).first;
    }

    const CachedAlgo& entry = it->second;
    if (!entry.found) return false;
    if (want_pinned && entry.used_pinned) perf::state().prefill_gemm_pin.hit(true);

    const float alpha_f = 1.0f;
    const float beta_f = 0.0f;
    const int32_t alpha_i = 1;
    const int32_t beta_i = 0;
    const bool is_i32 = (g.compute == HIPBLAS_COMPUTE_32I);
    const void* alpha_ptr = is_i32 ? static_cast<const void*>(&alpha_i) : &alpha_f;
    const void* beta_ptr = is_i32 ? static_cast<const void*>(&beta_i) : &beta_f;

    check(hipblasLtMatmul(handle(), entry.descs.op, alpha_ptr, g.w, entry.descs.w, g.x,
                          entry.descs.x, beta_ptr, g.y, entry.descs.y, g.y, entry.descs.y,
                          &entry.algo, g.workspace, ws_bytes, reinterpret_cast<hipStream_t>(stream)),
          "hipblasLtMatmul");
    return true;
}

}  // namespace

void bf16_gemm(const void* x, int ldx, const void* w, int ldw, void* y, int ldy, bool y_f32,
               int m, int n, int k, void* workspace, std::size_t workspace_bytes, Stream stream,
               gpu::PrefillGemmPath path, int sms) {
    if (!run_gemm(Gemm{.w = w,
                       .x = x,
                       .y = y,
                       .m = m,
                       .n = n,
                       .k = k,
                       .ab_type = HIP_R_16BF,
                       .cd_type = y_f32 ? HIP_R_32F : HIP_R_16BF,
                       .compute = HIPBLAS_COMPUTE_32F,
                       .ldw = ldw,
                       .ldx = ldx,
                       .ldy = ldy,
                       .workspace = workspace,
                       .workspace_bytes = workspace_bytes,
                       .gemm_path = path,
                       .sms = sms},
                  stream)) {
        throw std::runtime_error("blas::bf16_gemm: hipBLASLt has no algorithm for " +
                                 std::to_string(m) + " x " + std::to_string(n) + " x " +
                                 std::to_string(k));
    }
}

bool fp8_gemm(const void* x_fp8, int ldx, const void* w_fp8, int ldw, void* y, int ldy, bool y_f32,
              int m, int n, int k, bool fast_accum, void* workspace, std::size_t workspace_bytes,
              Stream stream, gpu::PrefillGemmPath path, int sms) {
    // TODO(verify): gfx1100 (RDNA3) has no hardware fp8; hipBLASLt on RDNA3 is expected to
    // return no algorithm or HIPBLAS_STATUS_NOT_SUPPORTED for HIP_R_8F_E4M3 inputs. A
    // software path (dequant fp8 -> bf16, then bf16_gemm) is required and is NOT
    // implemented in this phase.
    return run_gemm(Gemm{.w = w_fp8,
                         .x = x_fp8,
                         .y = y,
                         .m = m,
                         .n = n,
                         .k = k,
                         .ab_type = HIP_R_8F_E4M3,
                         .cd_type = y_f32 ? HIP_R_32F : HIP_R_16BF,
                         .compute = HIPBLAS_COMPUTE_32F,
                         .ldw = ldw,
                         .ldx = ldx,
                         .ldy = ldy,
                         .workspace = workspace,
                         .workspace_bytes = workspace_bytes,
                         .fast_accum = fast_accum,
                         .gemm_path = path,
                         .sms = sms},
                    stream);
}

bool int8_gemm(const void* x_i8, int ldx, const void* w_i8, int ldw, int32_t* y_i32, int ldy,
               int m, int n, int k, void* workspace, std::size_t workspace_bytes, Stream stream,
               gpu::PrefillGemmPath path, int sms) {
    return run_gemm(Gemm{.w = w_i8,
                         .x = x_i8,
                         .y = y_i32,
                         .m = m,
                         .n = n,
                         .k = k,
                         .ab_type = HIP_R_8I,
                         .cd_type = HIP_R_32I,
                         .compute = HIPBLAS_COMPUTE_32I,
                         .ldw = ldw,
                         .ldx = ldx,
                         .ldy = ldy,
                         .workspace = workspace,
                         .workspace_bytes = workspace_bytes,
                         .gemm_path = path,
                         .sms = sms},
                    stream);
}

void prewarm(int device_id, Stream stream) {
    (void)device_id;
    (void)stream;
}

bool supports_mxfp8_gemm(int device_id) noexcept {
    (void)device_id;
    return false;
}

bool mxfp8_gemm(const void* x_fp8, const void* x_scales_swz, int ldx, const void* w_fp8,
                const void* w_scales_swz, int ldw, void* y_bf16, int ldy, int m, int n, int k,
                void* workspace, std::size_t workspace_bytes, Stream stream) {
    (void)x_fp8; (void)x_scales_swz; (void)ldx; (void)w_fp8; (void)w_scales_swz; (void)ldw;
    (void)y_bf16; (void)ldy; (void)m; (void)n; (void)k; (void)workspace; (void)workspace_bytes;
    (void)stream;
    return false;
}

bool supports_nvfp4_gemm(int device_id) noexcept {
    (void)device_id;
    return false;
}

bool nvfp4_gemm(const void* x_fp4, const void* x_scales_swz, int ldx, const void* w_fp4,
                const void* w_scales_swz, int ldw, void* y_bf16, int ldy, int m, int n, int k,
                float alpha_scale, void* workspace, std::size_t workspace_bytes, Stream stream) {
    (void)x_fp4; (void)x_scales_swz; (void)ldx; (void)w_fp4; (void)w_scales_swz; (void)ldw;
    (void)y_bf16; (void)ldy; (void)m; (void)n; (void)k; (void)alpha_scale; (void)workspace;
    (void)workspace_bytes; (void)stream;
    return false;
}

}  // namespace seppia::kernels::blas