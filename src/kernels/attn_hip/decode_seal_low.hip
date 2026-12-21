#include "kernels/attn_hip/decode_seal.cuh"

namespace seppia::kernels::attn::detail {

void decode_seal_23(const SealDecodeParams& p, kv::Format fmt, int m, bool use_tree, bool use_l2,
                    const gpu::Facts& facts, bool use_pdl, Stream stream) {
#if defined(SEPPIA_HIP_ENABLE_TC)
    if (fmt == kv::Format::seal3) {
        dispatch_seal_decode_m<3, 3>(p, m, use_tree, use_l2, facts, use_pdl, stream);
    } else {
        dispatch_seal_decode_m<2, 2>(p, m, use_tree, use_l2, facts, use_pdl, stream);
    }
#else
    (void)p;
    (void)fmt;
    (void)m;
    (void)use_tree;
    (void)use_l2;
    (void)facts;
    (void)use_pdl;
    (void)stream;
    // HIP phase 2: TC off — the SealKV decode kernel has no software equivalent
    // (phase-4 rewrite); fail loudly instead of emitting zeros.
    SEPPIA_CHECK(false, "attn::decode_seal (seal3/2) requires tensor cores (HIP phase 2: TC off)");
#endif
}

}  // namespace seppia::kernels::attn::detail
