#include "kernels/attn_hip/decode_seal.cuh"

namespace seppia::kernels::attn::detail {

void decode_seal_4(const SealDecodeParams& p, kv::Format fmt, int m, bool use_tree, bool use_l2,
                   const gpu::Facts& facts, bool use_pdl, Stream stream) {
#if defined(SEPPIA_HIP_ENABLE_TC)
    if (fmt == kv::Format::seal4) {
        dispatch_seal_decode_m<4, 4>(p, m, use_tree, use_l2, facts, use_pdl, stream);
    } else {
        dispatch_seal_decode_m<4, 2>(p, m, use_tree, use_l2, facts, use_pdl, stream);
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
    SEPPIA_CHECK(false, "attn::decode_seal (seal4) requires tensor cores (HIP phase 2: TC off)");
#endif
}

void decode_seal(const Decode& args, const gpu::Facts& facts, const gpu::Paths& paths,
                 Stream stream) {
    SEPPIA_CHECK((args.tree_mask == nullptr) == (args.pos_delta == nullptr),
                 "attn::decode_seal: tree_mask and pos_delta must both be null or both non-null");
    const bool use_tree = (args.tree_mask != nullptr);
    const bool use_pdl = (paths.pdl == gpu::PdlMode::on) && facts.has_pdl;
    const bool use_l2 = (paths.l2_hints == gpu::L2HintMode::evict_first) && facts.has_l2_evict_first;

    SealDecodeParams p{};
    fill_decode_base(p, args, true, 0, false);
    p.aux_cache = args.aux_cache;
    p.k_sink = static_cast<uint16_t*>(args.k_sink);
    p.v_sink = static_cast<uint16_t*>(args.v_sink);
    p.k_win = static_cast<uint16_t*>(args.k_win);
    p.v_win = static_cast<uint16_t*>(args.v_win);
    p.tree_mask = args.tree_mask;
    p.pos_delta = args.pos_delta;

    if (args.format == kv::Format::seal4 || args.format == kv::Format::seal42) {
        decode_seal_4(p, args.format, args.m, use_tree, use_l2, facts, use_pdl, stream);
    } else {
        decode_seal_23(p, args.format, args.m, use_tree, use_l2, facts, use_pdl, stream);
    }
}

}  // namespace seppia::kernels::attn::detail
