#include "core/hip/check.h"
#include "core/hip/uploader.h"
#include "core/check.h"
#include "core/checkpoint.h"
#include "core/log.h"
#include "core/math.h"
#include "models/mistral5/kernels/m5.h"
#include "models/mistral5/mistral5_internal.h"

#include <algorithm>
#include <string>
#include <vector>

namespace seppia::models::mistral5 {
namespace {

constexpr std::size_t k_align_bytes = 256;
constexpr std::size_t k_heap_chunk_bytes = std::size_t{1} << 30;
constexpr std::size_t k_upload_batch_bytes = std::size_t{2} << 30;

struct Pending {
    const checkpoint::TensorInfo* tensor = nullptr;
    void* dst = nullptr;
};

struct BfJob {
    const void* src = nullptr;
    __nv_bfloat16* dst = nullptr;
    std::size_t elems = 0;
};

class Loader {
  public:
    Loader(const checkpoint::Bundle& bundle, Weights& w, Stream stream)
        : bundle_(bundle), w_(w), stream_(stream) {}

    const checkpoint::TensorInfo& tensor(const std::string& name, weights::Storage storage,
                                         std::initializer_list<int64_t> shape) const {
        const checkpoint::TensorInfo& t = bundle_.require(name);
        SEPPIA_CHECK(t.storage == storage, "mistral5 load: unexpected storage for " + name);
        SEPPIA_CHECK(t.shape.size() == shape.size(), "mistral5 load: unexpected rank for " + name);
        std::size_t i = 0;
        for (const int64_t dim : shape) {
            SEPPIA_CHECK(t.shape[i++] == dim, "mistral5 load: unexpected shape for " + name);
        }
        return t;
    }

    void plan(const std::string& name, weights::Storage storage, std::initializer_list<int64_t> shape,
              bool with_bf16) {
        const checkpoint::TensorInfo& t = tensor(name, storage, shape);
        raw_bytes_ += math::align_up(t.bytes, k_align_bytes);
        if (with_bf16) {
            std::size_t elems = 1;
            for (const int64_t dim : shape) elems *= static_cast<std::size_t>(dim);
            bf16_bytes_ += math::align_up(elems * sizeof(__nv_bfloat16), k_align_bytes);
        }
    }

    std::size_t total_bytes() const noexcept { return raw_bytes_ + bf16_bytes_; }

    void* alloc(std::size_t bytes) { return w_.heap.alloc(bytes, k_align_bytes); }

    const void* raw(const std::string& name, void* at = nullptr) {
        const checkpoint::TensorInfo& t = bundle_.require(name);
        void* dst = at != nullptr ? at : w_.heap.alloc(t.bytes, k_align_bytes);
        pending_.push_back(Pending{&t, dst});
        pending_bytes_ += t.bytes;
        if (pending_bytes_ >= k_upload_batch_bytes) flush();
        return dst;
    }

    const float* f32(const std::string& name, int n) {
        tensor(name, weights::Storage::f32, {n});
        return static_cast<const float*>(raw(name));
    }

    Dense dense(const std::string& name, int cols, int rows, bool with_bf16, bool pack = true, void* at = nullptr) {
        tensor(name, weights::Storage::q8_0, {cols, rows});
        Dense d{raw(name, at), nullptr, rows, cols};
        if (pack && kern::q8_packable(cols)) {
            d.packed = true;
            pack_jobs_.push_back(d);
            pack_max_bytes_ = std::max(pack_max_bytes_, static_cast<std::size_t>(rows) * kern::q8_row_bytes(cols));
        }
        if (with_bf16) {
            const std::size_t elems = static_cast<std::size_t>(rows) * cols;
            auto* dst = static_cast<__nv_bfloat16*>(w_.heap.alloc(elems * sizeof(__nv_bfloat16), k_align_bytes));
            bf_jobs_.push_back(BfJob{d.q8, dst, elems});
            d.bf16 = dst;
        }
        return d;
    }

    void flush() {
        if (pending_.empty()) return;
        std::vector<hip::UploadSlice> slices;
        slices.reserve(pending_.size());
        for (const Pending& p : pending_) {
            const checkpoint::TensorInfo& t = *p.tensor;
            slices.push_back(hip::UploadSlice{t.mapped, t.file_offset, t.bytes, p.dst,
                                              t.mapped != nullptr ? nullptr : t.data});
        }
        uploader_.upload(slices, stream_);
        loaded_bytes_ += pending_bytes_;
        pending_.clear();
        pending_bytes_ = 0;
        log::progress("load", "done=" + std::to_string(loaded_bytes_ >> 20) +
                                  " total=" + std::to_string(raw_bytes_ >> 20) + " label=weights MiB");
    }

    void finish() {
        flush();
        for (const BfJob& j : bf_jobs_) kern::dequant_q8(j.dst, j.src, j.elems, stream_);
        if (!pack_jobs_.empty()) {
            hip::Arena tmp;
            tmp.resize(pack_max_bytes_);
            for (const Dense& d : pack_jobs_) {
                const std::size_t bytes = static_cast<std::size_t>(d.rows) * kern::q8_row_bytes(d.cols);
                kern::repack_q8(tmp.data(), d.q8, d.rows, d.cols, stream_);
                HIP_CHECK(hipMemcpyAsync(const_cast<void*>(d.q8), tmp.data(), bytes, hipMemcpyDeviceToDevice,
                                         stream_));
            }
            hip::sync_setup(stream_);
        }
        hip::sync_setup(stream_);
        uploader_.release_gpu();
    }

  private:
    const checkpoint::Bundle& bundle_;
    Weights& w_;
    Stream stream_;
    hip::Uploader uploader_;
    std::vector<Pending> pending_;
    std::vector<BfJob> bf_jobs_;
    std::vector<Dense> pack_jobs_;
    std::size_t pack_max_bytes_ = 0;
    std::size_t pending_bytes_ = 0;
    std::size_t loaded_bytes_ = 0;
    std::size_t raw_bytes_ = 0;
    std::size_t bf16_bytes_ = 0;
};

std::string blk(int i, std::string_view suffix) {
    return "blk." + std::to_string(i) + "." + std::string(suffix);
}

struct Names {
    std::string prefix;
    std::string at(std::string_view suffix) const { return prefix + std::string(suffix); }
};

void plan_attn(Loader& l, const Names& n, const Arch& a, bool bf16) {
    const int e = a.hidden;
    l.plan(n.at("attn_q.weight"), weights::Storage::q8_0, {e, a.q_dim()}, bf16);
    l.plan(n.at("attn_k.weight"), weights::Storage::q8_0, {e, a.kv_dim()}, bf16);
    l.plan(n.at("attn_v.weight"), weights::Storage::q8_0, {e, a.kv_dim()}, bf16);
    l.plan(n.at("attn_output.weight"), weights::Storage::q8_0, {a.q_dim(), e}, bf16);
    if (a.dsa_heads == 0) return;
    l.plan(n.at("idx_q_norm.weight"), weights::Storage::f32, {e}, false);
    l.plan(n.at("idx_q_norm.bias"), weights::Storage::f32, {e}, false);
    l.plan(n.at("idx_wq_b.weight"), weights::Storage::q8_0, {e, a.dsa_heads * a.dsa_dim}, bf16);
    l.plan(n.at("idx_wk.weight"), weights::Storage::q8_0, {e, a.dsa_dim}, bf16);
    l.plan(n.at("idx_k_norm.weight"), weights::Storage::f32, {a.dsa_dim}, false);
    l.plan(n.at("idx_k_norm.bias"), weights::Storage::f32, {a.dsa_dim}, false);
    l.plan(n.at("idx_weights.weight"), weights::Storage::q8_0, {e, a.dsa_heads}, bf16);
}

AttnWeights load_attn(Loader& l, const Names& n, const Arch& a, bool bf16) {
    const int e = a.hidden;
    AttnWeights w;
    w.q = l.dense(n.at("attn_q.weight"), e, a.q_dim(), bf16);
    w.k = l.dense(n.at("attn_k.weight"), e, a.kv_dim(), bf16);
    w.v = l.dense(n.at("attn_v.weight"), e, a.kv_dim(), bf16);
    w.o = l.dense(n.at("attn_output.weight"), a.q_dim(), e, bf16);
    if (a.dsa_heads == 0) return w;
    w.idx_q_norm = l.f32(n.at("idx_q_norm.weight"), e);
    w.idx_q_bias = l.f32(n.at("idx_q_norm.bias"), e);
    w.idx_q = l.dense(n.at("idx_wq_b.weight"), e, a.dsa_heads * a.dsa_dim, bf16);
    w.idx_k = l.dense(n.at("idx_wk.weight"), e, a.dsa_dim, bf16);
    w.idx_k_norm = l.f32(n.at("idx_k_norm.weight"), a.dsa_dim);
    w.idx_k_bias = l.f32(n.at("idx_k_norm.bias"), a.dsa_dim);
    w.idx_w = l.dense(n.at("idx_weights.weight"), e, a.dsa_heads, bf16);
    return w;
}

void plan_moe(Loader& l, const Names& n, const Arch& a, bool shortcut, bool bf16) {
    const int e = a.hidden;
    if (shortcut) l.plan(n.at("moe_sc_read.weight"), weights::Storage::f32, {a.wide}, false);
    l.plan(n.at("moe_sc_norm.weight"), weights::Storage::f32, {e}, false);
    l.plan(n.at("ffn_gate_inp.weight"), weights::Storage::f32, {e, a.experts}, false);
    l.plan(n.at("ffn_exp_probs_b"), weights::Storage::f32, {a.experts}, false);
    l.plan(n.at("moe_down_proj.weight"), weights::Storage::q8_0, {e, a.latent}, bf16);
    l.plan(n.at("moe_up_norm.weight"), weights::Storage::f32, {a.latent}, false);
    l.plan(n.at("moe_up_proj.weight"), weights::Storage::q8_0, {a.latent, e}, bf16);
    l.plan(n.at("ffn_up_shexp.weight"), weights::Storage::q8_0, {e, a.ff_expert}, bf16);
    l.plan(n.at("ffn_down_shexp.weight"), weights::Storage::q8_0, {a.ff_expert, e}, bf16);
    l.plan(n.at("ffn_up_exps.weight"), weights::Storage::mxfp4, {a.latent, a.ff_expert, a.experts}, false);
    l.plan(n.at("ffn_down_exps.weight"), weights::Storage::mxfp4, {a.ff_expert, a.latent, a.experts}, false);
}

MoeWeights load_moe(Loader& l, const Names& n, const Arch& a, bool shortcut, bool bf16) {
    const int e = a.hidden;
    MoeWeights w;
    if (shortcut) w.sc_read = l.f32(n.at("moe_sc_read.weight"), a.wide);
    w.sc_norm = l.f32(n.at("moe_sc_norm.weight"), e);
    l.tensor(n.at("ffn_gate_inp.weight"), weights::Storage::f32, {e, a.experts});
    w.gate = static_cast<const float*>(l.raw(n.at("ffn_gate_inp.weight")));
    w.gate_bias = l.f32(n.at("ffn_exp_probs_b"), a.experts);
    w.latent_down = l.dense(n.at("moe_down_proj.weight"), e, a.latent, bf16);
    w.up_norm = l.f32(n.at("moe_up_norm.weight"), a.latent);
    w.latent_up = l.dense(n.at("moe_up_proj.weight"), a.latent, e, bf16);
    w.shared_up = l.dense(n.at("ffn_up_shexp.weight"), e, a.ff_expert, bf16);
    w.shared_down = l.dense(n.at("ffn_down_shexp.weight"), a.ff_expert, e, bf16);
    w.up_experts = l.raw(n.at("ffn_up_exps.weight"));
    w.down_experts = l.raw(n.at("ffn_down_exps.weight"));
    return w;
}

void plan_gate(Loader& l, const Names& n, const Arch& a, std::string_view tag) {
    const std::string t(tag);
    l.plan(n.at(t + "_read.weight"), weights::Storage::f32, {a.wide}, false);
    l.plan(n.at(t + "_write.weight"), weights::Storage::f32, {a.wide}, false);
    l.plan(n.at(t + "_retain.weight"), weights::Storage::f32, {a.wide}, false);
    l.plan(n.at(t + "_norm.weight"), weights::Storage::f32, {a.hidden}, false);
}

WideGate load_gate(Loader& l, const Names& n, const Arch& a, std::string_view tag) {
    const std::string t(tag);
    return WideGate{l.f32(n.at(t + "_read.weight"), a.wide), l.f32(n.at(t + "_write.weight"), a.wide),
                    l.f32(n.at(t + "_retain.weight"), a.wide), l.f32(n.at(t + "_norm.weight"), a.hidden)};
}

void plan_gdp(Loader& l, const Names& n, const Arch& a) {
    const int e = a.hidden;
    l.plan(n.at("gdp_q.weight"), weights::Storage::q8_0, {e, a.gdp_q_dim()}, true);
    l.plan(n.at("gdp_k.weight"), weights::Storage::q8_0, {e, a.gdp_k_dim()}, true);
    l.plan(n.at("gdp_v.weight"), weights::Storage::q8_0, {e, a.gdp_v_in_dim()}, true);
    l.plan(n.at("gdp_decay.weight"), weights::Storage::q8_0, {e, a.gdp_heads}, true);
    l.plan(n.at("gdp_beta.weight"), weights::Storage::q8_0, {e, a.gdp_heads * a.gdp_householder}, true);
    l.plan(n.at("gdp_gate.weight"), weights::Storage::q8_0, {e, a.gdp_out_dim()}, true);
    l.plan(n.at("gdp_out.weight"), weights::Storage::q8_0, {a.gdp_out_dim(), e}, true);
    l.plan(n.at("gdp_q_conv.weight"), weights::Storage::f32, {a.gdp_conv, a.gdp_q_dim()}, false);
    l.plan(n.at("gdp_k_conv.weight"), weights::Storage::f32, {a.gdp_conv, a.gdp_k_dim()}, false);
    l.plan(n.at("gdp_v_conv.weight"), weights::Storage::f32, {a.gdp_conv, a.gdp_v_in_dim()}, false);
    l.plan(n.at("gdp_a_log.weight"), weights::Storage::f32, {a.gdp_heads}, false);
    l.plan(n.at("gdp_dt_bias.weight"), weights::Storage::f32, {a.gdp_heads}, false);
    l.plan(n.at("gdp_o_norm.weight"), weights::Storage::f32, {a.gdp_out_dim()}, false);
}

GdpWeights load_gdp(Loader& l, const Names& n, const Arch& a) {
    const int e = a.hidden;
    GdpWeights w;
    const int in_rows[] = {a.gdp_q_dim(), a.gdp_k_dim(), a.gdp_v_in_dim(), a.gdp_heads,
                           a.gdp_heads * a.gdp_householder, a.gdp_out_dim()};
    int total_rows = 0;
    for (const int r : in_rows) total_rows += r;
    const std::size_t row_bytes = kern::q8_row_bytes(e);
    auto* in = static_cast<char*>(l.alloc(static_cast<std::size_t>(total_rows) * row_bytes));
    std::size_t at = 0;
    auto next = [&](const char* name, int rows) {
        Dense d = l.dense(n.at(name), e, rows, true, true, in + at);
        at += static_cast<std::size_t>(rows) * row_bytes;
        return d;
    };
    w.q = next("gdp_q.weight", in_rows[0]);
    w.k = next("gdp_k.weight", in_rows[1]);
    w.v = next("gdp_v.weight", in_rows[2]);
    w.decay = next("gdp_decay.weight", in_rows[3]);
    w.beta = next("gdp_beta.weight", in_rows[4]);
    w.gate = next("gdp_gate.weight", in_rows[5]);
    w.in = Dense{in, nullptr, total_rows, e, w.q.packed};
    w.out = l.dense(n.at("gdp_out.weight"), a.gdp_out_dim(), e, true);
    l.tensor(n.at("gdp_q_conv.weight"), weights::Storage::f32, {a.gdp_conv, a.gdp_q_dim()});
    w.q_conv = static_cast<const float*>(l.raw(n.at("gdp_q_conv.weight")));
    l.tensor(n.at("gdp_k_conv.weight"), weights::Storage::f32, {a.gdp_conv, a.gdp_k_dim()});
    w.k_conv = static_cast<const float*>(l.raw(n.at("gdp_k_conv.weight")));
    l.tensor(n.at("gdp_v_conv.weight"), weights::Storage::f32, {a.gdp_conv, a.gdp_v_in_dim()});
    w.v_conv = static_cast<const float*>(l.raw(n.at("gdp_v_conv.weight")));
    w.a_log = l.f32(n.at("gdp_a_log.weight"), a.gdp_heads);
    w.dt_bias = l.f32(n.at("gdp_dt_bias.weight"), a.gdp_heads);
    w.o_norm = l.f32(n.at("gdp_o_norm.weight"), a.gdp_out_dim());
    return w;
}

void plan_block(Loader& l, const Arch& a, int i) {
    const Names n{blk(i, "")};
    const Block& b = a.block[static_cast<std::size_t>(i)];
    if (b.mixer != Mixer::none) {
        plan_gate(l, n, a, "attn");
        if (b.mixer == Mixer::gdp) plan_gdp(l, n, a);
        else plan_attn(l, n, a, true);
    }
    if (b.ffn == Ffn::none) return;
    plan_gate(l, n, a, "ffn");
    if (b.ffn == Ffn::dense) {
        l.plan(n.at("ffn_up.weight"), weights::Storage::q8_0, {a.hidden, a.ff_dense}, true);
        l.plan(n.at("ffn_down.weight"), weights::Storage::q8_0, {a.ff_dense, a.hidden}, true);
    } else {
        plan_moe(l, n, a, true, true);
    }
}

BlockWeights load_block(Loader& l, const Arch& a, int i) {
    const Names n{blk(i, "")};
    const Block& b = a.block[static_cast<std::size_t>(i)];
    BlockWeights w;
    if (b.mixer != Mixer::none) {
        w.mixer_gate = load_gate(l, n, a, "attn");
        if (b.mixer == Mixer::gdp) w.gdp = load_gdp(l, n, a);
        else w.attn = load_attn(l, n, a, true);
    }
    if (b.ffn == Ffn::none) return w;
    w.ffn_gate = load_gate(l, n, a, "ffn");
    if (b.ffn == Ffn::dense) {
        w.ffn_up = l.dense(n.at("ffn_up.weight"), a.hidden, a.ff_dense, true);
        w.ffn_down = l.dense(n.at("ffn_down.weight"), a.ff_dense, a.hidden, true);
    } else {
        w.moe = load_moe(l, n, a, true, true);
    }
    return w;
}

void plan_mtp(Loader& l, const Arch& a) {
    const Names n{"mtp."};
    const int e = a.hidden;
    for (const char* norm : {"enorm.weight", "hnorm.weight", "shared_head_norm.weight", "attn_norm.weight",
                             "ffn_norm.weight"}) {
        l.plan(n.at(norm), weights::Storage::f32, {e}, false);
    }
    l.plan(n.at("eh_proj.weight"), weights::Storage::q8_0, {2 * e, e}, true);
    plan_attn(l, n, a, true);
    plan_moe(l, n, a, false, false);
}

MtpWeights load_mtp(Loader& l, const Arch& a) {
    const Names n{"mtp."};
    const int e = a.hidden;
    MtpWeights w;
    w.present = true;
    w.enorm = l.f32(n.at("enorm.weight"), e);
    w.hnorm = l.f32(n.at("hnorm.weight"), e);
    w.head_norm = l.f32(n.at("shared_head_norm.weight"), e);
    w.attn_norm = l.f32(n.at("attn_norm.weight"), e);
    w.ffn_norm = l.f32(n.at("ffn_norm.weight"), e);
    w.eh_proj = l.dense(n.at("eh_proj.weight"), 2 * e, e, true);
    w.attn = load_attn(l, n, a, true);
    w.moe = load_moe(l, n, a, false, false);
    return w;
}

uint64_t model_hash(const checkpoint::Bundle& bundle) {
    uint64_t h = math::fnv1a64("seppia.mistral5.v1");
    for (const std::string_view name : bundle.names()) {
        const checkpoint::TensorInfo& t = bundle.require(name);
        h = math::hash_combine(h, math::fnv1a64(name));
        h = math::hash_combine(h, t.bytes);
        h = math::hash_combine(h, t.file_offset);
    }
    return h;
}

}  // namespace

std::unique_ptr<Weights> load_weights(const RuntimeConfig& cfg, const Arch& arch, Stream stream) {
    const checkpoint::Bundle bundle(cfg.model_path);
    auto w = std::make_unique<Weights>();
    Loader l(bundle, *w, stream);
    const int e = arch.hidden;
    l.plan("token_embd.weight", weights::Storage::q8_0, {e, arch.vocab}, false);
    l.plan("output.weight", weights::Storage::q8_0, {e, arch.vocab}, false);
    l.plan("output_wide_read.weight", weights::Storage::f32, {arch.wide}, false);
    l.plan("output_norm.weight", weights::Storage::f32, {e}, false);
    for (int i = 0; i < arch.blocks; ++i) plan_block(l, arch, i);
    const bool has_mtp = arch.mtp_layers > 0 && bundle.contains("mtp.eh_proj.weight");
    if (has_mtp) plan_mtp(l, arch);

    w->heap.grow(l.total_bytes() + k_heap_chunk_bytes, k_heap_chunk_bytes);
    w->embed_q8 = l.raw("token_embd.weight");
    w->head = l.dense("output.weight", e, arch.vocab, false, false);
    w->head_read = l.f32("output_wide_read.weight", arch.wide);
    w->head_norm = l.f32("output_norm.weight", e);
    w->blocks.reserve(static_cast<std::size_t>(arch.blocks));
    for (int i = 0; i < arch.blocks; ++i) w->blocks.push_back(load_block(l, arch, i));
    if (has_mtp) w->mtp = load_mtp(l, arch);
    l.finish();
    w->heap.trim();
    w->hash = model_hash(bundle);
    w->resident_bytes = w->heap.mapped_bytes();
    return w;
}

}  // namespace seppia::models::mistral5
