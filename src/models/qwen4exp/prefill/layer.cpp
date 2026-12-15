#include "run.hpp"
#include "tap.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/moe_v70.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

// (Lapilli, V100) the normalized rows of a half, read by its down and injection products, leave their kernel as the FP16
// image those products compute on: the same bits, without a copy of T x 10240 values before each.  D x LR values hold the
// largest of the half's weights, so the image made for them stays until both have run.
static bool xn_as_f16(Gemm& gemm) { return gemm.takes_f16_rows(D * LR); }

bool Prefill::Run::Chunk::to_routing(int64_t l) {
    core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
    if (owner.on_layer && LB == 0 && owner.next_ == nullptr && (!laned || m.lane == 0)) owner.on_layer(l, g.n_layers, T, p0);
    core::progress_at("reading the prompt (batched): layer", l, p0);   // a stall names layer and chunk
    const core::LayerView v(*m.wt, l);
    if (l == std::max<int64_t>(LB, 1) && !ple_land()) return false;   // the PLE rows, read from layer 1 on
    if (l == 1 && LB == 0 && ple_on) copy_ahead(1);
    // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
    if (!ple_layer(l)) return false;
    if (!read_half(l, 0, v)) return false;
    if (!(core::is_qsa_layer(g, l) ? qsa(v) : gdn(v))) return false;
    return write_half(l, 0) && read_half(l, 1, v) && moe_route(l, v);
}

bool Prefill::Run::Chunk::from_routing(int64_t l) {
    const core::LayerView v(*m.wt, l);
    if (!moe(l, v) || !copy_ahead_lanes(l + 1) || !write_half(l, 1)) return false;
    if (basalt::kernels::cvec().covers(l))   // --control-vector-scaled
        basalt::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
    const int slot = owner.df_taps_ != nullptr ? last_layer_tap_slot(l, g.n_layers, owner.df_layers_) : -1;
    return slot < 0 || tap_last(slot);
}

// ---- (Lapilli) the block drafter's tap of the model's last layer: no layer after it reads its rows (read_half takes the other taps), so
// the mix the final norm reads, by the output_hc matrices, over the chunk's last rows
bool Prefill::Run::Chunk::tap_last(int slot) {
    const TapRows tr = tap_rows();
    if (tr.n <= 0) return true;
    const core::WeightRef *wn = m.wt->find("output_hc_norm.weight"), *wd = m.wt->find("output_hc_down.weight"), *wu = m.wt->find("output_hc_up.weight");
    if (!wn || !wn->data || !wd || !wu || !wu->data || wu->ne1 != D || wu->ne0 != LR) {
        err = "prefill: the drafter's tap of the last layer needs the output_hc matrices on this card";
        return false;
    }
    if (wu->kind != core::WeightKind::Bf16InF32) {   // (the relecture of 15/12) an 8-bit output_hc: say so, and what still drafts
        err = "prefill: the block drafter's tap of the last layer reads output_hc_up in BF16, and this pack holds it in an 8-bit form: "
              "use --drafter mtp";
        return false;
    }
    const float* const R = m.R + (T - tr.n) * D;
    const bool f16 = xn_as_f16(m.gemm);
    gr_norm_rs(R, (const float*) wn->data, EPS, m.grs, m.xn16, tr.n, m.cs, nullptr, f16);
    if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, tr.n, "output_hc_down.weight", err, 0, f16)) return false;
    const bool img = mix_as_f16(m.gemm, tr.n);
    gr_silu(m.lo, m.lo16, tr.n, m.cs, nullptr, img);
    up_mix(m.gemm, (const uint16_t*) wu->data, m.lo16, m.gated, R, m.grs, (const float*) wn->data, m.mixed, m.mixed_bf, m.mixed_h, tr.n, m.cs, img);
    cudaMemcpy2DAsync(owner.df_taps_ + (size_t) (tr.row0 * owner.df_ld_ + slot * N), (size_t) owner.df_ld_ * sizeof(float), m.mixed,
                      (size_t) N * sizeof(float), (size_t) N * sizeof(float), (size_t) tr.n, cudaMemcpyDeviceToDevice, m.cs);
    return true;
}

// ---- the hyper-connection read of a half (0: attention, 1: experts): the mixed rows, and the write's injection
bool Prefill::Run::Chunk::read_half(int64_t l, int half, const core::LayerView& v) {
    const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
    const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                      su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
    const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                          *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
    if (!wn || !wd || !wu || !wi) return false;
    if (!normed) {
        xn_f16 = xn_as_f16(m.gemm);
        gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs, nullptr, xn_f16);
    }
    normed = false;
    // (Lapilli, V100) the injections' rows read the same X as the low-rank ones: both in one launch where that can be
    const auto rows = [](const core::WeightRef* w, int64_t n) { return w->kind == core::WeightKind::Bf16InF32 && w->data && w->ne0 == D && w->ne1 == n; };
    const bool both = rows(wd, LR) && rows(wi, HC) && m.gemm.hc_reads(m.xn16, (const uint16_t*) wd->data, m.lo, LR, (const uint16_t*) wi->data, m.inj, T, D, xn_f16);
    if (!both && !bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err, 0, xn_f16)) return false;
    const bool img = mix_as_f16(m.gemm, T);
    gr_silu(m.lo, m.lo16, T, m.cs, nullptr, img);
    if (wu->kind != core::WeightKind::Bf16InF32 || !wu->data || wu->ne1 != D || wu->ne0 != LR) {
        err = "prefill: " + su + " is not a resident BF16 tensor of the hc shape";
        return false;
    }
    // the attention half reads only the BF16 and FP16 images of the mixed rows; the block drafter's taps of layer
    // l - 1 are this layer's block input, so at their layer the fp32 rows too
    int tap = -1;
    for (size_t k = 0; half == 0 && k < owner.df_layers_.size() && owner.df_taps_ != nullptr; ++k)
        if (owner.df_layers_[k] + 1 == l) tap = (int) k;
    up_mix(m.gemm, (const uint16_t*) wu->data, m.lo16, m.gated, m.R, m.grs, (const float*) wn->data,
           half == 0 && tap < 0 ? nullptr : m.mixed, m.mixed_bf, m.mixed_h, T, m.cs, img);
    if (const TapRows tr = tap_rows(); tap >= 0 && tr.n > 0)   // the chunk's last rows
        cudaMemcpy2DAsync(owner.df_taps_ + (size_t) (tr.row0 * owner.df_ld_ + tap * N), (size_t) owner.df_ld_ * sizeof(float),
                          m.mixed + (size_t) (T - tr.n) * N, (size_t) N * sizeof(float), (size_t) N * sizeof(float),
                          (size_t) tr.n, cudaMemcpyDeviceToDevice, m.cs);
    // a big chunk's peer activations leave now, before the routing (a small chunk's leave from Group::group, behind the
    // routing's copy)
    // (Lapilli) and a long chunk's first pieces (PeerShare::Dims::pieces)
    // (not a lane's: its rows leave with its routing, while the other lane computes)
    if (half != 0 && !laned && T >= early_act_upmix_min() && ppc != nullptr && ppc->share && (!stream_all || T > ppc->T_max) && mmq_plan().any &&
        mmq_plan().layer[(size_t) l]) {
        const basalt::kernels::cpu::ExpertLayout& lay_n = basalt::kernels::cpu::expert_layout();
        ppc->share->send_activations(mmq_plan().v70[(size_t) l] ? v70::kActType : lay_n.native ? lay_n.fmt[(size_t) l].gu_type : 42,
                                     m.mixed, (int) T, m.cs);
    }
    return both || bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err, 0, xn_f16);
}

// ---- the hyper-connection write of a half; fused with the next half's norm when nothing else touches R in between (not the
// stage's last half, not before the PLE block of layer 1, not under a control vector)
bool Prefill::Run::Chunk::write_half(int64_t l, int half) {
    const int64_t nl = half == 0 ? l : l + 1;
    const bool fuse = nl < LE && !(half == 1 && nl == 1 && ple_on) &&
                      !(half == 1 && basalt::kernels::cvec().covers(l));
    const core::WeightRef* wnn = nullptr;
    if (fuse) {
        const core::LayerView vn(*m.wt, nl);
        wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
        if (!wnn) return false;
    }
    if (wnn) {
        xn_f16 = xn_as_f16(m.gemm);
        gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs, nullptr, xn_f16);
        normed = true;
    } else {
        gr_write(m.R, m.bo, m.inj, HC, T, m.cs);
    }
    return true;
}

}  // namespace basalt::prefill
