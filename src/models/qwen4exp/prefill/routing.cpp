#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <string>
#include <vector>

namespace basalt::prefill {
using namespace detail;

// ======================= MoE =======================
// The layer's routing, and what the host needs of it on its way there.
bool Prefill::Run::Chunk::moe_route(int64_t l, const core::LayerView& v) {
    if (g.dense()) return true;
    const core::WeightRef* wr = need(v, "ffn_gate_inp.weight", err);
    if (!wr) return false;
    if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err)) return false;
    route(m.logits, m.ids, m.w, T, m.g->n_expert, K, m.cs, m.g->norm_topk);
    if (m.hist_on) route_count(m.ids, T * K, m.hist + l * m.g->n_expert, (int) m.g->n_expert, m.cs);
    if (!publish_route(l)) return false;
    if ((ahead_n > 0 || lane_guess) && l + 1 < LE) {   // the next layer's routing guessed (the logits are free again)
        const core::LayerView vn(*m.wt, l + 1);
        const core::WeightRef* wrn = vn.get("ffn_gate_inp.weight");
        std::string e2;
        if (wrn != nullptr && bf16_proj(m.gemm, wrn, m.mixed_bf, m.logits, T, vn.name("ffn_gate_inp.weight"), e2)) {
            route(m.logits, m.guess_ids, m.guess_w, T, m.g->n_expert, K, m.cs, m.g->norm_topk);
            // a lane's guess goes where its own tables are: the other one's is not read yet
            copy_i32(laned ? m.grp_dev + m.grp_guess : m.guess_host_dev, m.guess_ids, T * K, m.cs);
            guess_for = l + 1;
        }
    }
    routed = std::make_shared<Experts>(*this, l);
    return routed->begin();
}

// The rows of the routed experts and of the shared one, weighed into bo; a dense model's feed-forward.
bool Prefill::Run::Chunk::moe(int64_t l, const core::LayerView& v) {
    if (g.dense()) {
        const core::WeightRef *wg = need(v, "ffn_gate.weight", err), *wu = need(v, "ffn_up.weight", err),
                              *wd = need(v, "ffn_down.weight", err);
        if (!wg || !wu || !wd) return false;
        if (!native_proj(m.gemm, wg, m.mixed_h, m.sgate, T, v.name("ffn_gate.weight"), err)) return false;
        if (!native_proj(m.gemm, wu, m.mixed_h, m.sup, T, v.name("ffn_up.weight"), err)) return false;
        swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs, g.n_ff);
        return native_proj(m.gemm, wd, m.sh_h, m.bo, T, v.name("ffn_down.weight"), err);
    }
    const core::WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                          *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
    if (!wgi || !wsg || !wsu || !wsd) return false;
    if (!shared_expert(v, wgi, wsg, wsu, wsd)) return false;
    const bool ok = routed->execute();
    routed.reset();
    return ok;
}

// (Lapilli) the routing on its way to the host, and where on the compute stream it has arrived (m.route_ev)
bool Prefill::Run::Chunk::Experts::Group::route_down() {
    // group the (token, k) pairs by expert on the host
    // (the wait for the event below also orders this layer's writes of slot/src/bounds after the previous
    // layer's kernels that read them)
    if (grp_mapped) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
    else cudaMemcpyAsync(m.ids_host.data(), m.ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost, m.cs);
    // with the peer's sums, the routing weights come down too (the same sync), to weigh its rows
    const bool peer_sums = ppc && ppc->share && ppc->share->combines() && pre_mmq;
    if (peer_sums) {
        // (Lapilli) through mapped memory: a copy to pageable memory holds the host until the stream gets there
        if (grp_mapped) copy_i32(m.grp_dev + m.grp_w, (const int32_t*) m.w, T * K, m.cs);
        else cudaMemcpyAsync(m.w_host.data(), m.w, (size_t) T * K * 4, cudaMemcpyDeviceToHost, m.cs);
    }
    // the peer's activations leave now, behind the routing's copy (which the host waits for below): they overlap that wait
    // and the grouping without delaying it (the same bytes PeerShare::run would send)
    if (ppc && ppc->share && !stream_all && !chunk.laned && use_mmq && pre_mmq && T < early_act_upmix_min())   // larger chunks send them after up_mix
        ppc->share->send_activations(v70_l ? v70::kActType : mmq_gt, m.mixed, (int) T, m.cs);
    // CPU share (small chunks, experts with a host copy): the layer's activations go to the host on
    // their own stream while the routing is read
    if (!(cpu_late_on() || chunk.laned ? cpu_mark() : cpu_download())) return false;   // cpu_late_on: copied later (cpu_download_late)
    if (m.route_ev == nullptr && cudaEventCreateWithFlags(&m.route_ev, cudaEventDisableTiming) != cudaSuccess) {
        err = "prefill: cannot create the routing's event";
        return false;
    }
    cudaEventRecord(m.route_ev, m.cs);
    (void) cudaStreamQuery(m.cs);   // on its way to the card now
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::group() {
    const bool peer_sums = ppc && ppc->share && ppc->share->combines() && pre_mmq;
    // a stall here is the GPU (this layer's attention and router, or the previous layer's
    // work), not the host: the watchdog's report says so (only its text changes)
    core::progress_at("reading the prompt (batched): waiting for the GPU (attention, router) at layer",
                      l, p0);
    if (cudaEventSynchronize(m.route_ev) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    core::progress_at("reading the prompt (batched): layer", l, p0);
    if (guess_for == l + 1) {   // the guessed rows per expert of the next layer
        // (Lapilli) of two lanes, the most rows either gives an expert: the second one reads what the first one brought
        std::vector<int32_t> rows((size_t) m.g->n_expert, 0);
        const int32_t* const guess = chunk.laned ? m.grp_host + m.grp_guess : m.guess_host;
        for (int64_t i = 0; i < T * K; ++i) {
            const int32_t e = guess[(size_t) i];
            if (e >= 0 && e < (int32_t) m.g->n_expert) ++rows[(size_t) e];
        }
        if (chunk.laned && m.lane == 1 && m.guess_layer == l + 1)
            for (size_t e = 0; e < rows.size(); ++e) rows[e] = std::max(rows[e], m.guess_rows[e]);
        m.guess_rows.swap(rows);
        m.guess_layer = l + 1;
    }
    std::fill(m.cnt.begin(), m.cnt.end(), 0);
    for (int64_t i = 0; i < T * K; ++i) {
        const int32_t e = ids_h[(size_t) i];
        if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
        ++m.cnt[(size_t) e];
    }
    // multi-GPU: the rows of the experts the peer computes go last, as one block [rows_local, T*K)
    if (ppc && pre_mmq) {
        on_peer.assign((size_t) m.g->n_expert, 0);
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            const int32_t c = m.cnt[(size_t) e];
            if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) ||
                !ppc->peer || !ppc->peer->has(l, e))
                continue;
            if (rows_peer + c > ppc->cap_rows) { continue; }
            on_peer[(size_t) e] = 1;
            rows_peer += c;
        }
        rows_local = T * K - rows_peer;
    }
    cpu_select();
    {
        int32_t r = 0;
        for (int32_t e = 0; e < m.g->n_expert; ++e)
            if ((on_peer.empty() || !on_peer[(size_t) e]) && (on_cpu.empty() || !on_cpu[(size_t) e])) {
                m.off[(size_t) e] = r;
                r += m.cnt[(size_t) e];
            }
        // the peer's rows in order_peer's order: its groups need them contiguous
        for (int32_t e = 0; e < m.g->n_expert && !on_peer.empty(); ++e)
            if (on_peer[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
        for (int32_t e = 0; e < m.g->n_expert && !on_cpu.empty(); ++e)   // the CPU's block, last
            if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
        m.off[(size_t) m.g->n_expert] = r;
    }
    std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
    for (int64_t i = 0; i < T * K; ++i) {
        const int32_t e = ids_h[(size_t) i];
        const int32_t p = fill[(size_t) e]++;
        slot_h[(size_t) i] = p;
        src_h[(size_t) p] = (int32_t) (i / K);
    }
    if (peer_sums) {   // each row's weight, in Dm's row order
        const float* const wh = grp_mapped ? (const float*) (m.grp_host + m.grp_w) : m.w_host.data();
        for (int64_t i = 0; i < T * K; ++i) m.wrow_host[(size_t) slot_h[(size_t) i]] = wh[(size_t) i];
    }
    if (grp_mapped) {
        copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
        copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
    } else {
        cudaMemcpyAsync(m.slot_dev, m.slot_host.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice, m.cs);
        cudaMemcpyAsync(m.src_dev, m.src_host.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice, m.cs);
    }
    // the experts, in id order: resident ones from VRAM, the others through the staging ring
    for (int32_t e = 0; e < m.g->n_expert; ++e)
        if (m.cnt[(size_t) e] > 0 && (on_cpu.empty() || !on_cpu[(size_t) e]))
            (!on_peer.empty() && on_peer[(size_t) e] ? order_peer : order).push_back(e);
    // CPU share: the pool runs the CPU's experts while this thread stages and runs the GPU's; their
    return true;
}

}  // namespace basalt::prefill
