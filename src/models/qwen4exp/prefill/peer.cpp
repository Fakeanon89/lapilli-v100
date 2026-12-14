#include "basalt/core/gpu_mem_info.hpp"
#include <cstdlib>
#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_v70.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <memory>

namespace basalt::prefill {
using namespace detail;

void Prefill::set_ring_peer(core::PeerExperts* peer) {
    impl_->ring_peer = peer != nullptr && peer->valid() ? peer : nullptr;
}

void Prefill::set_ring_remote(const int32_t* res, const core::ExpertCache* cache, int device) {
    const bool on = res != nullptr && cache != nullptr && device >= 0;
    impl_->remote_res = on ? res : nullptr;
    impl_->remote_cache = on ? cache : nullptr;
    impl_->remote_dev = on ? device : -1;
}

void Prefill::set_peer_share(bool on) { impl_->peer_share = on; }
int64_t Prefill::peer_routed_rows_max() const { return impl_->pp ? impl_->pp->T_max : 0; }
int64_t Prefill::peer_rows_max() const { return impl_->pp ? impl_->pp->T_long : 0; }

void Prefill::set_stage(int64_t layer_begin, int64_t layer_end, Prefill* next) {
    if (layer_end < 0 && impl_->g != nullptr) layer_end = impl_->g->n_layers;   // after init: resolved here
    stage_lb_ = layer_begin;
    stage_le_ = layer_end;
    next_ = next;
    if (layer_begin == 0) {   // the first stage reads its tokens, not rows a stage before it left
        hand_in_ = nullptr;
        rows_in_place_ = false;
    }
}

// The peer card's prompt buffers for routed-only chunks of up to `Tp` tokens in groups of `G` rows: the shared
// transport's dimensions, in one place so that the tier's reserve and the allocation count the same bytes.
static PeerShare::Dims share_dims(int64_t Tp, int64_t G, const MmqPlan& mp, int64_t chunk) {
    PeerShare::Dims d;
    d.n_embd = N;
    d.n_ff = FF;
    d.group_bytes = peer_down_at(mp) + MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES;
    d.act_bytes = mmq::q8_bytes(Tp, N);
    d.max_tokens = (int) Tp;
    d.max_rows = Tp * K;   // no row cap: only the row tables grow with it
    d.n_expert = (int) NE;
    d.launch_experts = MMQ_GROUP;
    d.launch_rows = G;
    if (mp.v70_all) {   // (Lapilli, V100) the peer reads the experts in place, as many a launch as its rows hold
        d.v70 = true;
        d.launch_experts = v70::kMaxExperts;
        d.group_bytes = 256;
    }
    // one group buffer, as many as its own gathers had: the group's gather follows the last group's products
    // Default: two group buffers, so the next group's gather runs during this group's products (with one, they run in
    // series: ~4 ms a layer on 2x V100); BASALT_PEER_STAGE_BUFS (1 to 3) sets the count
    static const int stage_bufs = [] {
        const char* e = std::getenv("BASALT_PEER_STAGE_BUFS");
        const int v = e != nullptr ? std::atoi(e) : 2;
        return v >= 1 && v <= 3 ? v : 2;
    }();
    d.stage_bufs = stage_bufs;
    d.bufs = 2;
    // the peer sums its rows per token (the MMQ share; the FP4 one keeps its rows); BASALT_PEER_COMBINE=0 keeps the rows
    // (and only their buffers), to compare
    static const bool combine_on = [] {
        const char* e = std::getenv("BASALT_PEER_COMBINE");
        return !(e != nullptr && e[0] == '0');
    }();
    d.combine = combine_on;   // (the FP4 share upstream removed kept its rows)
    // the sums as FP16 rows with a power-of-two scale per row; BASALT_PEER_SUMS16=0 keeps them FP32
    static const bool sums16_on = [] {
        const char* e = std::getenv("BASALT_PEER_SUMS16");
        return !(e != nullptr && e[0] == '0');
    }();
    d.sums16 = d.combine && sums16_on;
    // (Lapilli) those in 10 bits a value instead, a third less on the link; BASALT_PEER_SUMS10=0 keeps the FP16 rows
    static const bool sums10_on = [] {
        const char* e = std::getenv("BASALT_PEER_SUMS10");
        return !(e != nullptr && e[0] == '0');
    }();
    d.sums10 = d.sums16 && sums10_on && d.n_embd % 256 == 0;
    // a launch's rows summed in one kernel; BASALT_PEER_ACC_FUSED=0 keeps one kernel per expert
    static const bool acc_fused_on = [] {
        const char* e = std::getenv("BASALT_PEER_ACC_FUSED");
        return !(e != nullptr && e[0] == '0');
    }();
    d.acc_fused = d.combine && acc_fused_on;
    // (Lapilli) a streamed chunk (stream_all_min() tokens or more) gives the peer its rows too, Tp tokens at a time: the
    // peer-only experts would otherwise cross both cards' links at every chunk. BASALT_PEER_PIECES=0 streams them, to compare
    static const bool pieces_on = [] {
        const char* e = std::getenv("BASALT_PEER_PIECES");
        return !(e != nullptr && e[0] == '0');
    }();
    if (pieces_on && d.sums16 && d.acc_fused && peer_alike() && chunk > Tp) d.pieces = (int) ((chunk + Tp - 1) / Tp);
    return d;
}

// The longest routed-only chunk peer card `dev` takes for chunks of up to `chunk` tokens: an NVFP4 pack's share on a
// card without FP4 tensor cores stops at kPeerNoFp4Rows, the main card's FP4 path being the faster past it.  (Lapilli, as
// v0.7) On two cards alike the peer takes every one (below stream_all_min()): the main card has no faster path.
static int64_t peer_tokens(int64_t chunk, int dev) {
    int major = 0;
    const bool no_fp4 = fp4_pack() && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        major < 10;
    return std::min<int64_t>({chunk, peer_alike() ? chunk : no_fp4 ? kPeerNoFp4Rows : kPeerSlowRows, stream_all_min() - 1});
}

// The share's buffers hold this many tokens: a whole grid step, so that a chunk on the grid cuts into whole pieces.
static int64_t share_tokens(int64_t Tp) { return (Tp + 255) / 256 * 256; }

uint64_t Prefill::peer_bytes(int64_t chunk, int peer_dev) {
    if (!mmq_plan().any) return 0;
    const int64_t Tp = share_tokens(peer_tokens(chunk, peer_dev));
    return PeerShare::peer_bytes(share_dims(Tp, Tp, mmq_plan(), chunk));
}

bool Prefill::set_peer(core::PeerExperts* peer, std::string& err) {
    Impl& m = *impl_;
    if (peer == nullptr || !peer->valid()) { m.pp.reset(); return true; }
    // The peer takes the rows of the routed-only chunks (below stream_all_min()) up to kPeerSlowRows tokens
    // (kPeerNoFp4Rows for an NVFP4 pack on a card without FP4 tensor cores): the activations and result rows cross
    // through host staging (cudaMemcpyPeerAsync) and the streamed ring stays off.
    if (!mmq_plan().any) { err = "prefill peer: needs the MMQ prompt path"; return false; }
    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = peer;
    pp->T_max = peer_tokens(m.T_max, peer->device());
    pp->G = share_tokens(pp->T_max);   // one expert never has more rows than the chunk has tokens
    int prim = 0;
    cudaGetDevice(&prim);
    pp->dev = peer->device();
    pp->share = std::make_unique<PeerShare>();
    std::string e2;
    const PeerShare::Dims dims = share_dims(pp->G, pp->G, mmq_plan(), m.T_max);
    const bool ok = pp->share->open(prim, pp->dev, dims, e2);
    pp->T_long = dims.pieces > 1 ? m.T_max : pp->T_max;
    pp->cap_rows = pp->T_long * K;
    size_t fb = 0, tb = 0;
    {
        const core::OnDevice od(pp->dev);
        basalt::core::gpu_mem_info(&fb, &tb);
    }
    if (!ok) {
        cudaGetLastError();
        err = "prefill peer: the peer's buffers do not fit (raise --peer-reserve-mib)";
        return false;
    }
    basalt::log::info("basalt prefill", "peer GPU %d computes its experts' rows of each prompt chunk up to %lld tokens, with "
                      "compact group buffers%s; %zu MiB left free on it", pp->dev, (long long) pp->T_long,
                      dims.pieces > 1 ? (", " + std::to_string(pp->G) + " tokens at a time").c_str() : "", fb >> 20);
    m.pp = std::move(pp);
    return true;
}

}  // namespace basalt::prefill
