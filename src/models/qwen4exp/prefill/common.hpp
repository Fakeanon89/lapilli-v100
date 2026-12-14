#pragma once

#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cuda_runtime.h>
#include <string>

namespace basalt::prefill::detail {

using Clock = std::chrono::steady_clock;
constexpr float EPS = 1e-6f;
// The active shape's widths (models/qwen4exp/shape.hpp) and the pack's expert counts, which the prompt path reads at run time:
// `sync_dims` copies them in at each entry (init, bytes_needed, layout_fits), before anything here is read.
struct Dims {
    int64_t N, D, C, ZV, HV, FF, NH, IDXD, IDXQ, SFF, LR, K, NE;   // SFF: the gated MLP besides the experts (the shared expert's width, a dense model's)
    constexpr explicit Dims(const basalt::models::qwen4exp::Shape& s)
        : N(s.embd), D(4 * s.embd), C(s.conv()), ZV(s.value()), HV(s.gdn_v), FF(s.ff), NH(s.heads), IDXD(s.idx_dim), IDXQ(s.idx_q()), SFF(s.ff),
          LR(s.lr), K(10), NE(512) {}
};
inline Dims g_dims{basalt::models::qwen4exp::kFlash};
inline void sync_dims(const core::ModelGeometry& g) {
    g_dims = Dims(basalt::models::qwen4exp::active_shape());
    g_dims.FF = g.n_ff;               // the experts' width (a dense model's gated MLP is read from SFF)
    g_dims.SFF = g.ffn_width();
    g_dims.K = g.n_expert_used;       // experts the router picks per token (0: a dense model)
    g_dims.NE = g.n_expert;
}
inline const int64_t &N = g_dims.N, &D = g_dims.D, &C = g_dims.C, &ZV = g_dims.ZV, &HV = g_dims.HV, &FF = g_dims.FF,
                     &NH = g_dims.NH, &IDXD = g_dims.IDXD, &IDXQ = g_dims.IDXQ, &SFF = g_dims.SFF, &LR = g_dims.LR, &K = g_dims.K,
                     &NE = g_dims.NE;
constexpr int64_t HC = 4;
// staging holds the largest blob of the pack (a native pack's blobs differ per layer)
inline int64_t MAXBLOB() { return (int64_t) basalt::kernels::cpu::expert_layout().max_blob; }
// host->device expert staging ring of a chunk below stream_all_min(): two groups of MMQ_GROUP experts, so a slot is
// copied into again only once the group that read it has run
constexpr int STAGE = 32;
// Such a chunk also holds, per layer parity, slots for the next layer's experts copied ahead of its routing, after the
// STAGE slots: about as many as the link moves while a layer's attention half runs, which grows with the chunk.
constexpr int kAheadSlots = 64;
inline int ahead_slots(size_t T) { return (int) std::min<size_t>(kAheadSlots, T / 32); }
// From the chunk size stream_all_min() on, every non-resident expert of every layer streams in a fixed order through a
// ring_slots()-slot ring (nearly every expert is routed at such a chunk), so the copy engine keeps working through the
// attention halves instead of waiting for each layer's routing.
constexpr int RING_MAX = 384;           // the arrays; the ring itself is ring_slots()
// The chunk size from which every expert streams: below it only the routed experts are staged.  Staging every
// non-resident expert costs the same whatever the chunk, so it pays only once most of them are routed anyway.
extern int64_t g_stream_all_min;
inline int64_t stream_all_min() { return g_stream_all_min; }
// (Lapilli, as v0.7) a peer card as fast as the main one takes every routed-only chunk (Prefill::set_peer_alike)
extern bool g_peer_alike;
inline bool peer_alike() { return g_peer_alike; }
// The streamed ring's slots (one whole expert blob each, the same for every pack).  g_ring_depth caps the depth the
// next layout is laid out with (a prompt read beside decoding slots lends fewer cache slots with a shallower ring).
constexpr int kPrefillRing = 256;
// From kDeepRingTokens tokens on, a layer's attention half outlasts the copies a kPrefillRing-slot ring holds: the copy
// engine stops until the layer's experts start, and their walk then waits for the layer's last copies.  Such a chunk
// streams through a deeper ring (its slots come out of the same loan).
constexpr int kPrefillRingDeep = 384;
constexpr int64_t kDeepRingTokens = 16384;
extern int g_ring_depth;
bool fused_ring();
// (Lapilli) the current card at the first call (the primary) is a Volta one, sm_70 to sm_74
inline bool volta_primary() {
    static const bool volta = [] {
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        const int c = 10 * major + minor;
        return c >= 70 && c < 75;
    }();
    return volta;
}
// BASALT_COPY_AHEAD=0 turns off the next layer's routing guess and the copies ahead of it (ahead.cpp), =1 forces them;
// unset, off on a Volta card (volta_primary), where the attention's kernels run 2 to 3 times slower beside those copies
// (measured on 2x V100), on elsewhere
inline bool copy_ahead_on() {
    static const int env = [] {
        const char* e = std::getenv("BASALT_COPY_AHEAD");
        return e == nullptr ? -1 : (e[0] == '0' ? 0 : 1);
    }();
    if (env >= 0) return env == 1;
    return !volta_primary();
}
// (Lapilli) BASALT_PINNED_SKIP=0 turns off the skip of a prompt chunk's unused pinned expert copies (#489: the copy
// issuer waits on the host for each reused ring slot, then reads the layer's routing counts), =1 forces it; unset, off
// on a Volta card (volta_primary), on elsewhere. Flash-Next's prompt read on 2x V100, five runs alternated: at
// 16K the skip reads 1 386 / 1 389 tokens/s, without it 1 449 / 1 449 (v0.5 1 449); from 3K to 8K it gains 0.3 to 0.6 %
inline bool pinned_skip_on() {
    static const int env = [] {
        const char* e = std::getenv("BASALT_PINNED_SKIP");
        return e == nullptr ? -1 : (e[0] == '0' ? 0 : 1);
    }();
    if (env >= 0) return env == 1;
    return !volta_primary();
}
// A routed chunk of at least this many tokens sends the peer's activations right after up_mix (it waits for the peer), a
// smaller one behind the routing's copy (it waits for the main card's own experts); BASALT_PEER_EARLY_UPMIX_MIN, default 2560.
// (Lapilli) On V100s every chunk waits for the peer: 0, some 1 to 3 % of a prompt of 200 to 700 tokens.
inline int64_t early_act_upmix_min() {
    static const int64_t v = [] {
        const char* e = std::getenv("BASALT_PEER_EARLY_UPMIX_MIN");
        return e != nullptr ? (int64_t) std::atoll(e) : volta_primary() ? (int64_t) 0 : (int64_t) 2560;
    }();
    return v;
}
// (a prompt peer's streamed share and the fused kernels' batches follow the ring's size: those keep 256)
inline int ring_slots(size_t T) {
    if ((int64_t) T < stream_all_min()) return std::min(g_ring_depth, STAGE + (copy_ahead_on() ? 2 * ahead_slots(T) : 0));
    const bool deep = (int64_t) T >= kDeepRingTokens && !fused_ring();
    return std::min(g_ring_depth, deep ? kPrefillRingDeep : kPrefillRing);
}
// (Lapilli) A chunk in two lanes (state.hpp, Lane) stages its experts through this many slots: one layer's, and what the next
// lane's copies need while those are read. kLanesMin: below it two halves cost more than the waits they hide (on two V100s one lane is
// 3 to 8% faster at 1,400 to 2,000 tokens, 1 to 5% slower at 2,050 to 2,700).
constexpr int64_t kLanesMin = 2049;
constexpr int kLaneRing = 192;
inline int lane_ring() { return std::min(g_ring_depth, kLaneRing); }
// The experts copied ahead of a layer's routing between two lanes: about what the link moves while the first lane computes its
// attention half, so that its own copies are not all still to come when its routing is known.
constexpr int kLaneAhead = 28;
// Dequantized-expert ring (FP16 gate/up + down). Two batches deep: the dequantizer makes the next batch on its own
// stream while the GEMMs of the one before still read theirs, so a slot is never written while it is being read.
constexpr int DQ = 8;
constexpr int DQB = DQ / 2;        // experts one dequantizer launch covers (one half of the ring)
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// `f16`: lo16 holds FP16 images (gr_silu) and mixed16 takes some, which the products that read it are told (Gemm::rows_at)
void up_mix(Gemm& gm, const uint16_t* w_up, const uint16_t* lo16, float* gated, const float* R, const float* rs,
            const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream, bool f16 = false);
// (Lapilli, V100) the low-rank and the mixed rows of a half of T tokens leave their kernels as the FP16 images its products compute on
bool mix_as_f16(Gemm& gm, int64_t T);
const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err);
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy = 0);
// native_proj by two matrices of one size that read the same rows
bool native_pair(Gemm& gm, const core::WeightRef* w0, const core::WeightRef* w1, const uint16_t* X, float* Y0, float* Y1, int64_t T, const std::string& name0,
                 const std::string& name1, std::string& err);
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ld = 0, bool x_f16 = false);
extern double g_pinned_share;
}  // namespace basalt::prefill::detail
