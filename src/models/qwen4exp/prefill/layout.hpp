#pragma once

#include "common.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include <vector>

namespace basalt::prefill::detail {

// Either cudaMalloc (owned, freed with the object) or a bump allocation from a borrowed region; with no base and
// no region it only counts, which is how `bytes_needed` sizes the region.
// (Lapilli) Every buffer takes a multiple of 512 bytes and a borrowed region's layout starts on 512 bytes
// (`borrowed_base`), so every buffer of a borrowed region starts on 512 bytes, whatever the loan.  A region starts at
// a cache slot, which is a multiple of 256 bytes only (a slot of the Qwen4's NVFP4 pack is 256 x 6 913 bytes): with
// 256 bytes per step, the slot a loan starts at (odd or even) chose which buffers started on 512 bytes, and on a V100 a
// layout started on an odd multiple of 256 bytes read a prompt 0.15 to 0.3 % slower (Qwen4, 33 323 tokens).
struct Alloc {
    uint8_t* base = nullptr;
    uint64_t cap = 0, used = 0;
    bool count_only = false;
    std::vector<void*>* owned = nullptr;
    template <typename T> T* take(size_t n, bool& ok) {
        const uint64_t bytes = ((uint64_t) n * sizeof(T) + 256 + 511) & ~511ull;
        if (count_only) { used += bytes; return nullptr; }
        if (base != nullptr) {
            if (used + bytes > cap) { ok = false; return nullptr; }
            T* p = (T*) (base + used);
            used += bytes;
            return p;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; return nullptr; }
        owned->push_back(p);
        used += bytes;
        return (T*) p;
    }
};

// (Lapilli) The first byte of a borrowed region's layout: `p` rounded up to 512 bytes (see Alloc; the sizing slack of
// `bytes_needed` pays the at most 511 bytes it skips).
inline uint8_t* borrowed_base(void* p) {
    return (uint8_t*) (((uintptr_t) p + 511) & ~(uintptr_t) 511);
}

constexpr int64_t GEMM_SCRATCH = 32ll << 20;        // FP16 elements for the largest dequantized dense weight
// (Lapilli) the same for a chunk: in two lanes, those of a step, which the second one multiplies by after the first (KeptWeights)
int64_t gemm_scratch(size_t chunk, const core::SessionState& ss);
constexpr size_t GEMM_WS = 32u << 20;               // cuBLAS workspace

// Which layers' experts go through MMQ (both weight types covered; the Q2_0 pack always - its blob
// is converted to GGUF Q2_0 blocks on the gather), whether any layer keeps the FP16 path (IQ1_M), and the largest
// gate/up and down matrices a group buffer slot holds.
constexpr int MMQ_GROUP = 16;                  // experts per MMQ launch (the gather is per expert, as blobs arrive)
static_assert(STAGE >= 2 * MMQ_GROUP, "the staging ring holds two groups");
// MMQ reads up to one 256-value tile past a matrix's last row when the row length is not a multiple of it (the down
// product: 640 values).  Those bytes meet zero activations, which is harmless only if they decode to finite numbers -
// llama.cpp zero-pads after every tensor, and so does a group buffer: this many zeroed bytes follow its last expert.
constexpr size_t MMQ_TAIL = 4096;
// A group buffer's down part ends in MMQ_GROUP 16-byte slots after its zeroed tail: each NVFP4 expert's FP32 scale
// tail {s_gate, s_up, s_down, 0}, gathered with it and applied in mmq::swiglu.
constexpr size_t MMQ_SCALES = (size_t) MMQ_GROUP * 16;
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    std::vector<char> v70;                     // (Lapilli, V100) per layer of those: Volta's tensor cores instead (moe_v70.hpp)
    bool v70_all = false;                      // every layer's
    size_t gu_max = 0, d_max = 0;
};

// A chunk shorter than this leaves most expert tiles nearly empty and the per-expert launches dominate: MMQ is faster.
constexpr int64_t FP4_MIN_TOKENS = 1024;
// The peer card takes the rows of routed-only chunks up to this size, no more: past it a slower peer's share binds the
// chunk.  (Lapilli, as v0.7) A peer as fast as the main one takes every routed-only chunk (Prefill::set_peer_alike).
constexpr int64_t kPeerSlowRows = 2559;
// An NVFP4 pack on a peer without FP4 tensor cores (sm_89): the peer computes its experts with MMQ's integer
// per-16-scale dot, and past this size its share binds the chunk.  On an RTX 5090 with an RTX 4080 peer the share is
// x1.26 at 256 tokens, x1.13 at 512, x1.00 at 768 and x0.85 at 1,000 against the main card alone.
constexpr int64_t kPeerNoFp4Rows = 767;
constexpr size_t al256(size_t v) { return (v + 255) & ~(size_t) 255; }

struct Fp4Ptrs {
    uint8_t *a4x, *a4h;
    float *gsx, *gsh;
    int32_t *toh, *rel;
};
struct Fp4FusedPtrs {
    uint8_t *a4x, *a4h;
    float *gsx, *gsh;
    void* grp;
    int32_t *tile_off, *blk_off;
};
// Where the FP4 path's tables sit in Xq (the layer's token planes) and Hq (a group's H), as moe_bufs sized them.

const MmqPlan& mmq_plan();
float* grp_scales(uint8_t* grp_d);
void take_stage(Alloc& o, const core::SessionState& ss, const basalt::kernels::QsaShapes& s,
                basalt::kernels::KvHostPools& st, bool& ok);
basalt::kernels::QsaAttnPools pools_of(const basalt::kernels::KvHostPools& h, const int32_t* table);
uint64_t gdn_qkv_bytes(size_t T);
uint64_t gdn_set_bytes(size_t T);
uint64_t hc_set_bytes(size_t T);
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t max_blocks, int64_t sel_batch, int64_t attn_batch,
                       const basalt::kernels::QsaShapes& s);
uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused, bool fp4_fused = false);
bool fused_layout(size_t T, bool src);
int64_t lanes_min();   ///< (Lapilli) the fewest tokens a chunk in two lanes has
/// (Lapilli) The rows one lane of a chunk of T tokens holds (state.hpp, Lane): T itself when the chunk goes in one.
size_t lane_rows(size_t T, const core::SessionState& ss);
bool fp4_fused_layout(size_t T, bool src);
bool fp4_pack();
size_t fp4_x_bytes(size_t tokens, int64_t ne);
size_t fp4_h_bytes(size_t rows);
bool fp4_every_layer();
size_t group_rows_cap(size_t T);
Fp4Ptrs fp4_ptrs(void* xq, void* hq, int64_t T, int64_t n_expert);
Fp4FusedPtrs fp4_fused_ptrs(void* xq, void* hq, void* gu, int64_t T, int64_t n_expert);

}  // namespace basalt::prefill::detail
