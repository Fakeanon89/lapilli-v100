// src/models/gemma4/lora.hpp - (Lapilli) Gemma 4's adapters: every matrix of a layer but the routed experts, their tables on
// the main card, and the LoRA kernels' two launches after each product (include/basalt/kernels/lora.hpp).
#pragma once

#include "basalt/kernels/lora.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::lora {
struct Model;
struct Fitted;
}  // namespace basalt::lora

namespace basalt::models::gemma4 {

struct Geometry;

/// What a forward needs to add the adapters of its rows: their mixes on the card (one a row) and h, the kernels' scratch, for
/// up to `rows` rows of rank `hr`.  One per scratch that runs at the same time as another (the batch windows', the side
/// chunks', the prompt path's); nothing is allocated before an adapter is placed.
struct LoraScratch {
    kernels::lora::Mix* mix = nullptr;   ///< device, [rows]
    kernels::lora::Mix* mix_h = nullptr; ///< pinned, [rows]: what the next forward's rows run with
    float* h = nullptr;                  ///< device, [rows][kMixed][hr]
    int rows = 0, hr = 0;
    LoraScratch() = default;
    LoraScratch(const LoraScratch&) = delete;
    LoraScratch& operator=(const LoraScratch&) = delete;
    ~LoraScratch();
    /// Room for `rows` rows of rank `hr` (more kept); false with `err` when the card has none.  Only between forwards: a
    /// graph captured before a change of room is stale (Gemma4Lora::generation follows every placement that grows it).
    bool ready(int rows_needed, int hr_needed, std::string& err);
};

/// The matrices of a layer that read the same rows: one `down` each, then one `up` for all their outputs.
enum class LoraGroup : int {
    Qkv = 0,      ///< attn_q, attn_k, attn_v (no v on a layer whose values are its keys) from the attention's normed input
    O = 1,        ///< attn_output from the attention's output
    GateUp = 2,   ///< ffn_gate, ffn_up from the MLP's normed input
    Down = 3,     ///< ffn_down from the MLP's activation
};
constexpr int kLoraGroups = 4;

/// An output of a group in a forward: its rows y[t * ldy + i], i < n.
struct LoraOut {
    float* y = nullptr;
    int64_t ldy = 0;
    int n = 0;
};

/// The adapters placed on the model (LORA LOAD), by number: for each layer and group the FP16 A of its pairs stacked (each
/// rank padded to 8 with zero rows) and each output's B (n rows of its padded rank), with the power of two that comes back
/// (lora::pack). One allocation an adapter.
class Gemma4Lora {
public:
    Gemma4Lora() = default;
    ~Gemma4Lora();
    Gemma4Lora(const Gemma4Lora&) = delete;
    Gemma4Lora& operator=(const Gemma4Lora&) = delete;

    /// The sites adapters may change on a model of geometry `g`: q, k, v (not on a layer whose values are its keys, as
    /// llama.cpp's Gemma 4 has no v there), o, gate, up and down of every layer; not the routed experts nor their router.
    static void sites(const Geometry& g, basalt::lora::Model& out);
    /// Adapter `n` fitted to sites(): its tables to the card. False with `err` (nothing placed) when the card has no room.
    bool load(int n, const basalt::lora::Fitted& f, const Geometry& g, std::string& err);
    bool drop(int n, std::string& err);
    bool placed(int n) const { return n >= 0 && n < kernels::lora::kAdapters && at_[(size_t) n].on; }
    /// Whether any adapter is placed: the one test a window of the model alone makes.
    bool any() const { return any_; }
    /// The rank h must hold: the largest stack of a group of a placed adapter (0: none placed).
    int hr() const;
    /// Which placed adapters `count` mixes hold, a bit each (bit n: adapter n).
    uint8_t mask(const kernels::lora::Mix* mixes, int count) const;
    /// The adapters of `mask` that change group `grp` of layer `l`, added to its outputs `outs` (`nout` of them, in the
    /// group's order: q, k[, v]; o; gate, up; down): x the product's input rows (`k` values, ld `ldx`), `s` the mixes and h
    /// on the card. Nothing is launched when none of them changes the group there.
    void apply(int l, LoraGroup grp, uint8_t mask, kernels::lora::X form, const void* x, int64_t ldx, int k, int rows,
               const LoraScratch& s, const LoraOut* outs, int nout, cudaStream_t st) const;
    /// Bumped by every placement and drop: the graphs captured with adapters before it are stale.
    uint64_t generation() const { return gen_; }

private:
    struct Out {
        const uint16_t* b = nullptr;   ///< device FP16 [n][rank]; null: the adapter leaves this output alone
        int rank = 0, r0 = 0;          ///< its padded rank, and where its part of the stack starts
        float unscale = 1.0f;
    };
    struct Group {
        const uint16_t* a = nullptr;   ///< device FP16 [rank][k]: the outputs' A one after the other
        int rank = 0;                  ///< 0: the adapter leaves the group alone on this layer
        Out out[3];
    };
    struct Layer {
        Group g[kLoraGroups];
    };
    struct Placed {
        bool on = false;
        std::vector<Layer> layers;
        void* buf = nullptr;
    };
    void release(Placed& p);
    std::array<Placed, kernels::lora::kAdapters> at_{};
    uint64_t gen_ = 0;
    bool any_ = false;
};

}  // namespace basalt::models::gemma4
