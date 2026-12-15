// src/models/gemma4/lora.hpp - (Lapilli) Gemma 4's adapters: the attention's output (attn_output) of each layer, its tables on
// the main card, and the LoRA kernels' two launches after that product (include/basalt/kernels/lora.hpp).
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

/// The adapters placed on the model (LORA LOAD), by number: for each layer the FP16 A [rank][k] and B [n][rank] of its
/// attention's output, the rank padded to 8 with zeros, and the power of two that comes back (lora::pack).
class Gemma4Lora {
public:
    Gemma4Lora() = default;
    ~Gemma4Lora();
    Gemma4Lora(const Gemma4Lora&) = delete;
    Gemma4Lora& operator=(const Gemma4Lora&) = delete;

    /// The sites adapters may change on a model of geometry `g`: the attention's output of every layer.
    static void sites(const Geometry& g, basalt::lora::Model& out);
    /// Adapter `n` fitted to sites(): its tables to the card. False with `err` (nothing placed) when the card has no room.
    bool load(int n, const basalt::lora::Fitted& f, const Geometry& g, std::string& err);
    bool drop(int n, std::string& err);
    bool placed(int n) const { return n >= 0 && n < kernels::lora::kAdapters && at_[(size_t) n].on; }
    /// Whether any adapter is placed: the one test a window of the model alone makes.
    bool any() const { return any_; }
    /// The rank h must hold: the largest placed one (0: none placed).
    int hr() const;
    /// Which placed adapters `count` mixes hold, a bit each (bit n: adapter n).
    uint8_t mask(const kernels::lora::Mix* mixes, int count) const;
    /// The adapters of `mask` that change layer `l`, added to y [rows][n] (ld `ldy`): x the product's input rows, `s` the
    /// mixes and h on the card.  Nothing is launched when none of them changes layer l.
    void apply_o(int l, uint8_t mask, kernels::lora::X form, const void* x, int64_t ldx, int k, int rows, const LoraScratch& s,
                 float* y, int64_t ldy, int n, cudaStream_t st) const;
    /// Bumped by every placement and drop: the graphs captured with adapters before it are stale.
    uint64_t generation() const { return gen_; }

private:
    struct Layer {
        uint16_t* a = nullptr;   ///< device FP16 [rank][k], 16-byte aligned
        uint16_t* b = nullptr;   ///< device FP16 [n][rank]
        int rank = 0;            ///< padded to 8; 0: the adapter leaves the layer alone
        float unscale = 1.0f;
    };
    struct Placed {
        bool on = false;
        std::vector<Layer> layers;
        std::vector<void*> bufs;
    };
    void release(Placed& p);
    std::array<Placed, kernels::lora::kAdapters> at_{};
    uint64_t gen_ = 0;
    bool any_ = false;
};

}  // namespace basalt::models::gemma4
