// include/basalt/prefill/moe_v70.hpp - (Lapilli, V100) a prompt chunk's routed experts on Volta's own tensor cores.
//
// MMQ multiplies integers: every 32 values of K its sums leave the integer unit, take the two blocks' scales and join an fp32
// sum, three or four float operations for 32 products. A V100 has no integer tensor cores, and with those operations its fp16
// ones stay near a third of their speed. Here the weights leave their blocks as fp16 on the way to the product (read in
// place, nothing is copied or kept), so a whole row of K is one chain of fp16 products into an fp32 sum, as in a dense GEMM.
// The activations are the fp16 values of the q8_1 rows MMQ multiplies, so a card that gets q8_1 rows computes the same.
//
// A row's output depends on its own activations and on its expert, not on the rows beside it, the launch, the tile or the
// card: every value is one chain over k, in order, from zero.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::v70 {

/// A launch ends when its last blocks do, with most of the card idle by then: a layer's experts in one launch, not in pieces.
constexpr int kMaxExperts = 192;

/// The experts of a launch, their matrices read in place: gate and up [ff, embd], down [embd, ff].
struct Group {
    const uint8_t* blob[kMaxExperts];   ///< an expert: gate's matrix, up's and down's at `up_at` and `down_at`
    int32_t row[kMaxExperts];    ///< expert q's rows: [row[q], row[q] + rows[q]) of the layer's rows in expert order
    int32_t rows[kMaxExperts];   ///< below 65536
    size_t up_at = 0, down_at = 0;
    size_t tail_at = 0;          ///< where a blob holds its {gate, up, down} fp32 factors (an NVFP4 file's scales); 0: it has none
    int n = 0;
    int gu_type = -1, d_type = -1;  ///< ggml types
    int up_type = -1;               ///< of up's matrices when it is not gate's (-1: the same)
    int embd = 0, ff = 0;

    void add(const uint8_t* b, int32_t first, int32_t count) {
        blob[n] = b;
        row[n] = first;
        rows[n++] = count;
    }
};

/// The kernels exist for these types and sizes (and the matrices' addresses, 16-byte aligned, are theirs to read).
/// `up_type`: up's format when it is not gate's.
bool supported(int gu_type, int d_type, int embd, int ff, int up_type = -1);

/// The ggml type to quantize the activations for (mmq::quantize): every card computes on the same q8_1 rows.
constexpr int kActType = 12;   // GGML_TYPE_Q4_K: a scale in fp16 every 32 values
/// Those rows ([rows, cols], mmq::quantize's layout, all of them) as the fp16 values they stand for.
void activations(const void* q8, int64_t rows, int64_t cols, uint16_t* out, void* stream);

/// For the rows of `g`: h = silu(gate x) * (up x), then out[row] = down h (fp32, [row, embd]).
/// `x`: the chunk's activations [token, embd] (above); `src`: a row's token; `h`: scratch, [rows of the group, ff] fp16.
void experts(const Group& g, const uint16_t* x, const int32_t* src, uint16_t* h, float* out, void* stream);

}  // namespace basalt::prefill::v70
