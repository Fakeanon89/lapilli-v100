// include/basalt/prefill/direct_product_v70.hpp - (Lapilli, V100) a prompt chunk's products by matrices read in their own blocks.
//
// The other way converts a whole matrix to an fp16 image in memory, which cuBLAS then reads back once per 128 or 256 rows of X.  Here the
// blocks become fp16 on their way into the product's shared memory, with the values of kernels::dequant_f16 and decode_f16: nothing is
// written, and half as many bytes are read, or a quarter.  Every output is one chain over K, in order, from zero: the bits of cuBLAS's
// split-K 1 kernels on a Volta card, whatever the rows beside it, their number, the tile and the launch's other matrices.
#pragma once

#include <cstdint>

namespace basalt::prefill::v70 {

/// How a matrix's rows are stored, ggml's blocks one after the other: 32 int8 and an fp16 scale (34 bytes), or 64 E2M1 codes and four UE4M3
/// scales (36 bytes: ggml type 40, the tensor's own scale beside).
enum class Blocks { Q8_0, NVFP4 };

/// One of a launch's matrices, [N, K], and its product, Y [T, ldy] = scale x sums (as cuBLAS's alpha: one more rounding, after the sums).
struct DirectMatrix {
    const void* W;
    float* Y;
    int64_t N, ldy;
    float scale = 1.0f;
};
constexpr int kDirectMatrices = 3;   // of a launch, at most

/// The tiles there are (the weight rows of a block, by 128 rows of X), each for one kind of blocks, and their names, for a log or a test.
int direct_tiles();
const char* direct_tile_name(int tile);
Blocks direct_tile_blocks(int tile);
int direct_tile_rows(int tile);
/// The tile that suits T rows and these matrices.
int direct_tile(Blocks form, const DirectMatrix* m, int count, int64_t T);
/// Whether a tile takes their sizes and addresses: N and K whole tiles and steps, W on 4 bytes, X on 16, Y's rows on 8.
bool direct_takes(int tile, const uint16_t* X, const DirectMatrix* m, int count, int64_t K);
/// The products of X [T, K] (fp16) by the matrices, in one launch.  On a Volta card, what direct_takes accepts.
void direct_product(int tile, const uint16_t* X, const DirectMatrix* m, int count, int64_t T, int64_t K, void* stream);

}  // namespace basalt::prefill::v70
