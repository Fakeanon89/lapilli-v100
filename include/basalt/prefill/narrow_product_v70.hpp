// include/basalt/prefill/narrow_product_v70.hpp - (Lapilli, V100) a prompt chunk's products by matrices of few rows (64 to some 1,300).
//
// cuBLAS has no one algorithm for these shapes: it cuts K by as many pieces as fill the card, so a token's bits followed the number of
// tokens read with it.  Here K is always cut the same way: each stream of K (the whole of it, or one of a hyper-connection's four) in
// quarters, each quarter one chain from zero, the quarters added in order, then the streams.  A row's outputs have the same bits whatever
// the rows beside it and their number, and every quarter has a warp of its own: a small chunk fills the card too.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::v70 {

/// What a matrix is stored as: ggml's Q8_0 blocks, or fp16 rows.
enum class NarrowForm { Q8_0, F16 };

/// The rows its matrices have at most, all together.
constexpr int64_t kNarrowRows = 2048;
/// Whether narrow_product takes the sizes: N a multiple of 64, K of 128 and at most 4,096 (one stream), ldy even.
bool narrow_takes(int64_t N, int64_t K, int64_t ldy);
/// The same for the addresses: X on 16 bytes, W on 16 (fp16 rows) or 2 (blocks), Y on 8.
bool narrow_takes(NarrowForm form, const uint16_t* X, const void* W, const float* Y);
/// Y[m] [T, ldy] (fp32) = X [T, K] (fp16) . W[m] [N, K]^T for `count` matrices of one form (1 or 2), in one launch.
void narrow_product(NarrowForm form, const uint16_t* X, const void* const* W, float* const* Y, int count, int64_t T, int64_t N, int64_t K,
                    int64_t ldy, void* stream);

/// A matrix's 8-bit copy: int8 codes [N, K], an fp16 scale for each 32 of a row, `srow` scales from one row to the next.
struct NarrowCopy {
    const int8_t* codes = nullptr;
    const uint16_t* scales = nullptr;
    int srow = 0;
};
/// A hyper-connection's reads: lo [T, N] = X [T, K] (fp16) . down^T, `copy` its 8-bit copy, or else `down` its fp16 rows, and, with
/// `inject` (bf16 [4, K]), inj [T, 4] = X . inject^T in the same launch, as those four rows multiply the same X.  K is four streams: past
/// 4,096.  `room`: device memory for the streams' sums, any contents; `counts`: kNarrowCounts words of device memory, zero before the first
/// launch and left zero by each.
constexpr int kNarrowCounts = 1024;
bool narrow_streams_takes(int64_t N, int64_t K, size_t room_bytes);
void narrow_streams(const uint16_t* X, const NarrowCopy* copy, const uint16_t* down, float* lo, const uint16_t* inject, float* inj,
                    int64_t T, int64_t N, int64_t K, void* room, size_t room_bytes, unsigned* counts, void* stream);

/// Tests only: every launch takes blocks of `rows` rows of X (16, 32 or 64; 0: the height that suits its width).
void narrow_block_rows(int rows);

}  // namespace basalt::prefill::v70
