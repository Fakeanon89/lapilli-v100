// include/basalt/kernels/lora.hpp - adapters' B (A x) added to a product's output rows, a mix of adapters per row.
//
// Two launches serve a group of matrices that read the same input x (q, k and v; gate and up):
//   down  h[t][m][j] = force(t, m) x sum_k x[t][k] A[j][k], for the adapter in slot m of row t's mix
//   up    y[t][i] += sum over the row's slots m, in order, of unscale(m) x sum_j B[i][j] h[t][m][r0 + j]   (each output y)
// A is an adapter's stack of every pair that reads x (rank rows of k each, a pair's rows padded with zero rows to a multiple
// of 8); B is one output's pair (n rows of rank, padded with zero columns to a multiple of 8); both FP16, scaled by powers of
// two that `unscale` gives back (basalt/lora/pack.hpp). x is FP32, BF16 or FP16; h and y are FP32. The force of an adapter in
// a row and the adapters a row mixes are read from device memory when the kernels run, so a captured graph takes each
// replay's.
//
// A row's bits (rule "C"). Every value of a row comes out of one fixed sequence of operations on that row's x, its mix and the
// matrices, whatever the other rows of the window, their number or the row's place among them:
//   S    = (((0 + c_0) + c_1) + ...) over the chunks of 512 inputs, in order
//   c    = a fixed tree over 32 partial sums (pairs 16 apart, then 8, 4, 2, 1); partial L holds inputs 512 c + 16 L .. + 15,
//          multiplied and added in order by fused multiply-adds from 0 (inputs past k add nothing)
//   h    = force x S
//   u    = sum_j B[i][j] h[j], in order of j, by fused multiply-adds from 0
//   tot  = (((0 + unscale_0 u_0) + unscale_1 u_1) + ...) over the row's slots, in order
//   y    = y + tot, one rounding
// A row without an adapter on an output is neither read nor written there, and its h is not written.
#pragma once

#include <cstdint>

namespace basalt::kernels::lora {

constexpr int kAdapters = 8;   ///< adapters one launch addresses
constexpr int kMixed = 4;      ///< adapters one row mixes
constexpr int kOuts = 4;       ///< outputs one `up` launch writes

/// A row's adapters, in device memory (a window's rows one after the other): who[m] an adapter's number, in increasing
/// order, then -1; scale[m] its force. A row whose who[0] is -1 has none.
struct Mix {
    int8_t who[kMixed];
    float scale[kMixed];
};
static_assert(sizeof(Mix) == 20, "Mix is 20 bytes on host and device");

/// How the input rows are stored.
enum class X : int { F32 = 0, BF16 = 1, F16 = 2 };

/// The adapters of a group: the same list, in the same order, for `down` and `up`.
struct Down {
    int n = 0;                          ///< adapters below, in increasing number
    int id[kAdapters] = {};             ///< their numbers (Mix::who)
    const uint16_t* a[kAdapters] = {};  ///< FP16 [rank][k], row-major, 16-byte aligned
    int rank[kAdapters] = {};           ///< a multiple of 8, at most `hr`
};

/// One output of a group: y[t * ldy + i], i < n (a part of a matrix's rows: y and n of that part).
struct Out {
    float* y = nullptr;
    int64_t ldy = 0;
    int n = 0;
    const uint16_t* b[kAdapters] = {};  ///< per adapter of the list: FP16 [n][rank], row-major, 16-byte aligned; null: it
                                        ///< does not change this output
    int rank[kAdapters] = {};           ///< multiples of 8
    int r0[kAdapters] = {};             ///< where this output's values start in the adapter's h (a multiple of 8)
    float unscale[kAdapters] = {};
};

struct Up {
    int n = 0;                          ///< Down's list
    int id[kAdapters] = {};
    int nout = 0;
    Out out[kOuts];
};

/// h of the rows that use one of the list's adapters: h[(t * kMixed + m) * hr + j] for j < that adapter's rank. x rows are
/// x + t * ldx (16-byte aligned, ldx a multiple of 16 bytes); k a positive multiple of 8; hr a multiple of 8. `stream`: a
/// cudaStream_t.
void down(const Down& d, X form, const void* x, int64_t ldx, int k, int rows, const Mix* mix, float* h, int hr, void* stream);

/// Every output of `u`, from `down`'s h (the same rows, mix and hr). The outputs do not overlap h or one another.
void up(const Up& u, int rows, const Mix* mix, const float* h, int hr, void* stream);

}  // namespace basalt::kernels::lora
