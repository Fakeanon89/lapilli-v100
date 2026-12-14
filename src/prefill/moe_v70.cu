// src/prefill/moe_v70.cu - see include/basalt/prefill/moe_v70.hpp.
//
// A block multiplies a tile of 128 weight rows by up to 128 activation rows, 32 values of K a step. Its four warps run on the
// SM's four schedulers and two blocks share an SM, so one block's loads pass behind the other's products. A quad pair owns
// 4 x 4 sub-tiles of 8 x 8 (mma884.cuh): its fragments are read once for four products each, and the sixteen chains are
// independent, so no product waits for the one before. A step's data is loaded into registers before the products of the step
// before it, and goes to the other of two stages after them.
#include "basalt/prefill/moe_v70.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/mma884.cuh"
#include "basalt/log.hpp"
#include "moe_v70_rows.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::prefill::v70 {
namespace {

using kernels::mma884;

constexpr int TILE = 128, KS = 32, STAGE = 2 * TILE * KS * 2;   // a stage: the weight rows, then the activation rows
constexpr int SMEM = 2 * STAGE;
// The hidden rows are carried 64 times smaller: they hold up to four million. The weights are SCALE times their values
// (moe_v70_rows.cuh); both are powers of two, so nothing is rounded by them.
constexpr float HIDDEN = 0.015625f;

void ck(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "prompt experts (V100): %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Args {
    const uint8_t* blob[kMaxExperts];
    int32_t row[kMaxExperts];        // an expert's first row, of the layer's
    int32_t hrow[kMaxExperts];       // and of the hidden rows, which hold the group's one after the other
    uint16_t rows[kMaxExperts];      // how many
    uint16_t tile0[kMaxExperts];     // its first tile of rows
    const uint16_t* x;
    const int32_t* src;
    void* out;
    size_t at[2], tail;              // in a blob: gate, or down, and up; its {gate, up, down} factors, 0: none
    int n, cols, out_cols, wtiles;   // experts; the product's sizes
    int type[2], stride[2];          // of those two matrices' rows
    float scale[2];                  // their products' factor
};
static_assert(sizeof(Args) <= 4096, "a kernel's parameters");

// Chunk c (eight values, 16 bytes) of row r in a stage. Shared memory serves eight lanes' 16 bytes a cycle when they lie in
// different banks: lanes 0-7 of a fragment read are rows 0-3 of two quad pairs, whose blocks of eight rows differ by one, so the
// chunk is XORed with the row's bits 1 and 3.
__device__ __forceinline__ int at(int r, int c) { return r * 64 + ((c ^ (((r >> 1) & 1) | ((r >> 2) & 2))) << 4); }
// the weight row of a lane among its warp's 32: lanes 0-7 write to different banks too (bits 2 and 3 change places)
__device__ __forceinline__ int row_of(int lane) { return (lane & 19) | (lane & 4) << 1 | (lane & 8) >> 1; }

// the products of one step for the warp's NC first column blocks: A[i], B[j] hold eight values of K of the quad pair's rows
template <int NC>
__device__ __forceinline__ void products(float (&acc)[4][4][8], const unsigned char* st, int w, int p, int ab) {
    for (int c = 0; c < 4; ++c) {
        uint4 A[4], B[NC];
#pragma unroll
        for (int i = 0; i < 4; ++i) A[i] = *reinterpret_cast<const uint4*>(st + at(8 * (p + 4 * i) + ab, c));
#pragma unroll
        for (int j = 0; j < NC; ++j) B[j] = *reinterpret_cast<const uint4*>(st + STAGE / 2 + at(8 * (w + 4 * j) + ab, c));
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < NC; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    mma884(acc[i][j], h ? A[i].z : A[i].x, h ? A[i].w : A[i].y, h ? B[j].z : B[j].x, h ? B[j].w : B[j].y);
    }
}

// TY: the weights' format, or ANY_TYPE: gate and up have their own (Args::type)
template <int TY, bool DOWN>
__global__ void __launch_bounds__(TILE, 2) moe_v70_kernel(Args a) {
    extern __shared__ __align__(16) unsigned char sm[];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, p = (lane >> 2) & 3, ab = kernels::mma884_ab_index(lane);
    const int wt = blockIdx.x % a.wtiles, t = blockIdx.x / a.wtiles;   // neighbours share their activation rows
    int q = 0;
    for (int s = 128; s > 0; s >>= 1)
        if (q + s < a.n && t >= a.tile0[q + s]) q += s;   // the last expert whose first tile is not past this one
    const int in = (t - a.tile0[q]) * TILE, n = min(TILE, a.rows[q] - in);   // the tile's first row in the expert's
    const int r0 = a.row[q] + in, h0 = a.hrow[q] + in;
    const int nc = min(4, max(0, ((n + 7) / 8 - w + 3) / 4));   // the warp's column blocks w, w + 4, w + 8, w + 12 that hold rows

    Row<TY> wr;   // the tile's rows: 128 of down; 64 of gate, then 64 of up
    const int wl = row_of(lane);
    if constexpr (DOWN) wr.p = a.blob[q] + a.at[0] + (size_t) (TILE * wt + 32 * w + wl) * a.stride[0];
    else wr.p = a.blob[q] + a.at[w >> 1] + (size_t) (TILE / 2 * wt + 32 * (w & 1) + wl) * a.stride[w >> 1];
    if constexpr (TY == ANY_TYPE) wr.type = a.type[w >> 1];
    const uint16_t* xp[4];   // lane >> 2: the row (of eight), lane & 3: its chunk of the step
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int r = 32 * w + 8 * g + (lane >> 2);
        xp[g] = r >= n ? nullptr : a.x + (int64_t) (DOWN ? h0 + r : a.src[r0 + r]) * a.cols + 8 * (lane & 3);
    }
    uint4 xv[4];
    const auto load = [&](int i) {
        wr.load(i);
#pragma unroll
        for (int g = 0; g < 4; ++g) xv[g] = xp[g] ? *reinterpret_cast<const uint4*>(xp[g] + KS * i) : uint4{0, 0, 0, 0};
    };

    float acc[4][4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;

    const int steps = a.cols / KS;
    load(0);
    for (int i = 0; i < steps; ++i) {
        unsigned char* st = sm + (i & 1) * STAGE;
#pragma unroll
        for (int g = 0; g < 4; ++g)
            *reinterpret_cast<uint4*>(st + STAGE / 2 + at(32 * w + 8 * g + (lane >> 2), lane & 3)) = xv[g];
        wr.give(i, [&](const uint4 (&o)[4]) {
#pragma unroll
            for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4*>(st + at(32 * w + wl, c)) = o[c];
        });
        __syncthreads();
        if (i + 1 < steps) load(i + 1);
        switch (nc) {
            case 4: products<4>(acc, st, w, p, ab); break;
            case 3: products<3>(acc, st, w, p, ab); break;
            case 2: products<2>(acc, st, w, p, ab); break;
            case 1: products<1>(acc, st, w, p, ab); break;
            default: break;
        }
    }
    __syncthreads();

    // accumulator e of sub-tile (i, j): weight row 8 (p + 4 i) + cr + (e & 2), activation row 8 (w + 4 j) + cc + (e & 4) + (e & 1)
    const int cr = (lane & 1) + 4 * (lane >> 4), cc = lane & 2;
    const float* tail = a.tail ? reinterpret_cast<const float*>(a.blob[q] + a.tail) : nullptr;
    if constexpr (!DOWN) {   // h = silu(gate) up, through shared memory as [row, feature]
        __half* s = reinterpret_cast<__half*>(sm);
        const float fg = tail ? a.scale[0] * tail[0] : a.scale[0], fu = tail ? a.scale[1] * tail[1] : a.scale[1];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float g = acc[i][j][e] * fg, u = acc[i + 2][j][e] * fu;
                    const float v = g / (1.0f + __expf(-g)) * u * HIDDEN;
                    s[(8 * (w + 4 * j) + cc + (e & 4) + (e & 1)) * 64 + 8 * (p + 4 * i) + cr + (e & 2)] =
                        __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
                }
        __syncthreads();
        uint16_t* out = static_cast<uint16_t*>(a.out) + (int64_t) h0 * a.out_cols + TILE / 2 * wt;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int r = 32 * w + 4 * g + (lane >> 3), c = lane & 7;
            if (r < n)
                *reinterpret_cast<uint4*>(out + (int64_t) r * a.out_cols + 8 * c) = reinterpret_cast<const uint4*>(sm)[r * 8 + c];
        }
    } else {   // 64 activation rows at a time: 128 fp32 values each
        float* s = reinterpret_cast<float*>(sm);
        float* out = static_cast<float*>(a.out) + (int64_t) r0 * a.out_cols + TILE * wt;
        const float f = tail ? a.scale[0] * tail[2] : a.scale[0];   // 1 for a GGUF format
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (n > 64 * half) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j)
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            s[(8 * (w + 4 * j) + cc + (e & 4) + (e & 1)) * 128 + 8 * (p + 4 * i) + cr + (e & 2)] = acc[i][j + 2 * half][e] * f;
                __syncthreads();
#pragma unroll
                for (int g = 0; g < 16; ++g) {   // a warp writes a row's 512 bytes
                    const int r = 16 * w + g;
                    if (64 * half + r < n)
                        *reinterpret_cast<uint4*>(out + (int64_t) (64 * half + r) * a.out_cols + 4 * lane) =
                            reinterpret_cast<const uint4*>(sm)[r * 32 + lane];
                }
                __syncthreads();
            }
        }
    }
}

// mmq::quantize's rows: blocks of 128 values, {fp16 scale, fp16 sum} for each 32 of them, then the int8 codes; block b of
// row r is the (b rows + r)-th. A warp takes a block.
__global__ void activations_kernel(const uint8_t* __restrict__ q8, uint16_t* __restrict__ out, int rows, int bpr) {
    const int64_t i = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31, r = (int) (i / bpr), b = (int) (i % bpr);
    if (r >= rows) return;
    const unsigned* p = reinterpret_cast<const unsigned*>(q8 + ((int64_t) b * rows + r) * 144);
    const unsigned ds = p[lane / 8];
    uint2 v = rows::times4(p[4 + lane] ^ 0x80808080u, rows::less(128), rows::lo2(ds));   // the codes biased by 128
    if ((ds & 0x7FFFu) > 0x6007u) {   // 127 times the scale is past fp16's end (no model's activations are): saturated, not inf
        const auto sat = [](unsigned h) { return (h & 0x7C00u) == 0x7C00u ? (h & 0x8000u) | 0x7BFFu : h; };
        v = {sat(v.x & 0xFFFFu) | sat(v.x >> 16) << 16, sat(v.y & 0xFFFFu) | sat(v.y >> 16) << 16};
    }
    *reinterpret_cast<uint2*>(out + ((int64_t) r * bpr + b) * 128 + 4 * lane) = v;
}

template <bool DOWN>
void launch(const Args& a, unsigned blocks, cudaStream_t s) {
    const auto go = [&](auto k) { k<<<blocks, TILE, SMEM, s>>>(a); };
    if constexpr (!DOWN)
        if (a.type[0] != a.type[1]) {
            go(moe_v70_kernel<ANY_TYPE, DOWN>);
            ck("gate and up of two formats");
            return;
        }
    switch (a.type[0]) {
#define V70_LAUNCH(T) case T: go(moe_v70_kernel<T, DOWN>); break;
        V70_FORMATS(V70_LAUNCH)
#undef V70_LAUNCH
        default: basalt::log::error("basalt", "prompt experts (V100): no kernel for ggml type %d", a.type[0]); std::exit(1);
    }
    ck(DOWN ? "down" : "gate and up");
}

}  // namespace

bool supported(int gu_type, int d_type, int embd, int ff, int up_type) {
    return row_bytes(gu_type, embd) > 0 && (up_type < 0 || row_bytes(up_type, embd) > 0) && row_bytes(d_type, ff) > 0 && ff % (TILE / 2) == 0 &&
           embd % TILE == 0;
}

void activations(const void* q8, int64_t rows, int64_t cols, uint16_t* out, void* stream) {
    const int64_t blocks = rows * (cols / 128);
    if (blocks <= 0) return;
    activations_kernel<<<(unsigned) ((blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>((const uint8_t*) q8, out, (int) rows, (int) (cols / 128));
    ck("activations");
}

void experts(const Group& g, const uint16_t* x, const int32_t* src, uint16_t* h, float* out, void* stream) {
    Args a{};
    int tiles = 0, rows = 0;
    for (int q = 0; q < g.n; ++q) {
        a.blob[q] = g.blob[q];
        a.row[q] = g.row[q];
        a.hrow[q] = rows;
        a.rows[q] = (uint16_t) g.rows[q];
        a.tile0[q] = (uint16_t) tiles;
        rows += g.rows[q];
        tiles += (g.rows[q] + TILE - 1) / TILE;
    }
    if (rows == 0) return;
    a.n = g.n;
    a.tail = g.tail_at;
    a.x = x;
    a.src = src;
    a.out = h;
    a.at[1] = g.up_at;
    a.cols = g.embd;
    a.out_cols = g.ff;
    a.wtiles = g.ff / (TILE / 2);
    a.type[0] = g.gu_type;
    a.type[1] = g.up_type < 0 ? g.gu_type : g.up_type;
    for (int k = 0; k < 2; ++k) {
        a.stride[k] = row_bytes(a.type[k], g.embd);
        a.scale[k] = 1.0f / weight_scale(a.type[k]);
    }
    launch<false>(a, (unsigned) (tiles * a.wtiles), (cudaStream_t) stream);
    a.x = h;
    a.src = nullptr;
    a.out = out;
    a.at[0] = g.down_at;
    a.cols = g.ff;
    a.out_cols = g.embd;
    a.wtiles = g.embd / TILE;
    a.type[0] = a.type[1] = g.d_type;
    a.stride[0] = a.stride[1] = row_bytes(g.d_type, g.ff);
    a.scale[0] = a.scale[1] = 1.0f / (weight_scale(g.d_type) * HIDDEN);
    launch<true>(a, (unsigned) (tiles * a.wtiles), (cudaStream_t) stream);
}

}  // namespace basalt::prefill::v70
