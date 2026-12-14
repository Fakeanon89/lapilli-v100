// src/prefill/direct_product_v70.cu - see include/basalt/prefill/direct_product_v70.hpp.
//
// The layout is the experts' kernel's (moe_v70.cu): four warps, one for each of the SM's schedulers, quad pairs of 4 x 4 sub-tiles of
// 8 x 8, two stages in shared memory.  A step's data goes to its stage during the step before.  What a global read costs is the lines it
// touches more than its bytes (a lane that reads a row of X alone, 16 bytes at a time: a quarter slower on a V100), so the lanes side by
// side take a step of a row between them.  And the eights of a step follow each other in a loop the compiler cannot unroll: it keeps the
// products' results behind one barrier, so a read it slips among them waits for every product sent.
#include "basalt/prefill/direct_product_v70.hpp"

#include "basalt/kernels/mma884.cuh"
#include "basalt/log.hpp"
#include "block_rows_v70.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <type_traits>

namespace basalt::prefill::v70 {
namespace {

// KERNEL: from here to the next such line, what the CPU emulator compiles too
using kernels::mma884;

constexpr int TT = 128;             // a block's rows of X, the product's rows
enum { Q8_0, NVFP4 };               // a matrix's blocks, as a template argument

// What a launch multiplies, and where its products go.
struct Launch {
    const uint16_t* X;                    // [T, K] fp16
    const uint8_t* W[kDirectMatrices];    // the matrices, one after the other
    float* Y[kDirectMatrices];
    int64_t ldy[kDirectMatrices];
    float scale[kDirectMatrices];
    int first[kDirectMatrices];           // a matrix's first tile among the launch's (INT_MAX: there is no such matrix)
    int T, K, tiles, side;                // the tiles of weight rows; the tiles of rows of X that run side by side
};

// A stage's place for eight values (16 bytes) of a row, c the number of the eight: a row's KS values lie together, the eights changing places
// with the row.  Shared memory serves eight lanes' 16 bytes a cycle when they lie in different banks: lanes 0-7 of a fragment read are rows
// 0-3 of two quad pairs, whose eights of rows differ by one.
template <int KS>
__device__ __forceinline__ unsigned twist(int r) {
    return (KS == 32 ? ((r >> 1) & 1) | ((r >> 2) & 2) : (r & 3) | ((r >> 1) & 4)) << 4;
}
template <int KS>
__device__ __forceinline__ uint4* at(unsigned char* side, int r, int c) {
    return reinterpret_cast<uint4*>(side + r * KS * 2 + ((c << 4) ^ twist<KS>(r)));
}

// The products of KS values of K: rows of X 8 (p + 4 i) .. + 7 by weight rows 8 (w + 4 j) .. + 7, i < NI, j < NJ, for quad pair p of warp w;
// `a`, `b`: the lane's first ones, `ta`, `tb`: their twists.
template <int NI, int NJ, int KS>
__device__ __forceinline__ void products(float (&acc)[4][NJ][8], const unsigned char* a, const unsigned char* b, unsigned ta, unsigned tb) {
    unsigned c = 0;
    kept(c);   // a real loop: unrolled, reads slip among the products, and each waits for every product sent
#pragma unroll 1
    for (; c < KS * 2; c += 16) {
        const uint4* const pa = reinterpret_cast<const uint4*>(a + (c ^ ta));
        const uint4* const pb = reinterpret_cast<const uint4*>(b + (c ^ tb));
        uint4 A[NI], B[NJ];
#pragma unroll
        for (int i = 0; i < NI; ++i) A[i] = pa[i * 32 * (KS / 8)];
#pragma unroll
        for (int j = 0; j < NJ; ++j) B[j] = pb[j * 32 * (KS / 8)];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int i = 0; i < NI; ++i) mma884(acc[i][j], h ? A[i].z : A[i].x, h ? A[i].w : A[i].y, h ? B[j].z : B[j].x, h ? B[j].w : B[j].y);
    }
}

// KS values of a lane's weight row: on their way, then as fp16.
template <int FORM, int KS>
struct Weights {
    static constexpr int VALUES = FORM == NVFP4 ? 64 : 32, BYTES = FORM == NVFP4 ? 36 : 34, NB = KS / VALUES;   // a block's, and a step's blocks
    std::conditional_t<FORM == NVFP4, Fp4Row, Row> row;
    uint4 v[NB][3];
    __device__ __forceinline__ void load(int i) {
#pragma unroll
        for (int h = 0; h < NB; ++h) row.load(NB * i + h, v[h]);
    }
    template <class Put>
    __device__ __forceinline__ void give(int i, const Put& put) const {   // put(c, the c-th eight values)
#pragma unroll
        for (int h = 0; h < NB; ++h) {
            uint4 o[VALUES / 8];
            row.values(NB * i + h, v[h], o);
#pragma unroll
            for (int c = 0; c < VALUES / 8; ++c) put(h * (VALUES / 8) + c, o[c]);
        }
    }
};

// Half a block of NVFP4 a step: a block is read on even steps, and stays for the odd one after.
template <>
struct Weights<NVFP4, 32> {
    static constexpr int VALUES = 64, BYTES = 36;
    Fp4Row row;
    uint4 v[3];
    __device__ __forceinline__ void load(int i) {
        if ((i & 1) == 0) row.load(i >> 1, v);
    }
    template <class Put>
    __device__ __forceinline__ void give(int i, const Put& put) const {
        uint4 o[4];
        row.half(i >> 1, i & 1, v, o);
#pragma unroll
        for (int c = 0; c < 4; ++c) put(c, o[c]);
    }
};

// What a block multiplies: its first row of X and how many there are, a matrix and the first of its weight rows.
struct Place {
    int t0, n, m, f0;
};
template <int FB>
__device__ __forceinline__ Place place(const Launch& q, int block) {
    const int tt = (q.T + TT - 1) / TT, set = block / (q.side * q.tiles), wide = min(q.side, tt - set * q.side);
    const int in = block - set * q.side * q.tiles, f = in / wide;   // blocks side by side take the same weight rows: the caches serve them once
    Place c;
    c.t0 = (set * q.side + in - f * wide) * TT;
    c.n = min(TT, q.T - c.t0);
    c.m = f >= q.first[2] ? 2 : f >= q.first[1] ? 1 : 0;
    c.f0 = (f - (c.m == 2 ? q.first[2] : c.m == 1 ? q.first[1] : 0)) * FB;
    return c;
}
template <class V>
__device__ __forceinline__ V of(const V (&v)[kDirectMatrices], int m) { return m == 2 ? v[2] : m == 1 ? v[1] : v[0]; }

// A block multiplies 128 rows of X by FB weight rows, KS values of K a step; an SM holds two.
template <int FORM, int FB, int KS>
__global__ void __launch_bounds__(128, 2) direct_kernel(const Launch q) {
    extern __shared__ __align__(16) unsigned char sm[];
    constexpr int NJ = FB / 32, SIDE = TT * KS * 2, STAGE = SIDE + FB * KS * 2;   // X's rows, then the weights'
    constexpr int PER = KS / 8, SET = 32 / PER;   // the lanes that read a step of a row of X between them, and the rows a read takes
    using Step = Weights<FORM, KS>;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, p = (lane >> 2) & 3, ab = kernels::mma884_ab_index(lane), K = q.K;
    const Place at_first = place<FB>(q, blockIdx.x);
    const int n = at_first.n, ni = (n + 31) / 32;

    // warp w brings 32 of X's rows, and the last FB / 32 warps 32 weight rows each, a row a lane
    const int wb = w - (4 - NJ), x0 = 32 * w + lane / PER, xc = lane % PER, wl = 32 * max(wb, 0) + row_of(lane);
    const bool brings = NJ == 4 || wb >= 0;
    const uint4* const xp = reinterpret_cast<const uint4*>(q.X + (int64_t) (at_first.t0 + x0) * K) + xc;
    Step weights = {};
    weights.row.start(of(q.W, at_first.m) + (int64_t) (at_first.f0 + wl) * (K / Step::VALUES * Step::BYTES));
    uint4 xr[PER] = {};
    const auto load = [&](int i) {
        if (brings) weights.load(i);
#pragma unroll
        for (int g = 0; g < PER; ++g)   // (a row past the last one is not read: its products are not kept)
            if (x0 + SET * g < n) xr[g] = __ldg(xp + (int64_t) g * (SET * K / 8) + PER * i);
    };
    const auto put = [&](int i, unsigned char* st) {
#pragma unroll
        for (int g = 0; g < PER; ++g) *at<KS>(st, x0 + SET * g, xc) = xr[g];
        if (brings) weights.give(i, [&](int c, const uint4& eight) { *at<KS>(st + SIDE, wl, c) = eight; });
    };
    const unsigned ta = twist<KS>(8 * p + ab), tb = twist<KS>(8 * w + ab);
    unsigned a_at = (8 * p + ab) * KS * 2, b_at = SIDE + (8 * w + ab) * KS * 2;   // where a stage has the lane's first ones
    kept(a_at);
    kept(b_at);
    float acc[4][NJ][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;

    const int steps = K / KS;
    load(0);
#pragma unroll 1
    for (int i = 0; i <= steps; ++i) {   // step i goes to its stage, which step i - 2 has left; the products are step i - 1's
        if (i < steps) put(i, sm + (i & 1) * STAGE);
        if (i + 1 < steps) load(i + 1);
        if (i > 0) {
            const unsigned char* const st = sm + ((i - 1) & 1) * STAGE;
            if (ni == 4) products<4, NJ, KS>(acc, st + a_at, st + b_at, ta, tb);
            else if (ni == 3) products<3, NJ, KS>(acc, st + a_at, st + b_at, ta, tb);
            else if (ni == 2) products<2, NJ, KS>(acc, st + a_at, st + b_at, ta, tb);
            else products<1, NJ, KS>(acc, st + a_at, st + b_at, ta, tb);
        }
        __syncthreads();
    }

    // Accumulator e of sub-tile (i, j): row 8 (p + 4 i) + ct + (e & 2) of X, weight row 8 (w + 4 j) + (e & 4) + (lane & 2) + (e & 1).  The
    // block's number is read again, and its place worked out anew: nothing of it is held in registers through the products.
    unsigned again;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(again));
    const Place c = place<FB>(q, (int) again);
    const int ct = (lane & 1) + 4 * (lane >> 4);
    const int64_t ldy = of(q.ldy, c.m);
    const float scale = of(q.scale, c.m);
    float* const y = of(q.Y, c.m) + (int64_t) c.t0 * ldy + c.f0 + 8 * w + (lane & 2);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int d = 0; d < 2; ++d) {
            const int t = 8 * (p + 4 * i) + ct + 2 * d;
            if (t < c.n)
#pragma unroll
                for (int j = 0; j < NJ; ++j)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        *reinterpret_cast<float2*>(y + (int64_t) t * ldy + 32 * j + 4 * h) = make_float2(scale * acc[i][j][4 * h + 2 * d], scale * acc[i][j][4 * h + 2 * d + 1]);
        }
}
// KERNEL: end

struct Tile {
    const char* name;
    Blocks form;
    void (*kernel)(Launch);
    int rows, step, smem;
};
template <int FORM, int FB, int KS>
Tile tile(const char* name) {
    constexpr int smem = 2 * (TT + FB) * KS * 2;
    static_assert(smem <= 48 * 1024, "two blocks an SM, and what a launch is given without asking");
    return {name, FORM == NVFP4 ? Blocks::NVFP4 : Blocks::Q8_0, direct_kernel<FORM, FB, KS>, FB, KS, smem};
}
// of each kind of blocks, the large tile then the small one (direct_tile).  (A large tile of 64 values a step, with an SM to itself, is
// slower from 256 rows on: a block alone keeps the tensor cores busy two thirds of the time.)
const Tile kTiles[] = {
    tile<Q8_0, 128, 32>("Q8_0, 128 weight rows"),
    tile<Q8_0, 64, 64>("Q8_0, 64 weight rows"),
    tile<NVFP4, 128, 32>("NVFP4, 128 weight rows"),
    tile<NVFP4, 64, 64>("NVFP4, 64 weight rows"),
};

}  // namespace

int direct_tiles() { return (int) (sizeof kTiles / sizeof kTiles[0]); }
const char* direct_tile_name(int t) { return kTiles[t].name; }
Blocks direct_tile_blocks(int t) { return kTiles[t].form; }
int direct_tile_rows(int t) { return kTiles[t].rows; }

// The small tile as long as it leaves each of the 80 SMs two blocks at most, where a launch ends soonest (timed on the matrices of three
// models, both kinds of blocks, at 1 to 2,048 rows); past that the large one, which does more products for what it brings.
int direct_tile(Blocks form, const DirectMatrix* m, int count, int64_t T) {
    const int large = form == Blocks::NVFP4 ? 2 : 0, small = large + 1;
    int64_t tiles = 0;
    bool whole = true;
    for (int i = 0; i < count; ++i) {
        tiles += m[i].N / kTiles[small].rows;
        whole = whole && m[i].N % kTiles[large].rows == 0;
    }
    return !whole || (T + TT - 1) / TT * tiles <= 160 ? small : large;
}

bool direct_takes(int t, const uint16_t* X, const DirectMatrix* m, int count, int64_t K) {
    const auto on = [](const void* p, uintptr_t bytes) { return reinterpret_cast<uintptr_t>(p) % bytes == 0; };
    bool takes = count > 0 && count <= kDirectMatrices && K > 0 && K % std::max(kTiles[t].step, kTiles[t].form == Blocks::NVFP4 ? 64 : 32) == 0 && on(X, 16);
    for (int i = 0; takes && i < count; ++i)
        takes = m[i].N > 0 && m[i].N % kTiles[t].rows == 0 && on(m[i].W, 4) && on(m[i].Y, 8) && m[i].ldy >= m[i].N && m[i].ldy % 2 == 0;
    return takes;
}

void direct_product(int t, const uint16_t* X, const DirectMatrix* m, int count, int64_t T, int64_t K, void* stream) {
    if (T <= 0) return;
    const Tile& v = kTiles[t];
    Launch q = {};
    q.X = X;
    for (int i = 0; i < kDirectMatrices; ++i) {
        q.first[i] = i < count ? q.tiles : INT_MAX;
        if (i >= count) continue;
        q.W[i] = static_cast<const uint8_t*>(m[i].W);
        q.Y[i] = m[i].Y;
        q.ldy[i] = m[i].ldy;
        q.scale[i] = m[i].scale;
        q.tiles += (int) (m[i].N / v.rows);
    }
    q.T = (int) T;
    q.K = (int) K;
    const int64_t tt = (T + TT - 1) / TT;
    // as many tiles of X side by side as leave their rows in L2 (a V100's 6 MB) until every weight row has passed: the weights are read again
    // for each such set, which costs less than X would, four times their size or twice
    q.side = (int) std::clamp<int64_t>((int64_t) 2600000 / (TT * K * 2), 1, tt);
    v.kernel<<<(unsigned) (tt * q.tiles), 128, v.smem, (cudaStream_t) stream>>>(q);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "prompt product (V100, %s): %s", v.name, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::prefill::v70
