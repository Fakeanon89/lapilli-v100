// src/prefill/narrow_product_v70.cu - see include/basalt/prefill/narrow_product_v70.hpp.
//
// A block multiplies up to 64 rows of X by 64 weight rows, over one stream of K.  Its four warps, one for each of the SM's schedulers, hold
// the same 64 x 64 outputs, each over its own quarter of the stream: none waits for another before the end, where the quarters are added.
// A warp's quad pairs take 32 rows by 32 weight rows each.  Shared memory is only the way from the lanes that read a row to those that
// multiply by it: 32 values of K at a time, the next 32 already on their way to the registers.
#include "basalt/prefill/narrow_product_v70.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/mma884.cuh"
#include "basalt/log.hpp"
#include "block_rows_v70.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::prefill::v70 {
namespace {

// KERNEL: from here to the next such line, what the CPU emulator compiles too
using kernels::mma884;

constexpr int FB = 64;                  // a block's weight rows, and its rows of X at most
constexpr int KS = 32;                  // values of K a step: what one scale of an 8-bit row covers
constexpr int EIGHT = 8 * KS * 2 + 32;  // a step's values of eight rows in shared memory, as fp16
constexpr int SIDE = FB / 8 * EIGHT;    // of 64
constexpr int FOUR = KS / 8 * 128;      // and of the injections' eight (four; the others' products are not kept)
constexpr int PART = 9 * 128;           // the float4 a block leaves of its stream's sums: eight a thread, and the injections'

// What a launch multiplies, and where its outputs go.
struct Launch {
    const uint4* X;          // [T, K] fp16, 16 bytes a word
    const void* W[2];        // a matrix or two of one form, `tiles` times 64 rows each
    const uint16_t* scales;  // an 8-bit copy's, `srow` a row
    float* Y[2];
    const uint2* four;       // bf16 [4, K]: the injections' rows, or null, and their outputs
    float* inj;
    float4* room;            // the streams' sums
    unsigned* counts;        // the streams done of each tile
    int64_t ldy;
    int64_t eight, sixteen;  // bytes: eight rows of X (of fp16 weights too, and sixteen of an 8-bit copy's), and sixteen rows of scales
    int T, K, rows, tiles, srow, streams;
};

// Two outputs side by side, in one store.
__device__ __forceinline__ void store2(float* to, float a, float b) { *reinterpret_cast<double*>(to) = __hiloint2double(__float_as_int(b), __float_as_int(a)); }

// The place of eight values (16 bytes) of a row in a step's stage, c the number of the eight.  Shared memory serves eight lanes' 16 bytes a
// cycle when they lie in different banks: lanes 0-7 of a fragment read are rows 0-3 of two quad pairs, whose eights of rows differ by one.
// So rows 2 and 3 of four have their eights the other way round two by two (`twist`), and each eight rows lie 32 bytes further on.
__device__ __forceinline__ unsigned twist(int r) { return (r & 2) << 3; }
__device__ __forceinline__ uint4* at(unsigned char* side, int r, int c) {
    return reinterpret_cast<uint4*>(side + (r >> 3) * EIGHT + (r & 7) * KS * 2 + ((c << 4) ^ twist(r)));
}

// The address so many bytes on, worked out when it is asked for: the compiler would hold each of a lane's rows' through the products.
template <class E>
__device__ __forceinline__ const E* further(const E* p, int64_t bytes) {
    unsigned long long a = reinterpret_cast<unsigned long long>(p) + bytes;
    asm volatile("" : "+l"(a));
    return reinterpret_cast<const E*>(a);
}

// A lane's part of 64 rows on its way: load() asks for a step's values, put() leaves them as fp16.  What a read costs is the lines it
// touches more than its bytes: where a row's values lie together, lanes side by side take a step's between them.
struct HalfRows {                        // fp16 rows: four lanes a row, a lane 16 bytes of each of eight rows
    const uint4* base;
    uint4 v[8];
    __device__ __forceinline__ void start(const void* rows, const Launch&, int row, int K, int k0, int lane) {
        base = static_cast<const uint4*>(rows) + (int64_t) (row + (lane >> 2)) * (K / 8) + k0 / 8 + (lane & 3);
    }
    __device__ __forceinline__ void load(int i, const Launch& a, int lane, int n) {   // (a row past the n there are is not read: its products are not kept)
        const uint4* p = further(base, 64 * i);
#pragma unroll
        for (int g = 0; g < 8; ++g, p = further(p, a.eight))
            if ((lane >> 2) + 8 * g < n) v[g] = __ldg(p);
    }
    __device__ __forceinline__ void put(int, int, unsigned char* side, int lane) const {
#pragma unroll
        for (int g = 0; g < 8; ++g) *at(side, (lane >> 2) + 8 * g, lane & 3) = v[g];
    }
};
struct CopyRows {                        // an 8-bit copy's, int8 and an fp16 scale for 32: two lanes a row, a lane half of each of four
    const uint4* base;
    const uint16_t* scales;
    uint4 v[4];
    unsigned s[4];
    __device__ __forceinline__ void start(const void* rows, const Launch& a, int row, int K, int k0, int lane) {
        base = static_cast<const uint4*>(rows) + (int64_t) (row + (lane >> 1)) * (K / 16) + k0 / 16 + (lane & 1);
        scales = a.scales + (int64_t) (row + (lane >> 1)) * a.srow + k0 / KS;
    }
    __device__ __forceinline__ void load(int i, const Launch& a, int, int) {
        const uint4* p = further(base, 32 * i);
        const uint16_t* f = further(scales, 2 * i);
#pragma unroll
        for (int g = 0; g < 4; ++g, p = further(p, a.eight), f = further(f, a.sixteen)) {
            v[g] = __ldg(p);
            s[g] = __ldg(f);
        }
    }
    __device__ __forceinline__ void put(int, int, unsigned char* side, int lane) const {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const unsigned two = __byte_perm(s[g], 0, 0x1010);
            *at(side, (lane >> 1) + 16 * g, 2 * (lane & 1)) = eight(v[g].x ^ 0x80808080u, v[g].y ^ 0x80808080u, two);
            *at(side, (lane >> 1) + 16 * g, 2 * (lane & 1) + 1) = eight(v[g].z ^ 0x80808080u, v[g].w ^ 0x80808080u, two);
        }
    }
};
struct BlockRows {                       // ggml's Q8_0 blocks, 34 bytes, anywhere on 2: a lane two whole rows, 32 apart
    Row row;
    uint4 v[2][3];
    __device__ __forceinline__ void start(const void* rows, const Launch&, int r, int K, int k0, int lane) {
        row.start(static_cast<const uint8_t*>(rows) + (int64_t) ((r + row_of(lane)) * (K / KS) + k0 / KS) * 34);
    }
    __device__ __forceinline__ void load(int i, const Launch& a, int, int) {
#pragma unroll
        for (int g = 0; g < 2; ++g) row.load(g * a.K + i, v[g]);
    }
    __device__ __forceinline__ void put(int i, int K, unsigned char* side, int lane) const {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint4 o[4];
            row.values(g * K + i, v[g], o);
#pragma unroll
            for (int c = 0; c < 4; ++c) *at(side, row_of(lane) + 32 * g, c) = o[c];
        }
    }
};

enum { BLOCKS, HALVES, COPY };           // what a kernel reads its matrix from
template <int FORM> struct Form { using Rows = BlockRows; };
template <> struct Form<HALVES> { using Rows = HalfRows; };
template <> struct Form<COPY> { using Rows = CopyRows; };

// A step's products: the lane's quad pair's X rows 16 i .. + 7 (i < NI) by its weight rows 16 j .. + 7, from `a` and `b` on, twisted by
// `t`.  With `more`, the injections too, over eight of those rows: they lie from `ax` on, and the weights from `bx` on.
template <int NI, bool MORE>
__device__ __forceinline__ void products(float (&acc)[4][4][8], const unsigned char* a, const unsigned char* b, unsigned t,
                                         float (&accx)[8], bool more, const unsigned char* ax, const unsigned char* bx) {
    unsigned c = 0;
    kept(c);   // a real loop: unrolled, reads slip among the products, and each waits for every product sent
#pragma unroll 1
    for (; c < KS * 2; c += 16) {
        const uint4* const pa = reinterpret_cast<const uint4*>(a + (c ^ t));
        const uint4* const pb = reinterpret_cast<const uint4*>(b + (c ^ t));
        uint4 A[NI], B[4];
#pragma unroll
        for (int i = 0; i < NI; ++i) A[i] = pa[i * (2 * EIGHT / 16)];
#pragma unroll
        for (int j = 0; j < 4; ++j) B[j] = pb[j * (2 * EIGHT / 16)];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < NI; ++i) mma884(acc[i][j], h ? A[i].z : A[i].x, h ? A[i].w : A[i].y, h ? B[j].z : B[j].x, h ? B[j].w : B[j].y);
        if (MORE && more) {
            const uint4 x = *reinterpret_cast<const uint4*>(ax + (c ^ t)), w = *reinterpret_cast<const uint4*>(bx + c * 8);
            mma884(accx, x.x, x.y, w.x, w.y);
            mma884(accx, x.z, x.w, w.z, w.w);
        }
    }
}

// What a lane of a block has to do.
struct Place {
    int lane, w, p, ab;    // in its warp, the warp, the quad pair, and its row (or weight row) of eight
    int f, s, t0;          // 64 weight rows of those of the launch, a stream, the first row of X
    int tile;              // rows of X and weight rows: the streams' blocks of one add up
    int n, ni;             // the rows there are, the eights of them a quad pair takes
    int second, from;      // whether the weight rows are the second matrix's, and the first one of them
    int nx;                // the sixteen rows whose eight the quad pair has for the injections, over the first two tiles (one: for 32 rows)
    bool more;
};
__device__ __forceinline__ Place place(const Launch& q, int streams, unsigned block, unsigned thread) {
    Place c;
    c.lane = thread & 31;
    c.w = thread >> 5;
    c.p = (c.lane >> 2) & 3;
    c.ab = kernels::mma884_ab_index(c.lane);
    const unsigned over = block / (unsigned) q.tiles, high = streams == 1 ? over : over >> 2;
    c.f = block - over * q.tiles;
    c.s = streams == 1 ? 0 : over & 3;
    c.t0 = high * q.rows;
    c.tile = high * q.tiles + c.f;
    c.n = min(q.rows, q.T - c.t0);
    c.ni = c.n > 32 ? 4 : c.n > 16 ? 2 : 1;
    const int half = q.tiles >> 1;
    c.second = q.W[1] != nullptr && c.f >= half;
    c.from = 64 * (c.f - (c.second ? half : 0));
    c.nx = c.ni == 4 ? 2 * c.f + (c.p >> 1) : c.ni == 2 ? c.p >> 1 : 0;
    c.more = q.four != nullptr && c.f < (c.ni == 4 ? 2 : 1);
    return c;
}
// The block's and the thread's numbers read again: what follows from them is worked out anew, not held in registers through the products.
__device__ __forceinline__ uint2 numbers() {
    unsigned b, t;
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(b));
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
    return make_uint2(b, t);
}

// Block x: rows of X `rows` at a time, 64 weight rows after 64, stream by stream of K's STREAMS (0: as the launch says, 1 or 4).
template <int FORM, int STREAMS>
__global__ void __launch_bounds__(128, 2) narrow_kernel(const Launch q) {
    extern __shared__ __align__(16) unsigned char sm[];
    constexpr bool MORE = STREAMS != 1;
    const int streams = STREAMS != 0 ? STREAMS : q.streams;
    constexpr int STAGE = 2 * SIDE + (MORE ? FOUR : 0);   // a warp's: its rows of X, its weight rows, the injections'
    const Place c = place(q, streams, blockIdx.x, threadIdx.x);
    const int lane = c.lane, ni = c.ni, quarter = q.K >> (streams == 1 ? 2 : 4), steps = quarter / KS, k0 = (4 * c.s + c.w) * quarter;
    const bool more = MORE && c.more;

    // quad pair p: the eights p & 1 of every sixteen rows, by the eights p >> 1 of every sixteen weight rows
    const unsigned t = twist(c.ab);
    unsigned stage = c.w * STAGE, rows_at = stage + (c.p & 1) * EIGHT + c.ab * KS * 2, weights_at = stage + SIDE + (c.p >> 1) * EIGHT + c.ab * KS * 2;
    kept(stage);
    kept(rows_at);
    kept(weights_at);
    unsigned char *const st = sm + stage, *const a = sm + rows_at, *const b = sm + weights_at;

    HalfRows x = {};
    typename Form<FORM>::Rows v = {};
    x.start(q.X, q, c.t0, q.K, k0, lane);
    v.start(c.second ? q.W[1] : q.W[0], q, c.from, q.K, k0, lane);
    uint2 four = {};   // bf16: four values of the row lane >> 3
    const int firstx = MORE ? (lane >> 3) * (q.K / 4) + k0 / 4 + (lane & 7) : 0;
    float acc[4][4][8], accx[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        accx[e] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j][e] = 0.0f;
    }
    const auto load = [&](int i) {
        x.load(i, q, lane, c.n);
        v.load(i, q, lane, FB);
        if (more) four = __ldg(q.four + firstx + 8 * i);
    };
    load(0);
#pragma unroll 1
    for (int i = 0; i < steps; ++i) {
        x.put(i, q.K, st, lane);
        v.put(i, q.K, st + SIDE, lane);
        if (more) {
            const unsigned l = numbers().y & 31;
            *reinterpret_cast<uint2*>(st + 2 * SIDE + ((l >> 1) & 3) * 128 + (l >> 3) * 16 + (l & 1) * 8) = make_uint2(kernels::f16_from_bf16_two(four.x), kernels::f16_from_bf16_two(four.y));
        }
        if (i + 1 < steps) load(i + 1);
        __syncwarp();   // what a lane wrote another reads (costs nothing: they run together; the products wait for each other too)
        const unsigned char *const ax = a + c.nx * 2 * EIGHT, *const bx = st + 2 * SIDE + c.ab * 16;
        if (ni == 4) products<4, MORE>(acc, a, b, t, accx, more, ax, bx);
        else if (ni == 2) products<2, MORE>(acc, a, b, t, accx, more, ax, bx);
        else products<1, MORE>(acc, a, b, t, accx, more, ax, bx);
    }

    // The quarters in order.  Accumulator e of sub-tile (i, j) is the same output in the four warps: row 8 (2 i + (p & 1)) + (lane & 1) +
    // (e & 2) + 4 (lane >> 4) of X, weight row 8 (2 j + (p >> 1)) + (e & 4) + (lane & 2) + (e & 1).  Each warp adds a fourth of them, eight rows
    // a quad pair a round, and the first two the injections'.  What a warp leaves goes to its own stage: another may still be at its products.
    const uint2 again = numbers();
    const Place d = place(q, streams, again.x, again.y);
    const int row = 8 * (d.p & 1) + (d.lane & 1) + 4 * (d.lane >> 4), last = MORE && d.more ? d.ni + 1 : d.ni;
    const auto pair = [&](int warp, int k) { return reinterpret_cast<float2*>(sm + warp * STAGE + k * 256) + d.lane; };
    const auto leave = [&](const float (&r)[4][8]) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int h = 0; h < 4; ++h) *pair(d.w, 4 * j + h) = make_float2(r[j][2 * h], r[j][2 * h + 1]);
    };
    float* const y = (d.second ? q.Y[1] : q.Y[0]) + d.t0 * q.ldy + d.from + 8 * (2 * d.w + (d.p >> 1)) + (d.lane & 2);
    const auto out = [&](int i, int u, float4 v) {   // the weight rows 4 u .. + 3 of the warp's eight, rows 16 i and 16 i + 2 further
        const int r = row + 16 * i;
        if (r < d.n) store2(y + r * q.ldy + 4 * u, v.x, v.y);
        if (r + 2 < d.n) store2(y + (r + 2) * q.ldy + 4 * u, v.z, v.w);
    };
    float4* const part = MORE ? q.room + (int64_t) (d.tile * streams) * PART + again.y : nullptr;   // the tile's first stream's
#pragma unroll 1
    for (int i = 0; i < last; ++i) {
        if (i == d.ni) {
            *pair(d.w, 0) = make_float2(accx[0], accx[1]);
            *pair(d.w, 4) = make_float2(accx[2], accx[3]);
        } else if (i == 0) leave(acc[0]);
        else if (i == 1) leave(acc[1]);
        else if (i == 2) leave(acc[2]);
        else leave(acc[3]);
        __syncthreads();
#pragma unroll 1
        for (int u = 0; u < (i == d.ni ? 1 : 2); ++u) {
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const float2 e = *pair(z, 4 * d.w + 2 * u), o = *pair(z, 4 * d.w + 2 * u + 1);
                v = z == 0 ? make_float4(e.x, e.y, o.x, o.y) : make_float4(v.x + e.x, v.y + e.y, v.z + o.x, v.w + o.y);
            }
            if (MORE && streams > 1) part[d.s * PART + (i == d.ni ? 8 : 2 * i + u) * 128] = v;
            else out(i, u, v);
        }
        __syncthreads();
    }
    if constexpr (MORE) {
        if (streams == 1) return;
        // the streams in order, by the block that finishes the tile's last
        __threadfence();
        __syncthreads();
        if (again.y == 0) *reinterpret_cast<unsigned*>(sm) = atomicAdd(q.counts + d.tile, 1u);
        __syncthreads();
        if (*reinterpret_cast<const unsigned*>(sm) != (unsigned) streams - 1) return;
        if (again.y == 0) q.counts[d.tile] = 0;
#pragma unroll 1
        for (int k = 0; k < 2 * d.ni + (d.more ? 1 : 0); ++k) {
            const int at_k = (k == 2 * d.ni ? 8 : k) * 128;
            float4 v = __ldcg(part + at_k);
#pragma unroll
            for (int z = 1; z < 4; ++z) {
                const float4 e = __ldcg(part + z * PART + at_k);
                v = make_float4(v.x + e.x, v.y + e.y, v.z + e.z, v.w + e.w);
            }
            if (k < 2 * d.ni) out(k >> 1, k & 1, v);
            else if (const int r = row + 16 * d.nx + 2 * d.w; d.w < 2 && r < d.n && (d.ni > 1 || d.p < 2)) store2(q.inj + 4 * (d.t0 + r) + (d.lane & 2), v.x, v.y);
        }
    }
}
// KERNEL: end

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "prompt product (V100, %s): %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
constexpr int64_t ONE = 4096;   // K of one stream at most: past it, a hyper-connection's four
bool on(const void* p, uintptr_t bytes) { return reinterpret_cast<uintptr_t>(p) % bytes == 0; }

// The rows of X a block takes: as few as still leave one block at most to each of the 80 SMs, where a small chunk ends soonest; 64 beyond,
// where a product costs least.  `across`: the blocks over the same rows.  (The bits do not follow it.)
int g_block_rows = 0;   // narrow_block_rows
int block_rows(int64_t T, int64_t across) {
    if (g_block_rows != 0) return g_block_rows;
    for (const int r : {16, 32})
        if ((T + r - 1) / r * across <= 80) return r;
    return 64;
}
template <int FORM, int STREAMS>
void launch(Launch q, void* stream, const char* what) {
    q.rows = block_rows(q.T, (int64_t) q.tiles * q.streams);
    q.eight = 16ll * q.K;
    q.sixteen = 32ll * q.srow;
    const unsigned blocks = (unsigned) ((q.T + q.rows - 1) / q.rows * q.tiles * q.streams);
    const size_t smem = 4 * (2 * SIDE + (STREAMS != 1 ? FOUR : 0));
    narrow_kernel<FORM, STREAMS><<<blocks, 128, smem, (cudaStream_t) stream>>>(q);
    check(what);
}

}  // namespace

void narrow_block_rows(int rows) { g_block_rows = rows; }

bool narrow_takes(int64_t N, int64_t K, int64_t ldy) {
    return N > 0 && N <= kNarrowRows && N % FB == 0 && K > 0 && K <= ONE && K % (4 * KS) == 0 && ldy >= N && ldy % 2 == 0;
}

bool narrow_takes(NarrowForm form, const uint16_t* X, const void* W, const float* Y) {
    return on(X, 16) && on(W, form == NarrowForm::F16 ? 16 : 2) && on(Y, 8);
}

void narrow_product(NarrowForm form, const uint16_t* X, const void* const* W, float* const* Y, int count, int64_t T, int64_t N, int64_t K,
                    int64_t ldy, void* stream) {
    if (T <= 0) return;
    Launch q = {};
    q.X = reinterpret_cast<const uint4*>(X);
    for (int m = 0; m < count; ++m) {
        q.W[m] = W[m];
        q.Y[m] = Y[m];
    }
    q.ldy = ldy;
    q.T = (int) T;
    q.K = (int) K;
    q.tiles = (int) (count * N / FB);
    q.streams = 1;
    if (form == NarrowForm::Q8_0) launch<BLOCKS, 1>(q, stream, "few rows, Q8_0 blocks");
    else launch<HALVES, 0>(q, stream, "few rows, fp16");
}

bool narrow_streams_takes(int64_t N, int64_t K, size_t room_bytes) {
    return N >= 2 * FB && N <= kNarrowRows && N % FB == 0 && K > ONE && K % (4 * 4 * KS) == 0 && room_bytes / (4 * PART * sizeof(float4)) >= (size_t) std::max<int64_t>(80 / 4, N / FB);
}

void narrow_streams(const uint16_t* X, const NarrowCopy* copy, const uint16_t* down, float* lo, const uint16_t* inject, float* inj,
                    int64_t T, int64_t N, int64_t K, void* room, size_t room_bytes, unsigned* counts, void* stream) {
    Launch q = {};
    q.W[0] = copy != nullptr ? static_cast<const void*>(copy->codes) : down;
    if (copy != nullptr) {
        q.scales = copy->scales;
        q.srow = copy->srow;
    }
    q.streams = 4;
    q.four = reinterpret_cast<const uint2*>(inject);
    q.room = static_cast<float4*>(room);
    q.counts = counts;
    q.ldy = N;
    q.K = (int) K;
    q.tiles = (int) (N / FB);
    // as many rows at once as the streams' sums have room for, in even parts (blocks of fewer than 64 rows are 80 at most: 20 tiles)
    const int64_t held = std::min<int64_t>(kNarrowCounts, (int64_t) (room_bytes / (4 * PART * sizeof(float4)))) / q.tiles * (g_block_rows != 0 ? g_block_rows : FB);
    const int64_t parts = (T + held - 1) / held, rows = parts > 0 ? ((T + parts - 1) / parts + FB - 1) / FB * FB : 0;
    for (int64_t t = 0; t < T; t += rows) {
        q.X = reinterpret_cast<const uint4*>(X + t * K);
        q.Y[0] = lo + t * N;
        q.inj = inj + t * 4;
        q.T = (int) std::min(rows, T - t);
        if (copy != nullptr) launch<COPY, 4>(q, stream, "a hyper-connection's reads, 8-bit copy");
        else launch<HALVES, 0>(q, stream, "a hyper-connection's reads, fp16");
    }
}

}  // namespace basalt::prefill::v70
