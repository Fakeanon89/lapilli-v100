// src/kernels/cuda/lora.cu - the LoRA kernels; the contract and the bits of a row are in include/basalt/kernels/lora.hpp.
//
// down: a warp computes a tile of MT rows by MJ ranks of one adapter; its 32 lanes share every chunk of 512 inputs (16 each,
// read as two runs of 8: 32 bytes of A, 32 or 64 of x a lane), and a chunk's value is their xor tree. up: a thread computes one
// output value for TR rows, four at a time, the list's adapters in order. The tile only decides which warp or thread computes a
// value, never the operations that make it: the host picks the tile by the window's size.
//
// Every per-row or per-rank array is indexed by compile-time positions only (fully unrolled loops, the shuffle tree a template
// recursion), so that none of them leaves the registers.
#include "basalt/kernels/lora.hpp"

#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>

namespace basalt::kernels::lora {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kChunk = 512;

struct DownArgs {
    Down d;
    const void* x;
    int64_t ldx;
    int k, rows, hr;
    const Mix* mix;
    float* h;
};

struct UpArgs {
    Up u;
    int rows, hr;
    const Mix* mix;
    const float* h;
};

__device__ __forceinline__ float f16_lo(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) (w & 0xFFFFu))); }
__device__ __forceinline__ float f16_hi(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) (w >> 16))); }

/// Eight FP16 values at a 16-byte aligned address, as FP32 (exact).
__device__ __forceinline__ void load_h8(const uint16_t* p, float (&v)[8]) {
    const uint4 q = __ldg(reinterpret_cast<const uint4*>(p));
    v[0] = f16_lo(q.x); v[1] = f16_hi(q.x); v[2] = f16_lo(q.y); v[3] = f16_hi(q.y);
    v[4] = f16_lo(q.z); v[5] = f16_hi(q.z); v[6] = f16_lo(q.w); v[7] = f16_hi(q.w);
}

/// Eight input values from element `at` of x, as FP32 (exact).
template <X kX>
__device__ __forceinline__ void load_x8(const void* x, int64_t at, float (&v)[8]) {
    if constexpr (kX == X::F32) {
        const float4* p = reinterpret_cast<const float4*>(static_cast<const float*>(x) + at);
        const float4 a = __ldg(p), b = __ldg(p + 1);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else if constexpr (kX == X::F16) {
        load_h8(static_cast<const uint16_t*>(x) + at, v);
    } else {
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(x) + at));
        v[0] = __uint_as_float(q.x << 16); v[1] = __uint_as_float(q.x & 0xFFFF0000u);
        v[2] = __uint_as_float(q.y << 16); v[3] = __uint_as_float(q.y & 0xFFFF0000u);
        v[4] = __uint_as_float(q.z << 16); v[5] = __uint_as_float(q.z & 0xFFFF0000u);
        v[6] = __uint_as_float(q.w << 16); v[7] = __uint_as_float(q.w & 0xFFFF0000u);
    }
}

/// The xor tree over the warp's 32 lanes: partners 16 apart, then 8, 4, 2, 1. Addition commutes, so every lane ends with
/// the same bits.
template <int Off>
__device__ __forceinline__ float xor_tree(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, Off);
    if constexpr (Off > 1) return xor_tree<Off / 2>(v);
    else return v;
}

/// The slot of adapter `id` in a row's mix (its numbers as one word, slot 0 the low byte), or -1.
__device__ __forceinline__ int slot_of(uint32_t who, int id) {
    int s = -1;
#pragma unroll
    for (int m = kMixed - 1; m >= 0; --m)
        if ((int) (int8_t) (who >> (8 * m)) == id) s = m;
    return s;
}

__device__ __forceinline__ uint32_t who_of(const Mix* mix, int t) { return __ldg(reinterpret_cast<const uint32_t*>(mix + t)); }

template <X kX, int MT, int MJ>
__global__ void __launch_bounds__(kThreads, MT * MJ >= 8 ? 2 : 4) down_kernel(const DownArgs p) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ai = blockIdx.y;
    const int id = p.d.id[ai], rank = p.d.rank[ai];
    const uint16_t* __restrict__ A = p.d.a[ai];
    const int per_group = rank / MJ;
    const long long item = (long long) blockIdx.x * kWarps + warp;
    const int t0 = (int) (item / per_group) * MT, j0 = (int) (item % per_group) * MJ;
    if (t0 >= p.rows) return;

    // the tile's rows that use this adapter: a bit each, their slot two bits each, and their force
    unsigned use = 0;
    uint32_t slots = 0;
    float force[MT];
#pragma unroll
    for (int r = 0; r < MT; ++r) {
        force[r] = 0.0f;
        const int t = t0 + r;
        if (t < p.rows) {
            const int s = slot_of(who_of(p.mix, t), id);
            if (s >= 0) {
                use |= 1u << r;
                slots |= (uint32_t) s << (2 * r);
                force[r] = __ldg(&p.mix[t].scale[s]);
            }
        }
    }
    if (use == 0) return;

    float S[MT][MJ];
#pragma unroll
    for (int r = 0; r < MT; ++r)
#pragma unroll
        for (int q = 0; q < MJ; ++q) S[r][q] = 0.0f;
    for (int c0 = 0; c0 < p.k; c0 += kChunk) {
        float part[MT][MJ];
#pragma unroll
        for (int r = 0; r < MT; ++r)
#pragma unroll
            for (int q = 0; q < MJ; ++q) part[r][q] = 0.0f;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int k = c0 + 16 * lane + 8 * g;
            if (k < p.k) {   // k is a multiple of 8: a run of 8 is all in or all out
                float av[MJ][8];
#pragma unroll
                for (int q = 0; q < MJ; ++q) load_h8(A + (int64_t) (j0 + q) * p.k + k, av[q]);
#pragma unroll
                for (int r = 0; r < MT; ++r) {
                    if (!((use >> r) & 1u)) continue;
                    float xv[8];
                    load_x8<kX>(p.x, (int64_t) (t0 + r) * p.ldx + k, xv);
#pragma unroll
                    for (int q = 0; q < MJ; ++q)
#pragma unroll
                        for (int i = 0; i < 8; ++i) part[r][q] = fmaf(xv[i], av[q][i], part[r][q]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < MT; ++r)
#pragma unroll
            for (int q = 0; q < MJ; ++q) S[r][q] += xor_tree<16>(part[r][q]);
    }
    if (lane != 0) return;
#pragma unroll
    for (int r = 0; r < MT; ++r) {
        if (!((use >> r) & 1u)) continue;
        float* hp = p.h + ((int64_t) (t0 + r) * kMixed + ((slots >> (2 * r)) & 3u)) * p.hr + j0;
#pragma unroll
        for (int q = 0; q < MJ; ++q) hp[q] = force[r] * S[r][q];
    }
}

// A thread: one output value for TR rows, four at a time (the list's adapters for those four, then the next four: a B row is
// read again from L1 for each group, and a group's values stay in registers).
template <int TR>
__global__ void __launch_bounds__(kThreads, 4) up_kernel(const UpArgs p) {
    constexpr int G = 4;
    const int z = blockIdx.z;
    const int i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= p.u.out[z].n) return;
    float* y = p.u.out[z].y;
    const int64_t ldy = p.u.out[z].ldy;
#pragma unroll 1
    for (int t0 = blockIdx.y * TR; t0 < (int) (blockIdx.y + 1) * TR && t0 < p.rows; t0 += G) {
        float tot[G];
#pragma unroll
        for (int r = 0; r < G; ++r) tot[r] = 0.0f;
        unsigned wrote = 0;
        for (int ai = 0; ai < p.u.n; ++ai) {
            const uint16_t* __restrict__ B = p.u.out[z].b[ai];
            if (B == nullptr) continue;
            const int id = p.u.id[ai];
            unsigned use = 0;
            uint32_t slots = 0;
#pragma unroll
            for (int r = 0; r < G; ++r) {
                const int t = t0 + r;
                if (t >= p.rows) continue;
                const int s = slot_of(who_of(p.mix, t), id);
                if (s >= 0) {
                    use |= 1u << r;
                    slots |= (uint32_t) s << (2 * r);
                }
            }
            if (use == 0) continue;
            const int rank = p.u.out[z].rank[ai], r0 = p.u.out[z].r0[ai];
            const uint16_t* brow = B + (int64_t) i * rank;
            float acc[G];
#pragma unroll
            for (int r = 0; r < G; ++r) acc[r] = 0.0f;
            for (int j = 0; j < rank; j += 8) {
                float bv[8];
                load_h8(brow + j, bv);
#pragma unroll
                for (int r = 0; r < G; ++r) {
                    if (!((use >> r) & 1u)) continue;
                    const float4* hp = reinterpret_cast<const float4*>(
                        p.h + ((int64_t) (t0 + r) * kMixed + ((slots >> (2 * r)) & 3u)) * p.hr + r0 + j);
                    const float4 h0 = __ldg(hp), h1 = __ldg(hp + 1);
                    acc[r] = fmaf(bv[0], h0.x, acc[r]);
                    acc[r] = fmaf(bv[1], h0.y, acc[r]);
                    acc[r] = fmaf(bv[2], h0.z, acc[r]);
                    acc[r] = fmaf(bv[3], h0.w, acc[r]);
                    acc[r] = fmaf(bv[4], h1.x, acc[r]);
                    acc[r] = fmaf(bv[5], h1.y, acc[r]);
                    acc[r] = fmaf(bv[6], h1.z, acc[r]);
                    acc[r] = fmaf(bv[7], h1.w, acc[r]);
                }
            }
            const float unscale = p.u.out[z].unscale[ai];
#pragma unroll
            for (int r = 0; r < G; ++r)
                if ((use >> r) & 1u) tot[r] += unscale * acc[r];   // a power of two times acc: exact, then one rounding
            wrote |= use;
        }
#pragma unroll
        for (int r = 0; r < G; ++r) {
            if (!((wrote >> r) & 1u)) continue;
            float* yp = y + (int64_t) (t0 + r) * ldy + i;
            *yp = *yp + tot[r];
        }
    }
}

[[noreturn]] void refuse(const char* what) {
    basalt::log::error("basalt lora", "%s", what);
    std::exit(1);
}

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt lora", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

bool aligned16(const void* p) { return ((uintptr_t) p & 15u) == 0; }

/// The SMs of the current card (asked once per card), for the tile of `down`; a card that does not answer counts 80.
int sms() {
    static std::atomic<int> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 80;
    }
    int n = known[dev].load(std::memory_order_acquire);
    if (n == 0) {
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
            (void) cudaGetLastError();
            n = 80;
        }
        known[dev].store(n, std::memory_order_release);
    }
    return n;
}

template <X kX>
void down_launch(const DownArgs& a, int rmax, void* stream) {
    // the largest tile that still gives every SM two blocks (8 warps a block, a tile a warp)
    const auto blocks = [&](int mt, int mj) { return ((long long) (a.rows + mt - 1) / mt * (rmax / mj) + kWarps - 1) / kWarps; };
    const long long want = 2LL * sms();
    const dim3 block(kThreads);
    const auto s = (cudaStream_t) stream;
    if (blocks(4, 4) >= want)
        down_kernel<kX, 4, 4><<<dim3((unsigned) blocks(4, 4), (unsigned) a.d.n), block, 0, s>>>(a);
    else if (blocks(2, 2) >= want)
        down_kernel<kX, 2, 2><<<dim3((unsigned) blocks(2, 2), (unsigned) a.d.n), block, 0, s>>>(a);
    else
        down_kernel<kX, 1, 1><<<dim3((unsigned) blocks(1, 1), (unsigned) a.d.n), block, 0, s>>>(a);
    launched("lora down");
}

}  // namespace

void down(const Down& d, X form, const void* x, int64_t ldx, int k, int rows, const Mix* mix, float* h, int hr, void* stream) {
    if (rows <= 0 || d.n <= 0) return;
    const int64_t xbytes = form == X::F32 ? 4 : 2;
    bool ok = d.n <= kAdapters && k > 0 && k % 8 == 0 && hr > 0 && hr % 8 == 0 && x != nullptr && aligned16(x) && ldx >= k &&
              (ldx * xbytes) % 16 == 0 && mix != nullptr && h != nullptr && aligned16(h);
    int rmax = 0;
    for (int i = 0; i < d.n && ok; ++i) {
        ok = d.a[i] != nullptr && aligned16(d.a[i]) && d.rank[i] > 0 && d.rank[i] % 8 == 0 && d.rank[i] <= hr && d.id[i] >= 0 &&
             d.id[i] < 128 && (i == 0 || d.id[i] > d.id[i - 1]);
        rmax = std::max(rmax, d.rank[i]);
    }
    if (!ok) refuse("lora down: an argument outside the kernel's contract");
    const DownArgs a{d, x, ldx, k, rows, hr, mix, h};
    if (form == X::F32) down_launch<X::F32>(a, rmax, stream);
    else if (form == X::BF16) down_launch<X::BF16>(a, rmax, stream);
    else down_launch<X::F16>(a, rmax, stream);
}

void up(const Up& u, int rows, const Mix* mix, const float* h, int hr, void* stream) {
    if (rows <= 0 || u.n <= 0 || u.nout <= 0) return;
    bool ok = u.n <= kAdapters && u.nout <= kOuts && mix != nullptr && h != nullptr && aligned16(h) && hr > 0 && hr % 8 == 0;
    int nmax = 0;
    for (int z = 0; z < u.nout && ok; ++z) {
        const Out& o = u.out[z];
        ok = o.y != nullptr && o.n > 0 && o.ldy >= o.n && ((uintptr_t) o.y & 3u) == 0;
        nmax = std::max(nmax, o.n);
        for (int i = 0; i < u.n && ok; ++i)
            if (o.b[i] != nullptr)
                ok = aligned16(o.b[i]) && o.rank[i] > 0 && o.rank[i] % 8 == 0 && o.r0[i] >= 0 && o.r0[i] % 8 == 0 &&
                     o.r0[i] + o.rank[i] <= hr && std::isfinite(o.unscale[i]);
    }
    for (int i = 0; i < u.n && ok; ++i) ok = u.id[i] >= 0 && u.id[i] < 128 && (i == 0 || u.id[i] > u.id[i - 1]);
    if (!ok) refuse("lora up: an argument outside the kernel's contract");
    const UpArgs a{u, rows, hr, mix, h};
    const auto s = (cudaStream_t) stream;
    const unsigned gx = (unsigned) ((nmax + kThreads - 1) / kThreads), gz = (unsigned) u.nout;
    if (rows <= 4) up_kernel<4><<<dim3(gx, 1, gz), kThreads, 0, s>>>(a);
    else up_kernel<16><<<dim3(gx, (unsigned) ((rows + 15) / 16), gz), kThreads, 0, s>>>(a);
    launched("lora up");
}

}  // namespace basalt::kernels::lora
