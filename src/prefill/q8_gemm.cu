// src/prefill/q8_gemm.cu - see include/basalt/prefill/q8_gemm.hpp.
// Blackwell TMA + int8 tensor-core GEMM for block-32 Q8_0 matrices in planes:
// - Large shapes (>= 12 waves at 128x128): 16-warp unified 128x128 double-buffered TMA kernel (70 KiB SMEM, 128 regs, 0 spills).
// - Smaller / narrower shapes: 2-CTA/SM warp-specialized 64x64 TMA kernel (35 KiB SMEM, ldmatrix.x4 A & B, 0 spills).
// - Quantizer: vectorized 128-element warp quantizer (4 blocks of 32 floats per warp via float4/char4).
#include "basalt/prefill/q8_gemm.hpp"
#include "basalt/kernels/volta_sm100.hpp"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <atomic>
#include <cstdlib>
#include <cstring>

#include "basalt/log.hpp"

namespace basalt::prefill::q8 {
namespace {

constexpr int BK = 128, ST = 2;
constexpr int MAX_SEG = 3;

template <int BT, int BR>
constexpr int smem_bytes() {
    return ST * BT * BK + ST * BR * BK + ST * 4 * BT * (int) sizeof(float) + ST * 4 * BR * (int) sizeof(__half) + 3 * ST * 8;
}

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill q8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "a descriptor argument is the descriptor size");
static_assert(alignof(CUtensorMap) >= 64, "CUtensorMap lost its alignas: the build needs /Zc:__cplusplus");

struct Seg {
    const __half* w_scale;
    float* dst;
    int64_t ld;
    int rows;
    int w_sc_ld;
    int tile0;
};

struct Args {
    TmaDesc tm[1 + MAX_SEG];
    Seg seg[MAX_SEG];
    const float* a_scale;
    int nseg, ntok, tok_tiles, total_tiles, k_tiles, k_blocks, a_sc_ld, epi;
};

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm2(unsigned& r0, unsigned& r1, unsigned a) {
    BASALT_SM100_ASM("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    BASALT_SM100_ASM("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1, unsigned a2,
                                       unsigned a3, unsigned b0, unsigned b1) {
    int z = 0;
    BASALT_SM100_ASM("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}
__device__ __forceinline__ void mb_init(unsigned long long* b, unsigned n) {
    BASALT_SM100_ASM("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, unsigned phase) {
    BASALT_SM100_ASM("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 ::"r"(su(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mb_arrive(unsigned long long* b) {
    BASALT_SM100_ASM("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void mb_expect(unsigned long long* b, unsigned bytes) {
    BASALT_SM100_ASM("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_mb_arrive(unsigned long long* b) {
    BASALT_SM100_ASM("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    BASALT_SM100_ASM("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(su(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const TmaDesc* m, int k, int r, unsigned long long* b) {
    BASALT_SM100_ASM("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(su(dst)), "l"(m), "r"(k), "r"(r), "r"(su(b)) : "memory");
}
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

__global__ __launch_bounds__(160, 2)
void gemm_64x64_ws_kernel(const __grid_constant__ Args p) {
    constexpr int BT = 64, BR = 64, WT = 2, WR = 2;
    constexpr int WTOK = 32, WROW = 32, MT = 2, MR = 4;
    constexpr int ACT_B = ST * BT * BK, W_B = ST * BR * BK;

    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* act = raw;
    unsigned char* wt = raw + ACT_B;
    float* asc = reinterpret_cast<float*>(wt + W_B);
    __half* wsc = reinterpret_cast<__half*>(asc + ST * 4 * BT);
    unsigned long long* full = reinterpret_cast<unsigned long long*>(wsc + ST * 4 * BR);
    unsigned long long* full_sc = full + ST;
    unsigned long long* empty = full_sc + ST;

    if (threadIdx.x == 0) {
        for (int s = 0; s < ST; ++s) {
            mb_init(full + s, 1);
            mb_init(full_sc + s, 32);
            mb_init(empty + s, WT * WR);
        }
        BASALT_SM100_ASM("fence.mbarrier_init.release.cluster;" ::: "memory");   // (Lapilli) never on a V100
    }
    __syncthreads();

    constexpr int G = 8;
    const int gsz = G * p.tok_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
    const int rt = grp * G + rem % rg;
    const int tt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i) if (rt >= p.seg[i].tile0) si = i;
    const Seg& seg = p.seg[si];
    const int row0 = (rt - seg.tile0) * BR;
    const int tok0 = tt * BT;
    const int full_kt = p.k_blocks >> 2;

    if (threadIdx.x < 32) {
        const int lane = (int) threadIdx.x;
        const int ks_a0 = lane >> 4, off_a0 = (lane & 15) * 4;
        const int ks_w = lane >> 3, off_w = (lane & 7) * 8;
        for (int kt = 0; kt < p.k_tiles; ++kt) {
            const int st = kt & 1;
            mb_wait(empty + st, 1u ^ ((kt >> 1) & 1u));
            if (lane == 0) {
                mb_expect(full + st, (BT + BR) * BK);
                tma2d(act + st * BT * BK, &p.tm[0], kt * BK, tok0, full + st);
                tma2d(wt + st * BR * BK, &p.tm[1 + si], kt * BK, row0, full + st);
            }
            const int kb = kt * 4;
            float* ad = asc + st * 4 * BT;
            __half* wd = wsc + st * 4 * BR;
            if (kt < full_kt) {
                cp16(ad + ks_a0 * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0) * p.a_sc_ld + tok0 + off_a0);
                cp16(ad + (ks_a0 + 2) * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0 + 2) * p.a_sc_ld + tok0 + off_a0);
                cp16(wd + ks_w * BR + off_w, seg.w_scale + (int64_t) (kb + ks_w) * seg.w_sc_ld + row0 + off_w);
            } else {
                if (kb + ks_a0 < p.k_blocks)
                    cp16(ad + ks_a0 * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0) * p.a_sc_ld + tok0 + off_a0);
                if (kb + ks_a0 + 2 < p.k_blocks)
                    cp16(ad + (ks_a0 + 2) * BT + off_a0, p.a_scale + (int64_t) (kb + ks_a0 + 2) * p.a_sc_ld + tok0 + off_a0);
                if (kb + ks_w < p.k_blocks)
                    cp16(wd + ks_w * BR + off_w, seg.w_scale + (int64_t) (kb + ks_w) * seg.w_sc_ld + row0 + off_w);
            }
            cp_mb_arrive(full_sc + st);
        }
        return;
    }

    const int tid = (int) threadIdx.x - 32;
    const int lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / WR, wrw = warp % WR;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int b_row = lane & 7;
    const int b_col = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2, c2 = 2 * (lane & 3);
    const int t_off = wtk * WTOK + g, r_off = wrw * WROW + c2;

    float acc[MT][MR][4] = {};

    const auto stage = [&]<int NKS>(int st, unsigned ph) {
        mb_wait(full + st, ph);
        mb_wait(full_sc + st, ph);
        const unsigned char* as = act + st * BT * BK;
        const unsigned char* ws = wt + st * BR * BK;
        const float* a_sc = asc + st * 4 * BT;
        const __half* w_sc = wsc + st * 4 * BR;
        unsigned af[2][MT][4], bf[2][MR][2];
        auto ld = [&](int ks, unsigned (&a)[MT][4], unsigned (&b)[MR][2]) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int mr = 0; mr < MR; ++mr)
                ldsm2(b[mr][0], b[mr][1], su(ws + sw(wrw * WROW + mr * 8 + b_row, ks * 32 + b_col)));
        };
        ld(0, af[0], bf[0]);
#pragma unroll
        for (int ks = 0; ks < NKS; ++ks) {
            const int sl = ks & 1;
            if constexpr (NKS > 1) { if (ks + 1 < NKS) ld(ks + 1, af[sl ^ 1], bf[sl ^ 1]); }
            float2 db[MR];
            const __half* wr = w_sc + ks * BR + r_off;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) db[mr] = __half22float2(*reinterpret_cast<const __half2*>(wr + mr * 8));
            const float* ar = a_sc + ks * BT + t_off;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float da0 = ar[mt * 16], da1 = ar[mt * 16 + 8];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    int c0, c1, c2i, c3;
                    mma_s8(c0, c1, c2i, c3, af[sl][mt][0], af[sl][mt][1], af[sl][mt][2], af[sl][mt][3],
                           bf[sl][mr][0], bf[sl][mr][1]);
                    acc[mt][mr][0] = fmaf((float) c0, da0 * db[mr].x, acc[mt][mr][0]);
                    acc[mt][mr][1] = fmaf((float) c1, da0 * db[mr].y, acc[mt][mr][1]);
                    acc[mt][mr][2] = fmaf((float) c2i, da1 * db[mr].x, acc[mt][mr][2]);
                    acc[mt][mr][3] = fmaf((float) c3, da1 * db[mr].y, acc[mt][mr][3]);
                }
            }
        }
        BASALT_SM100_ASM("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mb_arrive(empty + st);
    };

    for (int kt = 0; kt < full_kt; kt += 2) {
        const unsigned ph = (unsigned) ((kt / 2) & 1);
        stage.template operator()<4>(0, ph);
        if (kt + 1 < full_kt) stage.template operator()<4>(1, ph);
    }
    if (full_kt < p.k_tiles) {
        stage.template operator()<2>(full_kt & 1, (unsigned) ((full_kt / 2) & 1));
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + t_off + mt * 16 + h * 8;
            if (tk >= p.ntok) continue;
            float* orow = seg.dst + (int64_t) tk * seg.ld;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r = row0 + r_off + mr * 8;
                if (r < seg.rows) {
                    if (p.epi == (int) Epilogue::StoreBF16) {
                        // the FP32 sums rounded once to BF16, two neighbours as one word (ld in BF16 elements)
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<uint16_t*>(seg.dst) + (int64_t) tk * seg.ld + r) = b2;
                        continue;
                    }
                    float2* dst = reinterpret_cast<float2*>(orow + r);
                    if (p.epi == (int) Epilogue::Add) {
                        float2 v = *dst;
                        v.x += acc[mt][mr][2 * h];
                        v.y += acc[mt][mr][2 * h + 1];
                        *dst = v;
                    } else {
                        *dst = make_float2(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(512, 1)
void gemm_128x128_u16_kernel(const __grid_constant__ Args p) {
    constexpr int BT = 128, BR = 128, WR = 4;
    constexpr int WTOK = 32, WROW = 32, MT = 2, MR = 4;
    constexpr int ACT_B = ST * BT * BK, W_B = ST * BR * BK;

    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* act = raw;
    unsigned char* wt = raw + ACT_B;
    float* asc = reinterpret_cast<float*>(wt + W_B);
    __half* wsc = reinterpret_cast<__half*>(asc + ST * 4 * BT);
    unsigned long long* full = reinterpret_cast<unsigned long long*>(wsc + ST * 4 * BR);
    unsigned long long* full_sc = full + ST;

    if (threadIdx.x == 0) {
        for (int s = 0; s < ST; ++s) {
            mb_init(full + s, 1);
            mb_init(full_sc + s, 64);
        }
        BASALT_SM100_ASM("fence.mbarrier_init.release.cluster;" ::: "memory");   // (Lapilli) never on a V100
    }
    __syncthreads();

    constexpr int G = 8;
    const int gsz = G * p.tok_tiles;
    const int grp = (int) blockIdx.x / gsz;
    const int rem = (int) blockIdx.x - grp * gsz;
    const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
    const int rt = grp * G + rem % rg;
    const int tt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i) if (rt >= p.seg[i].tile0) si = i;
    const Seg& seg = p.seg[si];
    const int row0 = (rt - seg.tile0) * BR;
    const int tok0 = tt * BT;
    const int full_kt = p.k_blocks >> 2;

    const auto issue_stage = [&](int kt) {
        const int st = kt & 1;
        if (threadIdx.x == 0) {
            mb_expect(full + st, (BT + BR) * BK);
            tma2d(act + st * BT * BK, &p.tm[0], kt * BK, tok0, full + st);
            tma2d(wt + st * BR * BK, &p.tm[1 + si], kt * BK, row0, full + st);
        }
        if (threadIdx.x < 64) {
            const int tid = (int) threadIdx.x;
            const int kb = kt * 4;
            float* ad = asc + st * 4 * BT;
            __half* wd = wsc + st * 4 * BR;
            const int ks_a0 = tid >> 5, off_a = (tid & 31) * 4;
            const int ks_w  = tid >> 4, off_w = (tid & 15) * 8;
            if (kb + ks_a0 < p.k_blocks)
                cp16(ad + ks_a0 * BT + off_a, p.a_scale + (int64_t) (kb + ks_a0) * p.a_sc_ld + tok0 + off_a);
            if (kb + ks_a0 + 2 < p.k_blocks)
                cp16(ad + (ks_a0 + 2) * BT + off_a, p.a_scale + (int64_t) (kb + ks_a0 + 2) * p.a_sc_ld + tok0 + off_a);
            if (kb + ks_w < p.k_blocks)
                cp16(wd + ks_w * BR + off_w, seg.w_scale + (int64_t) (kb + ks_w) * seg.w_sc_ld + row0 + off_w);
            cp_mb_arrive(full_sc + st);
        }
    };

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / WR, wrw = warp % WR;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    // ldsm4's four matrices of a pair of 8-row weight blocks: (block, k 0-15), (block, k 16-31), (block + 1, k 0-15), (block + 1, k 16-31),
    // so each block's B fragment is two adjacent registers
    const int b_row = (lane & 7) + ((am >> 1) << 3);
    const int b_col = (am & 1) * 16;
    const int g = lane >> 2, c2 = 2 * (lane & 3);
    const int t_off = wtk * WTOK + g, r_off = wrw * WROW + c2;

    float acc[MT][MR][4] = {};
    if (p.k_tiles > 0) issue_stage(0);

    const auto run_kt = [&]<int NKS>(int kt) {
        if (kt + 1 < p.k_tiles) issue_stage(kt + 1);
        const int st = kt & 1;
        const unsigned ph = (unsigned) ((kt >> 1) & 1);
        mb_wait(full + st, ph);
        mb_wait(full_sc + st, ph);
        const unsigned char* as = act + st * BT * BK;
        const unsigned char* ws = wt + st * BR * BK;
        const float* a_sc = asc + st * 4 * BT;
        const __half* w_sc = wsc + st * 4 * BR;
        unsigned af[2][MT][4], bf[2][MR][2];
        auto ld = [&](int ks, unsigned (&a)[MT][4], unsigned (&b)[MR][2]) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
            for (int m2 = 0; m2 < MR; m2 += 2)
                ldsm4(b[m2][0], b[m2][1], b[m2 + 1][0], b[m2 + 1][1], su(ws + sw(wrw * WROW + m2 * 8 + b_row, ks * 32 + b_col)));
        };
        ld(0, af[0], bf[0]);
#pragma unroll
        for (int ks = 0; ks < NKS; ++ks) {
            const int sl = ks & 1;
            if constexpr (NKS > 1) { if (ks + 1 < NKS) ld(ks + 1, af[sl ^ 1], bf[sl ^ 1]); }
            float2 db[MR];
            const __half* wr = w_sc + ks * BR + r_off;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) db[mr] = __half22float2(*reinterpret_cast<const __half2*>(wr + mr * 8));
            const float* ar = a_sc + ks * BT + t_off;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float da0 = ar[mt * 16], da1 = ar[mt * 16 + 8];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    int c0, c1, c2i, c3;
                    mma_s8(c0, c1, c2i, c3, af[sl][mt][0], af[sl][mt][1], af[sl][mt][2], af[sl][mt][3],
                           bf[sl][mr][0], bf[sl][mr][1]);
                    acc[mt][mr][0] = fmaf((float) c0, da0 * db[mr].x, acc[mt][mr][0]);
                    acc[mt][mr][1] = fmaf((float) c1, da0 * db[mr].y, acc[mt][mr][1]);
                    acc[mt][mr][2] = fmaf((float) c2i, da1 * db[mr].x, acc[mt][mr][2]);
                    acc[mt][mr][3] = fmaf((float) c3, da1 * db[mr].y, acc[mt][mr][3]);
                }
            }
        }
        BASALT_SM100_ASM("fence.proxy.async.shared::cta;" ::: "memory");   // (Lapilli) never on a V100
        __syncthreads();
    };

    for (int kt = 0; kt < full_kt; ++kt) run_kt.template operator()<4>(kt);
    if (full_kt < p.k_tiles) run_kt.template operator()<2>(full_kt);

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + t_off + mt * 16 + h * 8;
            if (tk >= p.ntok) continue;
            float* orow = seg.dst + (int64_t) tk * seg.ld;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int r = row0 + r_off + mr * 8;
                if (r < seg.rows) {
                    if (p.epi == (int) Epilogue::StoreBF16) {
                        // the FP32 sums rounded once to BF16, two neighbours as one word (ld in BF16 elements)
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<uint16_t*>(seg.dst) + (int64_t) tk * seg.ld + r) = b2;
                        continue;
                    }
                    float2* dst = reinterpret_cast<float2*>(orow + r);
                    if (p.epi == (int) Epilogue::Add) {
                        float2 v = *dst;
                        v.x += acc[mt][mr][2 * h];
                        v.y += acc[mt][mr][2 * h + 1];
                        *dst = v;
                    } else {
                        *dst = make_float2(acc[mt][mr][2 * h], acc[mt][mr][2 * h + 1]);
                    }
                }
            }
        }
    }
}

__global__ void quantize_q8_planes_vec4_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                               int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const float4 v = *reinterpret_cast<const float4*>(x + r * ld + (k << 5) + idx);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v.x * id), (signed char) __float2int_rn(v.y * id),
            (signed char) __float2int_rn(v.z * id), (signed char) __float2int_rn(v.w * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    if ((lane & 7) == 0) scales[k * sc_ld + r] = d;
}

__global__ void quantize_q8_planes_scalar_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                                 int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const float v = x[r * ld + (k << 5) + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    if (lane == 0) scales[k * sc_ld + r] = d;
}

// quantize_q8_planes_vec4_kernel over 16-bit rows: a warp takes four blocks of 32, a lane four values (8 bytes)
__global__ void quantize_q8_planes_h4_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                             int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                             float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const uint2 u = *reinterpret_cast<const uint2*>(x + r * ld + (k << 5) + idx);
    const auto wide = [bf16](uint32_t h) {
        return bf16 ? __uint_as_float(h << 16) : __half2float(__ushort_as_half((unsigned short) h));
    };
    const float v0 = wide(u.x & 0xffffu), v1 = wide(u.x >> 16), v2 = wide(u.y & 0xffffu), v3 = wide(u.y >> 16);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v0 * id), (signed char) __float2int_rn(v1 * id),
            (signed char) __float2int_rn(v2 * id), (signed char) __float2int_rn(v3 * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    if ((lane & 7) == 0) scales[k * sc_ld + r] = d;
}

// quantize_q8_planes_scalar_kernel over 16-bit rows (one warp a block of 32)
__global__ void quantize_q8_planes_h_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                            int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                            float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint16_t u = x[r * ld + (k << 5) + lane];
    const float v = bf16 ? __uint_as_float((uint32_t) u << 16) : __half2float(__ushort_as_half(u));
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    if (lane == 0) scales[k * sc_ld + r] = d;
}

// one Q8_0 block a warp: lane l moves code l; lane 0 the scale, into the transposed plane (row r's block k at
// k * sc_ld + r)
__global__ void from_q8_0_kernel(const uint8_t* __restrict__ blocks, int64_t row0, int64_t rows, int64_t nb,
                                 int64_t sc_ld, int8_t* __restrict__ codes, uint16_t* __restrict__ scales_t) {
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint8_t* bp = blocks + ((row0 + r) * nb + k) * 34;
    codes[(r * nb + k) * 32 + lane] = (int8_t) bp[2 + lane];
    if (lane == 0) scales_t[k * sc_ld + r] = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
}

__global__ void zero_scale_tail_kernel(int64_t rows, int64_t nb, int64_t sc_ld, uint16_t* __restrict__ scales_t) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t pad = sc_ld - rows;
    if (i >= nb * pad) return;
    scales_t[(i / pad) * sc_ld + rows + i % pad] = 0;
}

__global__ void transpose_scales_kernel(const uint16_t* __restrict__ src, int64_t rows, int64_t nb, int64_t dst_ld,
                                        uint16_t* __restrict__ dst) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t kb = (int64_t) blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= dst_ld || kb >= nb) return;
    dst[kb * dst_ld + col] = col < rows ? src[col * nb + kb] : (uint16_t) 0;
}

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~size_t(15); }

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                              const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                              CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = []() -> EncodeFn {
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult st{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &st) !=
                cudaSuccess ||
            !fp)
            return nullptr;
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}

void tmap(TmaDesc* out, const void* base, int64_t rows, int64_t cols, int box_rows) {
    const EncodeFn f = encode_fn();
    CUtensorMap m{};
    const cuuint64_t dim[2] = {(cuuint64_t) cols, (cuuint64_t) rows}, str[1] = {(cuuint64_t) cols};
    const cuuint32_t box[2] = {(cuuint32_t) BK, (cuuint32_t) box_rows}, es[2] = {1, 1};
    const CUresult rc =
        f ? f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
          : CUDA_ERROR_NOT_FOUND;
    if (rc != CUDA_SUCCESS) {
        basalt::log::error("basalt", "prefill q8: tensor map for [%lld x %lld] failed (rc=%d)", (long long) rows,
                           (long long) cols, (int) rc);
        std::exit(1);
    }
    std::memcpy(out, &m, sizeof m);
}

// ---------------------------------------------------------------- (Lapilli) the V100: dp4a, the same arithmetic
// Volta has neither TMA nor int8 tensor cores: a block takes 64 weight rows x 16 tokens, one K=32 block at a time through
// shared memory, each thread 4 tokens of one row. A block's integer dot is exact (dp4a, as the mma's), then
// acc = fmaf(dot, a_scale * w_scale, acc) in K order, as gemm_kernel: the same bits, at any chunk length.
constexpr int V70_ROWS = 64, V70_TOK = 16, V70_THREADS = 256;
__global__ void __launch_bounds__(V70_THREADS) gemm_v70_kernel(const int8_t* __restrict__ w, const __half* __restrict__ w_sc,
                                                              int w_sc_ld, int w_rows, const int8_t* __restrict__ a,
                                                              const float* __restrict__ a_sc, int a_sc_ld, int ntok,
                                                              int k_cols, float* __restrict__ dst, int64_t ld, int epi,
                                                              const float* __restrict__ scale) {
    __shared__ int ws[V70_ROWS][9];   // a K block's 32 codes of each row (8 words), padded: no bank conflict
    __shared__ int xs[V70_TOK][8];
    __shared__ float wsc[V70_ROWS], asc[V70_TOK];
    const int t = (int) threadIdx.x, n = t & (V70_ROWS - 1), tq = t >> 6;   // row n, tokens 4 tq .. 4 tq + 3
    const int row0 = (int) blockIdx.x * V70_ROWS, tok0 = (int) blockIdx.y * V70_TOK;
    const int nb = k_cols >> 5;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int kb = 0; kb < nb; ++kb) {
        for (int i = t; i < V70_ROWS * 8; i += V70_THREADS) {
            const int r = i >> 3, c = i & 7;
            ws[r][c] = row0 + r < w_rows ? *reinterpret_cast<const int*>(w + (size_t) (row0 + r) * k_cols + kb * 32 + c * 4) : 0;
        }
        if (t < V70_TOK * 8) {
            const int r = t >> 3, c = t & 7;
            xs[r][c] = tok0 + r < ntok ? *reinterpret_cast<const int*>(a + (size_t) (tok0 + r) * k_cols + kb * 32 + c * 4) : 0;
        }
        // the scale planes are padded to 64 rows and 64 tokens (scale_plane_ld, act_scale_ld): these reads stay inside
        if (t < V70_ROWS) wsc[t] = __half2float(w_sc[(size_t) kb * w_sc_ld + row0 + t]);
        else if (t < V70_ROWS + V70_TOK) asc[t - V70_ROWS] = a_sc[(size_t) kb * a_sc_ld + tok0 + (t - V70_ROWS)];
        __syncthreads();
        const float sw = wsc[n];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = 4 * tq + i;
            int dot = 0;
#pragma unroll
            for (int c = 0; c < 8; ++c) dot = __dp4a(ws[n][c], xs[r][c], dot);
            acc[i] = fmaf((float) dot, asc[r] * sw, acc[i]);
        }
        __syncthreads();
    }
    const int row = row0 + n;
    if (row >= w_rows) return;
    const float f = scale ? *scale : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int tk = tok0 + 4 * tq + i;
        if (tk >= ntok) continue;
        float* d = dst + (int64_t) tk * ld + row;
        const float v = __fmul_rn(f, acc[i]);
        *d = epi == (int) Epilogue::Add ? *d + v : v;
    }
}

// ---------------------------------------------------------------- (Lapilli) the V100's tensor cores, the dp4a kernel's bits
// gemm_v70_kernel's arithmetic on the HMMA units. A K=32 block's codes are integers of at most 8 bits, exact in FP16; their
// products (|q q'| <= 2^14) and a block's sum of 32 (below 2^19) are exact in FP32 whatever the order of the additions, so
// the two 16-deep mma steps of a block give its integer dot exactly, as the __dp4a chain does. Each output then takes
// fmaf(dot, a_scale * w_scale, acc) in K order, as gemm_v70_kernel, through Volta's measured accumulator layout
// (gqa_attn.cu's, for the 27B): the dp4a kernel's bits (q8_gemm_v70_parity checks them), so a row's bits still do not
// depend on the chunk it is read in. A block: 64 tokens x 128 weight rows, eight warps of 32 x 32 (2 x 2 fragments); a
// stage: 64 values (two K blocks) of the tile's codes, turned to FP16 in shared memory, the next stage's bytes loaded into
// registers while the tensor cores work.
constexpr int H70_TOK = 64, H70_ROWS = 128, H70_K = 64, H70_THREADS = 256, H70_LD = H70_K + 8;

struct H70Tiles {
    __half a[H70_TOK][H70_LD];    // the stage's activation codes: token t, values k .. k + 63
    __half b[H70_ROWS][H70_LD];   // the stage's weight codes: weight row n, values k .. k + 63 (the B operand, column-major)
    float asc[2][H70_TOK];        // the stage's two K blocks' activation scales
    float wsc[2][H70_ROWS];       // and weight scales (FP16 widened)
};

// lane's element e of a 16 x 16 FP32 accumulator on Volta: row r0 + (e & 2) with r0 = (lane & 1) + 8 ((lane >> 2) & 1) +
// 4 ((lane >> 4) & 1), column 8 ((lane >> 3) & 1) + (lane & 2) + (e & 1) + 4 (e >> 2) (measured: gqa_attn.cu)
__device__ __forceinline__ int h70_row0(int lane) { return (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1); }
__device__ __forceinline__ int h70_col0(int lane) { return 8 * ((lane >> 3) & 1) + (lane & 2); }

// four int8 codes as four FP16 values, exactly: each byte biased to q + 128 under the exponent byte 0x64 reads
// 1024 + 128 + q, less 1152
__device__ __forceinline__ uint2 h70_codes(uint32_t w) {
    const uint32_t u = w ^ 0x80808080u;
    uint32_t lo = __byte_perm(u, 0x64646464u, 0x4140), hi = __byte_perm(u, 0x64646464u, 0x4342);
    const __half2 bias = __halves2half2(__ushort_as_half((unsigned short) 0x6480), __ushort_as_half((unsigned short) 0x6480));
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&lo), bias);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&hi), bias);
    lo = *reinterpret_cast<const uint32_t*>(&l);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    return make_uint2(lo, hi);
}
// sixteen codes (a 16-byte word) as sixteen FP16 values at dst (16-byte aligned)
__device__ __forceinline__ void h70_put16(__half* dst, uint4 v) {
    const uint2 a = h70_codes(v.x), b = h70_codes(v.y), c = h70_codes(v.z), d = h70_codes(v.w);
    *reinterpret_cast<uint4*>(dst) = make_uint4(a.x, a.y, b.x, b.y);
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(c.x, c.y, d.x, d.y);
}

__global__ void __launch_bounds__(H70_THREADS, 2) gemm_v70_hmma_kernel(const int8_t* __restrict__ w, const __half* __restrict__ w_sc,
                                                                     int w_sc_ld, int w_rows, const int8_t* __restrict__ a,
                                                                     const float* __restrict__ a_sc, int a_sc_ld, int ntok,
                                                                     int k_cols, float* __restrict__ dst, int64_t ld, int epi,
                                                                     const float* __restrict__ scale) {
    using namespace nvcuda;
    __shared__ __align__(128) unsigned char raw[sizeof(H70Tiles)];   // WMMA's pointers: 32-byte aligned (rows of 144 bytes)
    H70Tiles& sm = *reinterpret_cast<H70Tiles*>(raw);
    const int row0 = (int) blockIdx.x * H70_ROWS, tok0 = (int) blockIdx.y * H70_TOK;   // the weight rows' tiles run fastest
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;   // the warp's 32 x 32: tokens 32 wm, weight rows 32 wn

    // a stage's loads: A one 16-byte word (token lt = tid >> 2, values 16 (tid & 3) ..), B two (weight rows lt and lt + 64);
    // threads 0..127 one activation scale (block tid >> 6, token tid & 63), every thread one weight scale (block tid >> 7,
    // row tid & 127). Past the last token or row: codes and scales 0, never written out.
    const int lt = tid >> 2, lc = (tid & 3) * 16;
    const bool a_ok = tok0 + lt < ntok, b_ok0 = row0 + lt < w_rows, b_ok1 = row0 + lt + 64 < w_rows;
    const int8_t* a_src = a + (size_t) (a_ok ? tok0 + lt : 0) * k_cols + lc;
    const int8_t* b_src0 = w + (size_t) (b_ok0 ? row0 + lt : 0) * k_cols + lc;
    const int8_t* b_src1 = w + (size_t) (b_ok1 ? row0 + lt + 64 : 0) * k_cols + lc;
    const int st = tid & 63, sn = tid & 127;
    const bool sa_ok = tid < 2 * H70_TOK && tok0 + st < ntok, sw_ok = row0 + sn < w_rows;
    uint4 ra = make_uint4(0, 0, 0, 0), rb0 = ra, rb1 = ra;
    float rsa = 0.0f, rsw = 0.0f;

    auto load = [&](int kb) {   // the stage of K blocks kb and kb + 1
        const int k = kb * 32;
        if (a_ok) ra = __ldg(reinterpret_cast<const uint4*>(a_src + k));
        if (b_ok0) rb0 = __ldg(reinterpret_cast<const uint4*>(b_src0 + k));
        if (b_ok1) rb1 = __ldg(reinterpret_cast<const uint4*>(b_src1 + k));
        if (sa_ok) rsa = __ldg(a_sc + (size_t) (kb + (tid >> 6)) * a_sc_ld + tok0 + st);
        if (sw_ok) rsw = __half2float(w_sc[(size_t) (kb + (tid >> 7)) * w_sc_ld + row0 + sn]);
    };
    auto store = [&]() {
        h70_put16(&sm.a[lt][lc], ra);
        h70_put16(&sm.b[lt][lc], rb0);
        h70_put16(&sm.b[lt + 64][lc], rb1);
        if (tid < 2 * H70_TOK) sm.asc[tid >> 6][st] = rsa;
        sm.wsc[tid >> 7][sn] = rsw;
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
    const int r0 = h70_row0(lane), c0 = h70_col0(lane);

    const int stages = k_cols / H70_K;
    load(0);
    for (int s = 0; s < stages; ++s) {
        __syncthreads();   // the last stage's tiles are read
        store();
        __syncthreads();
        if (s + 1 < stages) load(2 * (s + 1));
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            // the block's integer dots, exact
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> dot[2][2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::fill_fragment(dot[i][j], 0.0f);
#pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(fa[i], &sm.a[32 * wm + 16 * i][32 * blk + kk], H70_LD);
#pragma unroll
                for (int j = 0; j < 2; ++j) {   // one B fragment at a time: the registers of the two blocks' sums
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, &sm.b[32 * wn + 16 * j][32 * blk + kk], H70_LD);
#pragma unroll
                    for (int i = 0; i < 2; ++i) wmma::mma_sync(dot[i][j], fa[i], fb, dot[i][j]);
                }
            }
            // acc = fmaf(dot, a_scale * w_scale, acc), as gemm_v70_kernel: the lane's tokens r0, r0 + 2 of each 16, its
            // weight rows c0, c0 + 1, c0 + 4, c0 + 5 of each 16
            float sa[2][2], sw[2][4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                sa[i][0] = sm.asc[blk][32 * wm + 16 * i + r0];
                sa[i][1] = sm.asc[blk][32 * wm + 16 * i + r0 + 2];
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float* p = &sm.wsc[blk][32 * wn + 16 * j + c0];
                sw[j][0] = p[0];
                sw[j][1] = p[1];
                sw[j][2] = p[4];
                sw[j][3] = p[5];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        acc[i][j].x[e] = fmaf(dot[i][j].x[e], sa[i][(e >> 1) & 1] * sw[j][(e & 1) + 2 * (e >> 2)], acc[i][j].x[e]);
        }
    }
    const float f = scale ? *scale : 1.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tk = tok0 + 32 * wm + 16 * i + r0 + (e & 2);
                const int row = row0 + 32 * wn + 16 * j + c0 + (e & 1) + 4 * (e >> 2);
                if (tk >= ntok || row >= w_rows) continue;
                float* d = dst + (int64_t) tk * ld + row;
                const float v = __fmul_rn(f, acc[i][j].x[e]);
                *d = epi == (int) Epilogue::Add ? *d + v : v;
            }
}

// (Lapilli) the V100's kernel: set_v70_kernel's choice, else BASALT_Q8_HMMA (unset or not "0": the tensor cores)
std::atomic<int> g_v70_kernel{0};
bool v70_hmma_on() {
    const int m = g_v70_kernel.load(std::memory_order_relaxed);
    if (m != 0) return m == 2;
    static const bool on = [] {
        const char* e = std::getenv("BASALT_Q8_HMMA");
        return !(e != nullptr && e[0] == '0' && e[1] == 0);
    }();
    return on;
}

// (Lapilli) compute capability below 8.0 (the V100): no TMA, no int8 tensor cores; read once per device
bool volta_card() {
    static std::atomic<int> major_of[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    int m = major_of[dev].load(std::memory_order_acquire);
    if (m == 0) {
        if (cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || m <= 0) {
            cudaGetLastError();
            return false;
        }
        major_of[dev].store(m, std::memory_order_release);
    }
    return m < 8;
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return scale_off(rows, cols) + (size_t) (cols >> 5) * (size_t) act_scale_ld(rows) * sizeof(float);
}

float* act_scales(void* act, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(act) + scale_off(rows, cols));
}

size_t scale_plane_bytes(int64_t rows, int64_t cols) {
    return (size_t) (cols >> 5) * (size_t) scale_plane_ld(rows) * sizeof(uint16_t);
}

void transpose_scales(const uint16_t* row_major, int64_t rows, int64_t cols, uint16_t* col_major, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if (cols % 32 != 0) {
        basalt::log::error("basalt", "prefill q8: transpose_scales cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nb = cols >> 5;
    const int64_t dst_ld = scale_plane_ld(rows);
    const dim3 blk(32, 8);
    const dim3 grd((unsigned) ((dst_ld + 31) / 32), (unsigned) ((nb + 7) / 8));
    transpose_scales_kernel<<<grd, blk, 0, (cudaStream_t) stream>>>(row_major, rows, nb, dst_ld, col_major);
    ck("transpose_scales");
}

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: quantize cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nblocks = rows * (cols >> 5);
    if (((uintptr_t) x & 15) == 0 && (ld & 3) == 0 && (((uintptr_t) act) & 3) == 0) {
        const unsigned grid = (unsigned) (((nblocks + 3) / 4 + 7) / 8);
        quantize_q8_planes_vec4_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    } else {
        const unsigned grid = (unsigned) ((nblocks + 7) / 8);
        quantize_q8_planes_scalar_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    }
    ck("quantize");
}

void quantize_h(const uint16_t* x, bool bf16, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: quantize cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nblocks = rows * (cols >> 5);
    if (((uintptr_t) x & 7) == 0 && (ld & 3) == 0 && (((uintptr_t) act) & 3) == 0) {
        quantize_q8_planes_h4_kernel<<<(unsigned) (((nblocks + 3) / 4 + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            x, bf16, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    } else {
        quantize_q8_planes_h_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            x, bf16, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    }
    ck("quantize_h");
}

void from_q8_0(const void* blocks, int64_t row0, int64_t rows, int64_t cols, int8_t* codes, uint16_t* scales_t,
               void* stream) {
    if (rows <= 0) return;
    if (cols % 32 != 0) {
        basalt::log::error("basalt", "prefill q8: from_q8_0 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nb = cols >> 5, sc_ld = scale_plane_ld(rows);
    const int64_t nblocks = rows * nb;
    from_q8_0_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(blocks), row0, rows, nb, sc_ld, codes, scales_t);
    if (sc_ld > rows) {
        const int64_t n = nb * (sc_ld - rows);
        zero_scale_tail_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(rows, nb, sc_ld, scales_t);
    }
    ck("from_q8_0");
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi,
                    void* stream) {
    if (rows <= 0 || nseg < 1) return;
    if (nseg > MAX_SEG || w_cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    if (volta_card()) {   // (Lapilli) a V100: gemm_v70_hmma_kernel (the tensor cores, the dp4a kernel's bits) or gemm_v70_kernel,
                          // one launch a segment (each the bits of its gemm alone)
        const float* a_sc = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + scale_off(rows, w_cols));
        const bool hmma = v70_hmma_on() && ((uintptr_t) act & 15) == 0;   // w_cols a multiple of 64: whole stages
        for (int i = 0; i < nseg; ++i) {
            const Segment& s = seg[i];
            if (s.rows <= 0 || !s.w_scales_t || ((uintptr_t) s.w & 3) != 0 || s.ld_dst < s.rows) {
                basalt::log::error("basalt", "prefill q8 (V100): segment %d: [%lld x %lld] matrix, ld %lld", i,
                                   (long long) s.rows, (long long) w_cols, (long long) s.ld_dst);
                std::exit(1);
            }
            if (hmma && ((uintptr_t) s.w & 15) == 0) {
                const dim3 grid((unsigned) ((s.rows + H70_ROWS - 1) / H70_ROWS), (unsigned) ((rows + H70_TOK - 1) / H70_TOK));
                gemm_v70_hmma_kernel<<<grid, H70_THREADS, 0, (cudaStream_t) stream>>>(
                    s.w, reinterpret_cast<const __half*>(s.w_scales_t), (int) scale_plane_ld(s.rows), (int) s.rows,
                    static_cast<const int8_t*>(act), a_sc, (int) act_scale_ld(rows), (int) rows, (int) w_cols, s.dst, s.ld_dst,
                    (int) epi, s.scale);
            } else {
                const dim3 grid((unsigned) ((s.rows + V70_ROWS - 1) / V70_ROWS), (unsigned) ((rows + V70_TOK - 1) / V70_TOK));
                gemm_v70_kernel<<<grid, V70_THREADS, 0, (cudaStream_t) stream>>>(
                    s.w, reinterpret_cast<const __half*>(s.w_scales_t), (int) scale_plane_ld(s.rows), (int) s.rows,
                    static_cast<const int8_t*>(act), a_sc, (int) act_scale_ld(rows), (int) rows, (int) w_cols, s.dst, s.ld_dst,
                    (int) epi, s.scale);
            }
        }
        ck("gemm (V100)");
        return;
    }
    static std::atomic<bool> configured[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < 64 && !configured[dev].load(std::memory_order_acquire)) {
        cudaFuncSetAttribute(gemm_64x64_ws_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<64, 64>());
        cudaFuncSetAttribute(gemm_128x128_u16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<128, 128>());
        configured[dev].store(true, std::memory_order_release);
    }
    int tiles_128 = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || s.rows % 2 != 0 || s.scale || !s.w_scales_t || ((uintptr_t) s.w & 15) != 0 ||
            ((uintptr_t) s.w_scales_t & 15) != 0 || ((uintptr_t) s.dst & (epi == Epilogue::StoreBF16 ? 3 : 7)) != 0 || s.ld_dst % 2 != 0 ||
            s.ld_dst < s.rows) {
            basalt::log::error("basalt", "prefill q8: segment %d: [%lld x %lld] matrix, ld %lld", i, (long long) s.rows,
                               (long long) w_cols, (long long) s.ld_dst);
            std::exit(1);
        }
        tiles_128 += (int) ((s.rows + 127) / 128);
    }
    const int tok_128 = (int) ((rows + 127) / 128);
    const bool use_128 = (rows >= 1024 && tiles_128 >= 32 && tok_128 * tiles_128 >= 800);
    const int bt = use_128 ? 128 : 64;
    const int br = use_128 ? 128 : 64;

    Args p{};
    tmap(&p.tm[0], act, rows, w_cols, bt);
    int tiles = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        tmap(&p.tm[1 + i], s.w, s.rows, w_cols, br);
        p.seg[i] = {reinterpret_cast<const __half*>(s.w_scales_t), s.dst, s.ld_dst, (int) s.rows,
                    (int) scale_plane_ld(s.rows), tiles};
        tiles += (int) ((s.rows + br - 1) / br);
    }
    p.a_scale = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + scale_off(rows, w_cols));
    p.nseg = nseg;
    p.ntok = (int) rows;
    p.tok_tiles = (int) ((rows + bt - 1) / bt);
    p.total_tiles = tiles;
    p.k_tiles = (int) ((w_cols + BK - 1) / BK);
    p.k_blocks = (int) (w_cols >> 5);
    p.a_sc_ld = (int) act_scale_ld(rows);
    p.epi = (int) epi;
    const unsigned grid = (unsigned) (p.tok_tiles * p.total_tiles);
    if (use_128) {
        gemm_128x128_u16_kernel<<<grid, 512, smem_bytes<128, 128>(), (cudaStream_t) stream>>>(p);
    } else {
        gemm_64x64_ws_kernel<<<grid, 160, smem_bytes<64, 64>(), (cudaStream_t) stream>>>(p);
    }
    ck("gemm");
}

void set_v70_kernel(int mode) { g_v70_kernel.store(mode, std::memory_order_relaxed); }

void gemm(const int8_t* w, const uint16_t* w_scales_t, int64_t w_rows, int64_t w_cols, const void* act, int64_t rows,
          float* dst, int64_t ld_dst, Epilogue epi, void* stream) {
    const Segment s{w, w_rows, w_scales_t, dst, ld_dst};
    gemm_segmented(&s, 1, w_cols, act, rows, epi, stream);
}

}  // namespace basalt::prefill::q8
