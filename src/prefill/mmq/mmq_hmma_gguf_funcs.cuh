// src/prefill/mmq/mmq_hmma_gguf_funcs.cuh - (Lapilli, V100) the Q4_K, Q5_K, Q5_1 and Q8_0 x q8_1 prompt products on Volta's
// tensor cores, with the SAME BITS as the dp4a path: the road of mmq_hmma_funcs.cuh (NVFP4) for the GGUF formats. Only the
// instances of those formats include it, after mmq.cuh.
//
// Q4_K, Q5_K, Q5_1 and Q8_0 take the same road (the two dots after NVFP4's): the loaders, the tiles and the sums
// of mmq_dp4a_funcs.cuh.  A 32-value block's integer sum s stays under 2^24 (|s| <= 32 x 128 x 127; times a K-quant's scale,
// 63 x 32 x 31 x 127), so the accumulation and the product by the scale are exact in fp32, and the float operations after it are
// those of the dp4a path's machine code, in its order (read in its SASS, sm_70, nvcc 12.6; all flush to zero):
//   Q8_0         p = dx d8;  sum = fma(p, s, sum)
//   Q5_1         (d, m) = (dx, mx) x (d8, s8), two fp16 products;  r = fma(d, s, m);  sum = r + sum
//   Q4_K, Q5_K   64 values, blocks 0 and 1:  d = fma(d8.1, sc.1 s.1, d8.0 (sc.0 s.0));  m = fma(s8.1, mn.1, s8.0 mn.0);
//                r = fma(d, dx, -(m mx));  sum = r + sum
// A K-quant's scale goes into the weights instead: code x scale <= 31 x 63 = 1953 is an fp16 integer, so the tensor cores sum
// sc s itself (one conversion does both: (1024 + code) sc - 1024 sc, every term exact).
#pragma once

#include "mmq_hmma_funcs.cuh"

// four codes of 0 to 31, one a byte, times a scale of 0 to 63 (s2: the scale twice, k2: -1024 times it, as fp16), exactly
static __device__ __forceinline__ void mmq_hmma_u8x4_scaled(const unsigned w, const __half2 s2, const __half2 k2, unsigned (&h)[2]) {
    h[0] = basalt::kernels::h2_bits(__hfma2(basalt::kernels::bits_h2(__byte_perm(w, 0x64646464u, 0x4140)), s2, k2));
    h[1] = basalt::kernels::h2_bits(__hfma2(basalt::kernels::bits_h2(__byte_perm(w, 0x64646464u, 0x4342)), s2, k2));
}

// Q4_K and Q5_K: two blocks of 32 values at a time
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_kquant_q8_1_hmma_yh(
        const int * __restrict__ x, const int * __restrict__ y, const __half * __restrict__ yh, float * __restrict__ sum,
        const int k00) {
    using S = mmq_hmma_shape<J>;
    constexpr int I = ggml_cuda_mmq_get_I(type, J, fallback);
    static_assert(I == 128, "the tile's 16 row blocks");
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(type, I);
    const int   * x_qs = (const int *) x;
    const half2 * x_dm = (const half2 *) (x_qs + txs.qs);
    const int   * x_sc = (const int *) (x_dm + txs.dm);
    const int lane = threadIdx.x, ab = basalt::kernels::mma884_ab_index(lane);
    int rb0, cb0;
    mmq_hmma_place<J>(rb0, cb0);
    const int r0 = (lane & 1) + 4 * (lane >> 4), c0l = lane & 2;   // the lane's accumulators: rows r0 + {0, 2}, columns c0l + {0, 1, 4, 5}

#pragma unroll 1   // a loop: unrolled, the next 64 values' fragments are loaded early and the registers overflow
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 16) {
        const int k0 = k00 + k01;
        // a row's scales (bytes 0 and 1) and mins (bytes 8 and 9) of the two blocks
        const auto scales = [&](const int i) {
            return (const uint8_t *) &x_sc[i * (MMQ_TILE_NE_K / 8) + i / 8 + k00 / 32] + 2 * (k01 / 16);
        };
        unsigned a[S::NRB][16][2];   // the lane's row (ab) of each row block, its codes times their scale
        float mn[S::NRB][2][2];      // the mins of the lane's accumulator rows
#pragma unroll
        for (int r = 0; r < S::NRB; ++r) {
            const int row = 8 * (rb0 + r) + ab;
            const uint8_t * p = scales(row);
            __half2 s2[2], k2[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const __half s = __float2half((float) p[q]), k = __float2half(-1024.0f * (float) p[q]);
                s2[q] = __halves2half2(s, s);
                k2[q] = __halves2half2(k, k);
            }
            if constexpr (type == GGML_TYPE_Q4_K) {   // the nibbles packed: block 0 in the low ones
                const int * xq = &x_qs[row * (MMQ_TILE_NE_K + 1) + k0 / 2];
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                    const unsigned v = (unsigned) xq[s];
                    mmq_hmma_u8x4_scaled(v & 0x0F0F0F0Fu, s2[0], k2[0], a[r][s]);
                    mmq_hmma_u8x4_scaled((v >> 4) & 0x0F0F0F0Fu, s2[1], k2[1], a[r][8 + s]);
                }
            } else {
                const int * xq = &x_qs[row * (2 * MMQ_TILE_NE_K + 1) + k0];
#pragma unroll
                for (int s = 0; s < 16; ++s) mmq_hmma_u8x4_scaled((unsigned) xq[s], s2[s / 8], k2[s / 8], a[r][s]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint8_t * m = scales(8 * (rb0 + r) + r0 + 2 * h) + 8;
                mn[r][h][0] = (float) m[0];
                mn[r][h][1] = (float) m[1];
            }
        }
#pragma unroll
        for (int cb = 0; cb < S::NCB; ++cb) {
            unsigned b[16][2];   // the lane's column (ab) of the column block, from the fp16 copy
            const __half * yc = &yh[(8 * (cb0 + cb) + ab) * MMQ_HMMA_YHL + 4 * k01];
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                const uint2 w = *reinterpret_cast<const uint2 *>(yc + 4 * s);
                b[s][0] = w.x;
                b[s][1] = w.y;
            }
            unsigned y8[4][2];   // columns c0l + {0, 1, 4, 5} of the block: each q8_1 block's scale and sum, as fp16
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int q = 0; q < 2; ++q)
                    y8[c][q] = (unsigned) y[(8 * (cb0 + cb) + c0l + (c & 1) + 4 * (c >> 1)) * MMQ_TILE_Y_K + k01 / QI8_1 + q];
#pragma unroll
            for (int r = 0; r < S::NRB; ++r) {
                float c0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, c1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int s = 0; s < 8; ++s) basalt::kernels::mma884(c0, a[r][s][0], a[r][s][1], b[s][0], b[s][1]);
#pragma unroll
                for (int s = 8; s < 16; ++s) basalt::kernels::mma884(c1, a[r][s][0], a[r][s][1], b[s][0], b[s][1]);
#pragma unroll
                for (int c = 0; c < 4; ++c) {   // column c0l + (c & 1) + 4 (c >> 1): elements (c & 1) + 4 (c >> 1) + {0, 2}
                    const float2 y0 = __half22float2(basalt::kernels::bits_h2(y8[c][0])), y1 = __half22float2(basalt::kernels::bits_h2(y8[c][1]));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {   // row r0 + 2 h
                        const int e = (c & 1) + 4 * (c >> 1) + 2 * h;
                        const float2 dm = __half22float2(x_dm[8 * (rb0 + r) + r0 + 2 * h]);
                        float & acc = sum[(r * S::NCB + cb) * 8 + e];
                        // explicit roundings: -use_fast_math may not regroup them
                        const float d = __fmaf_rn(y1.x, c1[e], __fmul_rn(y0.x, c0[e]));
                        const float m = __fmaf_rn(y1.y, mn[r][h][1], __fmul_rn(y0.y, mn[r][h][0]));
                        acc = __fadd_rn(__fmaf_rn(d, dm.x, -__fmul_rn(m, dm.y)), acc);
                    }
                }
            }
        }
    }
}

// Q5_1 and Q8_0: a block of 32 values at a time
template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_q81_q8_1_hmma_yh(
        const int * __restrict__ x, const int * __restrict__ y, const __half * __restrict__ yh, float * __restrict__ sum,
        const int k00) {
    using S = mmq_hmma_shape<J>;
    constexpr int I = ggml_cuda_mmq_get_I(type, J, fallback);
    static_assert(I == 128, "the tile's 16 row blocks");
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(type, I);
    constexpr bool q51 = type == GGML_TYPE_Q5_1;
    const int * x_qs = (const int *) x;
    const int * x_f  = x_qs + txs.qs;                  // a block's d (Q8_0, float) or d and min (Q5_1, half2)
    const int lane = threadIdx.x, ab = basalt::kernels::mma884_ab_index(lane);
    int rb0, cb0;
    mmq_hmma_place<J>(rb0, cb0);
    const int r0 = (lane & 1) + 4 * (lane >> 4), c0l = lane & 2;   // the lane's accumulators, as above

#pragma unroll 1   // a loop, as above
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
        const int k0 = k00 + k01;
        unsigned a[S::NRB][8][2];
        int xd[S::NRB][2];
#pragma unroll
        for (int r = 0; r < S::NRB; ++r) {
            const int * xq = &x_qs[(8 * (rb0 + r) + ab) * (2 * MMQ_TILE_NE_K + 1) + k0];
#pragma unroll
            for (int s = 0; s < 8; ++s) mmq_hmma_i8x4(xq[s], a[r][s][0], a[r][s][1]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int i = 8 * (rb0 + r) + r0 + 2 * h;
                xd[r][h] = q51 ? x_f[i * (MMQ_TILE_NE_K / QI5_1) + i / QI5_1 + k0 / QI8_1]
                               : x_f[i * (2 * MMQ_TILE_NE_K / QI8_0) + i / (QI8_0 / 2) + k0 / QI8_0];
            }
        }
#pragma unroll
        for (int cb = 0; cb < S::NCB; ++cb) {
            unsigned b[8][2];
            const __half * yc = &yh[(8 * (cb0 + cb) + ab) * MMQ_HMMA_YHL + 4 * k01];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint2 w = *reinterpret_cast<const uint2 *>(yc + 4 * s);
                b[s][0] = w.x;
                b[s][1] = w.y;
            }
            int y8[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) y8[c] = y[(8 * (cb0 + cb) + c0l + (c & 1) + 4 * (c >> 1)) * MMQ_TILE_Y_K + k01 / QI8_1];
#pragma unroll
            for (int r = 0; r < S::NRB; ++r) {
                float c0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int s = 0; s < 8; ++s) basalt::kernels::mma884(c0, a[r][s][0], a[r][s][1], b[s][0], b[s][1]);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int h = (e >> 1) & 1, c = (e & 1) + ((e >> 2) << 1);
                    float & acc = sum[(r * S::NCB + cb) * 8 + e];
                    if constexpr (q51) {
                        const float2 f = __half22float2(__hmul2(basalt::kernels::bits_h2((unsigned) xd[r][h]), basalt::kernels::bits_h2((unsigned) y8[c])));
                        acc = __fadd_rn(__fmaf_rn(f.x, c0[e], f.y), acc);
                    } else {
                        acc = __fmaf_rn(__fmul_rn(__int_as_float(xd[r][h]), __int_as_float(y8[c])), c0[e], acc);
                    }
                }
            }
        }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_gguf_q8_1_hmma_yh(
        const int * __restrict__ x, const int * __restrict__ y, const __half * __restrict__ yh, float * __restrict__ sum,
        const int k00) {
    if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) ggml_cuda_mmq_vec_dot_kquant_q8_1_hmma_yh<type, J, fallback>(x, y, yh, sum, k00);
    else ggml_cuda_mmq_vec_dot_q81_q8_1_hmma_yh<type, J, fallback>(x, y, yh, sum, k00);
}
