// src/prefill/mmq/mmq_volta_i8_funcs.cuh - (Lapilli, V100) the prompt products of the formats whose x tile holds int8 values in
// ggml's mma layout (Q2_0, Q5_0, Q2_K, Q3_K, Q6_K, MXFP4 and the i-quants), without the Ampere instruction.
//
// ggml's dots for them run mma.sync.m16n8k16 (s8 x s8 -> s32), which a V100 does not have: its emulation gathers every fragment
// with shuffles and multiplies with dp4a. Here the same tiles (ggml's loaders, unchanged) are read in place, two ways:
//   - with dp4a, a thread a row and a warp a column (the arrangement of mmq_dp4a_funcs.cuh, and its write-back);
//   - on Volta's own tensor cores, the int8 values as fp16 integers (the road of mmq_hmma_funcs.cuh): the widths J that are a
//     multiple of 16, when mmq_hmma_on().
// Both give the integer sums of the emulated path, then its float operations in its machine code's order (read in its SASS,
// sm_70, nvcc 12.6; all flush to zero), so the SAME BITS:
//   one scale a 32-value block    p = dx s;  sum = fma(d8, p, sum)
//   one a 16-value sub-block      t = fma(dx.0, s.0, dx.1 s.1);  sum = fma(d8, t, sum)
//   a scale and a min a block     p = dx d8;  sum = fma(p, s, sum);  sum = fma(mx, s8, sum)
//   Q2_K, both a sub-block        128 values, 32 at a time: t = fma(dx.0, s.0, dx.1 s.1), in the last 32 less
//                                 fma(mx.0, c.0, mx.1 c.1) with c the columns' code sums;  sum = fma(d8, t, sum);  then, for
//                                 the first 96 values' sub-blocks in order, sum = fma(-mx, s8, sum)
#pragma once

#include "mmq_hmma_funcs.cuh"

// how a format's tile carries its scales: 1 to 4 as listed above, 0: not one of these formats
static constexpr __host__ __device__ int mmq_i8_family(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_0: case GGML_TYPE_Q5_0: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS: case GGML_TYPE_MXFP4: return 1;
        case GGML_TYPE_Q3_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: return 2;
        case GGML_TYPE_IQ1_S: return 3;
        case GGML_TYPE_Q2_K: return 4;
        default: return 0;
    }
}

// the float operations of one block; s0 (and s1: the second sub-block) the integer sums, dx the tile's word of the block (and
// the next one), y8 the column's q8_1 word of the block
template <int F> static __device__ __forceinline__ float mmq_i8_add(const float acc, const float s0, const float s1, const int dx0,
                                                                    const int dx1, const int y8) {
    if constexpr (F == 1) {
        return __fmaf_rn(__int_as_float(y8), __fmul_rn(__int_as_float(dx0), s0), acc);
    } else if constexpr (F == 2) {
        return __fmaf_rn(__int_as_float(y8), __fmaf_rn(__int_as_float(dx0), s0, __fmul_rn(__int_as_float(dx1), s1)), acc);
    } else {
        const float2 x = __half22float2(basalt::kernels::bits_h2((unsigned) dx0)), y = __half22float2(basalt::kernels::bits_h2((unsigned) y8));
        return __fmaf_rn(x.y, y.y, __fmaf_rn(__fmul_rn(x.x, y.x), s0, acc));
    }
}

// Q2_K: one 32-value step (k01 = 0, 8, 16, 24 ints) into an accumulator, d8 the column's (scale of the first 64 values, of the
// last 64); c0 and c1 its codes' sums over the step's two sub-blocks, read in the last step alone
static __device__ __forceinline__ float mmq_q2k_add(const float acc, const float s0, const float s1, const int dm0, const int dm1,
                                                    const int d8, const int k01, const float c0, const float c1) {
    const float2 x0 = __half22float2(basalt::kernels::bits_h2((unsigned) dm0)), x1 = __half22float2(basalt::kernels::bits_h2((unsigned) dm1));
    const float2 d = __half22float2(basalt::kernels::bits_h2((unsigned) d8));
    float t = __fmaf_rn(x0.x, s0, __fmul_rn(x1.x, s1));
    if (k01 >= MMQ_TILE_NE_K * 3 / 4) t = __fadd_rn(t, -__fmaf_rn(x0.y, c0, __fmul_rn(x1.y, c1)));
    return __fmaf_rn(k01 < MMQ_TILE_NE_K / 2 ? d.x : d.y, t, acc);
}
// Q2_K: the mins of the first 96 values: xd the row's six (scale, min) words, ys the column's three words of two sums
static __device__ __forceinline__ float mmq_q2k_mins(float acc, const int * xd, const int * ys) {
#pragma unroll
    for (int q = 0; q < 3; ++q) {
        const float2 s = __half22float2(basalt::kernels::bits_h2((unsigned) ys[q]));
        acc = __fmaf_rn(-__high2float(basalt::kernels::bits_h2((unsigned) xd[2 * q])), s.x, acc);
        acc = __fmaf_rn(-__high2float(basalt::kernels::bits_h2((unsigned) xd[2 * q + 1])), s.y, acc);
    }
    return acc;
}
// the codes' sums of a column over four ints
static __device__ __forceinline__ float mmq_q2k_codes(const int * ys) {
    int c = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) c = ggml_cuda_dp4a(0x01010101, ys[q], c);
    return (float) c;
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_i8_dp4a(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback);
    constexpr int stride    = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int F         = mmq_i8_family(type);
    constexpr int per       = F == 2 || F == 4 ? 4 : 8;   // ints a scale covers
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
        const int k0 = k00 + k01;
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int * yc = &y[(j0 + threadIdx.y) * MMQ_TILE_Y_K];
            const int y8 = yc[F == 4 ? 0 : k01 / QI8_1];
            const bool codes = F == 4 && k01 >= MMQ_TILE_NE_K * 3 / 4;
            const float c0 = codes ? mmq_q2k_codes(yc + 4 + k01) : 0.0f, c1 = codes ? mmq_q2k_codes(yc + 4 + k01 + 4) : 0.0f;
#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int * xr = &x[(i0 + threadIdx.x) * stride];
                int s[2] = {0, 0};
#pragma unroll
                for (int q = 0; q < 8; ++q) s[q / per] = ggml_cuda_dp4a(xr[k0 + q], yc[4 + k01 + q], s[q / per]);
                float & acc = sum[j0 / nwarps * I / warp_size + i0 / warp_size];
                const int * xd = &xr[2 * MMQ_TILE_NE_K + k0 / per];
                if constexpr (F == 4) acc = mmq_q2k_add(acc, (float) s[0], (float) s[1], xd[0], xd[1], y8, k01, c0, c1);
                else acc = mmq_i8_add<F>(acc, (float) s[0], (float) s[1], xd[0], F == 2 ? xd[1] : 0, y8);
            }
        }
    }
    if constexpr (F == 4) {
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps)
#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                float & acc = sum[j0 / nwarps * I / warp_size + i0 / warp_size];
                acc = mmq_q2k_mins(acc, &x[(i0 + threadIdx.x) * stride + 2 * MMQ_TILE_NE_K + k00 / 4], &y[(j0 + threadIdx.y) * MMQ_TILE_Y_K + 1]);
            }
    }
}

template <ggml_type type, int J, bool fallback> static __device__ __forceinline__ void ggml_cuda_mmq_vec_dot_i8_hmma_tile(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    using S = mmq_hmma_shape<J>;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nthreads  = ggml_cuda_mmq_get_nthreads(type, J, fallback);
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback);
    static_assert(nthreads == 256 && warp_size == 32 && I == 128, "8 warps over 16 row blocks");
    constexpr int stride = ggml_cuda_mmq_get_sram_stride(type, J, fallback);
    constexpr int F      = mmq_i8_family(type);
    constexpr int per    = F == 2 || F == 4 ? 4 : 8;
    extern __shared__ int data_mul_mat_q[];   // the fp16 y tile lies after the x tile, as process_tile lays them out
    __half * yh = reinterpret_cast<__half *>(data_mul_mat_q + J + GGML_PAD(J * MMQ_TILE_Y_K, nthreads) + I * stride);
    mmq_hmma_y_to_half<J>(y, yh);
    __syncthreads();

    const int lane = threadIdx.x, ab = basalt::kernels::mma884_ab_index(lane);
    int rb0, cb0;
    mmq_hmma_place<J>(rb0, cb0);
    const int r0 = (lane & 1) + 4 * (lane >> 4), c0l = lane & 2;   // the lane's accumulators: rows r0 + {0, 2}, columns c0l + {0, 1, 4, 5}
#pragma unroll 1   // a loop: unrolled, the next block's fragments are loaded early and the registers overflow
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += 8) {
        const int k0 = k00 + k01;
        unsigned a[S::NRB][8][2];   // the lane's row (ab) of each row block
        int dx[S::NRB][2][2];       // the scales of its accumulator rows
#pragma unroll
        for (int r = 0; r < S::NRB; ++r) {
            const int * xq = &x[(8 * (rb0 + r) + ab) * stride + k0];
#pragma unroll
            for (int s = 0; s < 8; ++s) mmq_hmma_i8x4(xq[s], a[r][s][0], a[r][s][1]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int * xd = &x[(8 * (rb0 + r) + r0 + 2 * h) * stride + 2 * MMQ_TILE_NE_K + k0 / per];
                dx[r][h][0] = xd[0];
                dx[r][h][1] = per == 4 ? xd[1] : 0;
            }
        }
#pragma unroll
        for (int cb = 0; cb < S::NCB; ++cb) {
            unsigned b[8][2];   // the lane's column (ab) of the column block, from the fp16 copy
            const __half * yc = &yh[(8 * (cb0 + cb) + ab) * MMQ_HMMA_YHL + 4 * k01];
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const uint2 w = *reinterpret_cast<const uint2 *>(yc + 4 * s);
                b[s][0] = w.x;
                b[s][1] = w.y;
            }
            int y8[4];
            float codes[4][2] = {};   // Q2_K, the last step: the columns' code sums
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int * ys = &y[(8 * (cb0 + cb) + c0l + (c & 1) + 4 * (c >> 1)) * MMQ_TILE_Y_K];
                y8[c] = ys[F == 4 ? 0 : k01 / QI8_1];
                if (F == 4 && k01 >= MMQ_TILE_NE_K * 3 / 4) {
                    codes[c][0] = mmq_q2k_codes(ys + 4 + k01);
                    codes[c][1] = mmq_q2k_codes(ys + 4 + k01 + 4);
                }
            }
#pragma unroll
            for (int r = 0; r < S::NRB; ++r) {
                float c0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, c1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int s = 0; s < per; ++s) basalt::kernels::mma884(c0, a[r][s][0], a[r][s][1], b[s][0], b[s][1]);
                if constexpr (per == 4)
#pragma unroll
                    for (int s = 4; s < 8; ++s) basalt::kernels::mma884(c1, a[r][s][0], a[r][s][1], b[s][0], b[s][1]);
#pragma unroll
                for (int e = 0; e < 8; ++e) {   // element e: row r0 + (e & 2), column c0l + (e & 4) + (e & 1)
                    const int h = (e >> 1) & 1, c = (e & 1) + ((e >> 2) << 1);
                    float & acc = sum[(r * S::NCB + cb) * 8 + e];
                    if constexpr (F == 4) acc = mmq_q2k_add(acc, c0[e], c1[e], dx[r][h][0], dx[r][h][1], y8[c], k01, codes[c][0], codes[c][1]);
                    else acc = mmq_i8_add<F>(acc, c0[e], c1[e], dx[r][h][0], dx[r][h][1], y8[c]);
                }
            }
        }
    }
    if constexpr (F == 4) {
#pragma unroll
        for (int r = 0; r < S::NRB; ++r)
#pragma unroll
            for (int cb = 0; cb < S::NCB; ++cb)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int i = 8 * (rb0 + r) + basalt::kernels::mma884_c_row(lane, e), j = 8 * (cb0 + cb) + basalt::kernels::mma884_c_col(lane, e);
                    float & acc = sum[(r * S::NCB + cb) * 8 + e];
                    acc = mmq_q2k_mins(acc, &x[i * stride + 2 * MMQ_TILE_NE_K + k00 / 4], &y[j * MMQ_TILE_Y_K + 1]);
                }
    }
}
