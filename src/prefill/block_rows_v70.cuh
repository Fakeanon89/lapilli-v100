// src/prefill/block_rows_v70.cuh - (Lapilli, V100) a matrix row's Q8_0 or NVFP4 blocks turned to fp16 on their way into a product's shared
// memory, with the values of kernels::dequant_f16 and kernels::decode_f16.
#pragma once

#include "basalt/kernels/dense_decode.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::prefill::v70 {
namespace {

// KERNEL: from here to the next such line, what the CPU emulator compiles too
// A weight row for each of a warp's 32 lanes: lanes 0-7 take rows 0-3 and 8-11, which a product's stage keeps in different banks.
__device__ __forceinline__ int row_of(int lane) { return (lane & 19) | (lane & 4) << 1 | (lane & 8) >> 1; }

// The compiler keeps x in a register, rather than computing it again at each step.
__device__ __forceinline__ void kept(unsigned& x) { asm volatile("" : "+r"(x)); }

// Two fp16 a word, the first one low.
__device__ __forceinline__ unsigned mul2(unsigned a, unsigned b) {
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ unsigned add2(unsigned a, unsigned b) {
    const __half2 h = __hadd2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const unsigned*>(&h);
}
// Eight int8 codes (c0 the lowest byte of `lo`, each with its sign bit flipped) times the fp16 scale s (twice a word): a code becomes an
// exact half (1024 + (code + 128) built in the mantissa, minus 1152), and its product is rounded once, as dequant_f16's.
__device__ __forceinline__ uint4 eight(unsigned lo, unsigned hi, unsigned s) {
    const auto pair = [&](unsigned codes, unsigned which) { return mul2(add2(__byte_perm(codes, 0x64646464u, which), 0xE480E480u), s); };
    return make_uint4(pair(lo, 0x4140), pair(lo, 0x4342), pair(hi, 0x4140), pair(hi, 0x4342));
}

// The nine words of four bytes from the g-th on of three 16-byte ones, g < 4: where a block lies that starts in the first of them.
__device__ __forceinline__ void nine_words(const uint4 (&v)[3], int g, unsigned (&r)[12]) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        r[4 * k] = v[k].x;
        r[4 * k + 1] = v[k].y;
        r[4 * k + 2] = v[k].z;
        r[4 * k + 3] = v[k].w;
    }
    const bool two = (g & 2) != 0, one = (g & 1) != 0;
#pragma unroll
    for (int k = 0; k < 10; ++k) r[k] = two ? r[k + 2] : r[k];
#pragma unroll
    for (int k = 0; k < 9; ++k) r[k] = one ? r[k + 1] : r[k];
}

// The 32 values of a Q8_0 block (34 bytes: an fp16 scale, 32 int8) that starts 2 g bytes into the first of three 16-byte words.
__device__ __forceinline__ void block_values(const uint4 (&v)[3], int g, uint4 (&o)[4]) {
    unsigned r[12];
    nine_words(v, g >> 1, r);
    const bool half = (g & 1) != 0;
    const unsigned s = __byte_perm(r[0], 0, half ? 0x3232 : 0x1010), n = half ? 32 : 16;
#pragma unroll
    for (int c = 0; c < 4; ++c)
        o[c] = eight(__funnelshift_rc(r[2 * c], r[2 * c + 1], n) ^ 0x80808080u, __funnelshift_rc(r[2 * c + 1], r[2 * c + 2], n) ^ 0x80808080u, s);
}

// A lane's weight row of Q8_0 blocks, read as the aligned 16-byte words around each: a block that starts 2 g bytes into its first word
// ends in the second one after it.  All three are read every time: a word kept from the block before would be moved on its arrival, and the
// products would wait for it.  (The last word of the matrix may reach past its end: never past the 16 bytes that hold it.)
struct Row {
    const uint4* first;   // the word of the row's first byte
    int lead;             // and that byte's place in it, by pairs

    __device__ __forceinline__ void start(const uint8_t* row) {
        const int past = (int) (reinterpret_cast<uint64_t>(row) & 15);
        first = reinterpret_cast<const uint4*>(row - past);
        lead = past >> 1;
    }
    __device__ __forceinline__ void load(int b, uint4 (&v)[3]) const {
        const uint4* const p = first + ((lead + 17 * b) >> 3);
#pragma unroll
        for (int k = 0; k < 3; ++k) v[k] = __ldg(p + k);
    }
    __device__ __forceinline__ void values(int b, const uint4 (&v)[3], uint4 (&o)[4]) const { block_values(v, (lead + 17 * b) & 7, o); }
};

// The eight values of an NVFP4 code word, times the scale s (twice a word): byte j of it holds the code of value j in its low nibble
// (`low`), that of value 8 + j in its high one (`high`).  A code's fp16 has nothing in its low byte: the tables give the high ones.
__device__ __forceinline__ void fp4_values(unsigned q, unsigned s, unsigned (&low)[2], unsigned (&high)[2]) {
    using namespace basalt::kernels;
    const unsigned sign = ((q >> 1) & 0x44444444u) | 0x32103210u;
    const auto four = [](unsigned n, unsigned pick) { return __byte_perm(__byte_perm(kFp4T0, kFp4T1, n), __byte_perm(kFp4T2, kFp4T3, n), pick); };
    const unsigned a = four(q, sign), b = four(q >> 16, sign >> 16);   // values 0, 8, 1, 9, and 2, 10, 3, 11
    low[0] = mul2(__byte_perm(0u, a, 0x6040), s);
    low[1] = mul2(__byte_perm(0u, b, 0x6040), s);
    high[0] = mul2(__byte_perm(0u, a, 0x7050), s);
    high[1] = mul2(__byte_perm(0u, b, 0x7050), s);
}

// A lane's weight row of NVFP4 blocks: 64 values in 36 bytes, four UE4M3 scales of 16 values each, then their E2M1 codes, eight bytes for
// 16 values.  A block starts on four bytes and ends in the second 16-byte word after its first one.
struct Fp4Row {
    const uint4* first;   // the word of the row's first byte
    int lead;             // and that byte's place in it, by fours

    __device__ __forceinline__ void start(const uint8_t* row) {
        const int past = (int) (reinterpret_cast<uint64_t>(row) & 15);
        first = reinterpret_cast<const uint4*>(row - past);
        lead = past >> 2;
    }
    __device__ __forceinline__ void load(int b, uint4 (&v)[3]) const {
        const uint4* const p = first + ((lead + 9 * b) >> 2);
#pragma unroll
        for (int k = 0; k < 3; ++k) v[k] = __ldg(p + k);
    }
    __device__ __forceinline__ void values(int b, const uint4 (&v)[3], uint4 (&o)[8]) const {
        unsigned r[12];
        nine_words(v, (lead + 9 * b) & 3, r);
#pragma unroll
        for (int g = 0; g < 4; ++g) sixteen(r[0] >> (8 * g), r[1 + 2 * g], r[2 + 2 * g], o[2 * g], o[2 * g + 1]);
    }
    /// The block's first 32 values, or its last (h = 1).
    __device__ __forceinline__ void half(int b, int h, const uint4 (&v)[3], uint4 (&o)[4]) const {
        unsigned r[12];
        nine_words(v, (lead + 9 * b) & 3, r);
        const unsigned s = h ? r[0] >> 16 : r[0];
#pragma unroll
        for (int g = 0; g < 2; ++g) sixteen(s >> (8 * g), h ? r[5 + 2 * g] : r[1 + 2 * g], h ? r[6 + 2 * g] : r[2 + 2 * g], o[2 * g], o[2 * g + 1]);
    }
    static __device__ __forceinline__ void sixteen(unsigned scale, unsigned q0, unsigned q1, uint4& a, uint4& b) {
        const unsigned s = basalt::kernels::nvfp4_scale_h2(scale);
        unsigned l0[2], h0[2], l1[2], h1[2];
        fp4_values(q0, s, l0, h0);
        fp4_values(q1, s, l1, h1);
        a = make_uint4(l0[0], l0[1], l1[0], l1[1]);
        b = make_uint4(h0[0], h0[1], h1[0], h1[1]);
    }
};
// KERNEL: end

}  // namespace
}  // namespace basalt::prefill::v70
