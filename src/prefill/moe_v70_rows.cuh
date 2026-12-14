// src/prefill/moe_v70_rows.cuh - (Lapilli, V100) the weight formats moe_v70.cu reads: a lane holds one weight row of its tile,
// reads it 32 values of K at a time and turns them into fp16 for the tensor cores, without a table in shared memory.
//
// Format<TY> says how a ggml block lies (BLOCK bytes for VALUES values), what a lane keeps between two steps (WORDS words) and
// the factor of what it emits (SCALE): `load` issues the loads of step i (32 values), `emit` gives its four chunks of eight
// values from them. A weight is SCALE times its value, with the roundings of fp16: one of the block's scale (and one of its min),
// one of the product. 64 keeps the smallest weights of a GGUF file normal numbers; NVFP4's, which the file holds near 2688
// times smaller than its largest, take 1 and are exact.
//
// A row starts on four bytes. A format whose blocks start on two bytes, or one, reads the words around them and shifts.
//
// The file compiles for the host too: only the instructions below differ, and tests/prefill/moe_v70_rows_test.cpp checks every
// format's values against ggml's own decoders with the code the kernels run. The codebooks are ggml's (MIT, see
// THIRD_PARTY_LICENSES); so are the bit layouts (mmq/mmq_load_tiles.cuh).
#pragma once

#include "basalt/ggml/ggml.h"

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define V70_FN __device__ __forceinline__
#define V70_BOTH __host__ __device__
#else
#include <algorithm>
#include <cmath>
#include <cstring>
#define V70_FN inline
#define V70_BOTH
#ifndef __device__
#define __device__
#endif
struct uint2 { unsigned x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
#endif

#if defined(__CUDA_ARCH__)
#define V70_UNROLL _Pragma("unroll")
#else
#define V70_UNROLL
#endif

#define GGML_COMMON_IMPL_CUDA   // the codebooks, as device tables (plain ones on the host)
#include "basalt/ggml/ggml_common.h"

namespace basalt::prefill::v70 {
namespace rows {

// ---------------------------------------------------------------- the instructions. A pair of fp16 is a word: the first value low.
#if defined(__CUDACC__)
V70_FN __half2 half2_of(unsigned v) { return *reinterpret_cast<const __half2*>(&v); }
V70_FN unsigned bits_of(__half2 v) { return *reinterpret_cast<const unsigned*>(&v); }
/// byte i of the result: byte (nibble i of s) & 7 of {a, b}
V70_FN unsigned perm(unsigned a, unsigned b, unsigned s) { return __byte_perm(a, b, s); }
/// the word n <= 32 bits into {lo, hi}
V70_FN unsigned shift(unsigned lo, unsigned hi, unsigned n) { return __funnelshift_rc(lo, hi, n); }
V70_FN unsigned ones(unsigned v) { return (unsigned) __popc(v); }
V70_FN unsigned add2(unsigned a, unsigned b) { return bits_of(__hadd2(half2_of(a), half2_of(b))); }
V70_FN unsigned mul2(unsigned a, unsigned b) { return bits_of(__hmul2(half2_of(a), half2_of(b))); }
V70_FN unsigned fma2(unsigned a, unsigned b, unsigned c) { return bits_of(__hfma2(half2_of(a), half2_of(b), half2_of(c))); }
#else
inline unsigned perm(unsigned a, unsigned b, unsigned s) {
    const uint64_t v = (uint64_t) b << 32 | a;
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) r |= (unsigned) (v >> (8 * ((s >> (4 * i)) & 7)) & 0xFF) << (8 * i);
    return r;
}
inline unsigned shift(unsigned lo, unsigned hi, unsigned n) { return n >= 32 ? hi : (unsigned) (((uint64_t) hi << 32 | lo) >> n); }
inline unsigned ones(unsigned v) {
    unsigned n = 0;
    for (; v; v &= v - 1) ++n;
    return n;
}
inline double value_of(unsigned h) {   // fp16 bits (the low 16)
    const int e = (int) (h >> 10 & 31), m = (int) (h & 1023);
    const double v = e == 31 ? (m ? NAN : INFINITY) : std::ldexp(e ? 1024 + m : m, (e ? e : 1) - 25);
    return h & 0x8000u ? -v : v;
}
inline unsigned half_of(double v) {    // to the nearest fp16, ties to even
    const unsigned s = std::signbit(v) ? 0x8000u : 0u;
    const double a = std::fabs(v);
    if (std::isnan(v)) return 0x7E00u;
    if (a >= 65520.0) return s | 0x7C00u;
    if (a == 0) return s;
    int e;
    (void) std::frexp(a, &e);                     // a in [2^(e-1), 2^e)
    const int q = std::max(e - 11, -24);          // the weight of the last bit
    const auto n = (unsigned) std::nearbyint(std::ldexp(a, -q));
    return s | (n + (unsigned) ((q + 24) << 10)); // a carry goes to the next exponent
}
// a b + c with one rounding: a b is exact in a double; a sum that is not keeps its last bit odd, so fp16 rounds it as the exact one
inline double sum_odd(double p, double c) {
    double r = p + c;
    if (!std::isfinite(r)) return r;
    const double t = r - p, err = (p - (r - t)) + (c - t);
    if (err != 0) {
        uint64_t b;
        std::memcpy(&b, &r, 8);
        if (!(b & 1)) b += (err > 0) == (r > 0) ? 1 : -1;
        std::memcpy(&r, &b, 8);
    }
    return r;
}
inline unsigned fma1(unsigned a, unsigned b, unsigned c) { return half_of(sum_odd(value_of(a) * value_of(b), value_of(c))); }
inline unsigned mul1(unsigned a, unsigned b) { return half_of(value_of(a) * value_of(b)); }
inline unsigned add1(unsigned a, unsigned b) { return half_of(value_of(a) + value_of(b)); }
inline unsigned add2(unsigned a, unsigned b) { return add1(a & 0xFFFF, b & 0xFFFF) | add1(a >> 16, b >> 16) << 16; }
inline unsigned mul2(unsigned a, unsigned b) { return mul1(a & 0xFFFF, b & 0xFFFF) | mul1(a >> 16, b >> 16) << 16; }
inline unsigned fma2(unsigned a, unsigned b, unsigned c) {
    return fma1(a & 0xFFFF, b & 0xFFFF, c & 0xFFFF) | fma1(a >> 16, b >> 16, c >> 16) << 16;
}
#endif

// ---------------------------------------------------------------- shared by the formats
V70_FN unsigned lo2(unsigned v) { return perm(v, 0, 0x1010); }   // the first fp16 twice
V70_FN unsigned hi2(unsigned v) { return perm(v, 0, 0x3232); }   // the second one twice
constexpr unsigned X64 = 0x54005400u;        // 64, twice
V70_BOTH constexpr unsigned less(unsigned n) { return (0xE400u | n) * 0x00010001u; }   // -(1024 + n), twice, for n < 1024
/// the integer n < 1024 as fp16, twice
V70_FN unsigned int2h(unsigned n) { return add2((0x6400u | n) * 0x00010001u, less(0)); }

V70_FN unsigned word(const uint8_t* p) { return *reinterpret_cast<const unsigned*>(p); }
V70_FN unsigned half_word(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
/// N words from a four-byte boundary on
template <int N, int W>
V70_FN void words(const uint8_t* p, unsigned (&r)[W], int at) {
    V70_UNROLL
    for (int k = 0; k < N; ++k) r[at + k] = word(p + 4 * k);
}

/// Four codes below 256, one a byte of v: 0x6400 | code is 1024 + code in fp16, and `k` (less) takes the 1024 and the code's bias
/// off, exactly. Then s code, or s code + m.
V70_FN uint2 times4(unsigned v, unsigned k, unsigned s) {
    return {mul2(add2(perm(v, 0x64646464u, 0x4140), k), s), mul2(add2(perm(v, 0x64646464u, 0x4342), k), s)};
}
V70_FN uint2 scaled4(unsigned v, unsigned s, unsigned m) {
    return {fma2(add2(perm(v, 0x64646464u, 0x4140), less(0)), s, m), fma2(add2(perm(v, 0x64646464u, 0x4342), less(0)), s, m)};
}
V70_FN uint4 join(uint2 a, uint2 b) { return {a.x, a.y, b.x, b.y}; }
V70_FN uint4 times8(unsigned v0, unsigned v1, unsigned k, unsigned s) { return join(times4(v0, k, s), times4(v1, k, s)); }
V70_FN uint4 scaled8(unsigned v0, unsigned v1, unsigned s, unsigned m) { return join(scaled4(v0, s, m), scaled4(v1, s, m)); }

/// the low four bits of b, one a byte
V70_FN unsigned spread4(unsigned b) { return ((b & 15u) * 0x00204081u) & 0x01010101u; }

/// Four fp16 whose low bytes are zero, from their high bytes, times s
V70_FN uint2 high4(unsigned h, unsigned s) { return {mul2(perm(0, h, 0x5040), s), mul2(perm(0, h, 0x7060), s)}; }

/// The entries of a table of 16 bytes (t0 to t3) the eight nibbles of q name: x the low nibbles', y the high ones' (llama.cpp's
/// get_int_from_table_16)
V70_FN uint2 table16(unsigned q, unsigned t0, unsigned t1, unsigned t2, unsigned t3) {
    const unsigned pick = 0x32103210u | ((q & 0x88888888u) >> 1);
    const unsigned a = perm(perm(t0, t1, q), perm(t2, t3, q), pick);
    const unsigned b = perm(perm(t0, t1, q >> 16), perm(t2, t3, q >> 16), pick >> 16);
    return {perm(a, b, 0x6420), perm(a, b, 0x7531)};
}
/// the fp16 high bytes of the FP4 codes' doubled values (0 1 2 3 4 6 8 12, then negative)
V70_FN uint2 fp4_codes(unsigned q) { return table16(q, 0x42403C00u, 0x4A484644u, 0xC2C0BC00u, 0xCAC8C6C4u); }
/// IQ4's values plus 128
V70_FN uint2 nl_codes(unsigned q) { return table16(q, 0x3F2D1801u, 0x766A5D4Fu, 0xA6998D81u, 0xF1D9C5B5u); }

/// Eight values below 256 (x0, x1) with the signs of `sgn` (bit j: value j is negative), times s
V70_FN uint4 signed8(unsigned x0, unsigned x1, unsigned sgn, unsigned s) {
    const auto f = [&](unsigned v, unsigned b) {
        const unsigned m = ((b & 15u) * 0x10204080u) & 0x80808080u;   // a sign bit on top of each byte
        return uint2{mul2(add2(perm(v, 0x64646464u, 0x4140), less(0)), s ^ perm(0, m, 0x5040)),
                     mul2(add2(perm(v, 0x64646464u, 0x4342), less(0)), s ^ perm(0, m, 0x7060))};
    };
    return join(f(x0, sgn), f(x1, sgn >> 4));
}
/// ggml's seven sign bits and the eighth that makes their number even
V70_FN unsigned signs7(unsigned v) { return (v & 127u) | (ones(v & 127u) & 1u) << 7; }

/// a K-quant super-block's scale and min for its 32-value block b, as {64 d sc, -64 dmin mn} (scales[12] in y, z, w)
V70_FN unsigned k_scale(unsigned dm, unsigned y, unsigned z, unsigned w, int b) {
    const int sh = 8 * (b & 3);
    const unsigned sc = b < 4 ? (y >> sh) & 63u : ((w >> sh) & 15u) | ((y >> (sh + 2)) & 0x30u);
    const unsigned mn = b < 4 ? (z >> sh) & 63u : ((w >> (sh + 4)) & 15u) | ((z >> (sh + 2)) & 0x30u);
    return mul2(mul2(dm, 0xD4005400u), add2(0x64006400u | sc | mn << 16, less(0)));
}

// ---------------------------------------------------------------- the formats
template <int TY>
struct Format;

template <>
struct Format<GGML_TYPE_Q4_K> {   // {fp16 d, dmin; 12 bytes of 6-bit scales and mins; 128 bytes of nibbles}
    static constexpr int BLOCK = 144, VALUES = 256, WORDS = 12;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        if (i & 1) return;   // two steps share 32 bytes: the low nibbles, then the high ones
        const uint4* b = reinterpret_cast<const uint4*>(p + (i >> 3) * BLOCK);
        if ((i & 7) == 0) put(r, 0, b[0]);
        put(r, 4, b[1 + (i & 6)]);
        put(r, 8, b[2 + (i & 6)]);
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const unsigned sm = k_scale(r[0], r[1], r[2], r[3], i & 7), s = lo2(sm), m = hi2(sm);
        const int sh = 4 * (i & 1);
        V70_UNROLL
        for (int c = 0; c < 4; ++c) o[c] = scaled8((r[4 + 2 * c] >> sh) & 0x0F0F0F0Fu, (r[5 + 2 * c] >> sh) & 0x0F0F0F0Fu, s, m);
    }
    template <int W>
    static V70_FN void put(unsigned (&r)[W], int at, const uint4& v) {
        r[at] = v.x;
        r[at + 1] = v.y;
        r[at + 2] = v.z;
        r[at + 3] = v.w;
    }
};

template <>
struct Format<GGML_TYPE_Q5_K> {   // Q4_K with 32 bytes before the nibbles: bit b of byte j, the high bit of value j of 32-value block b
    static constexpr int BLOCK = 176, VALUES = 256, WORDS = 20;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        if (i & 1) return;
        using K = Format<GGML_TYPE_Q4_K>;
        const uint4* b = reinterpret_cast<const uint4*>(p + (i >> 3) * BLOCK);
        if ((i & 7) == 0) {
            K::put(r, 0, b[0]);
            K::put(r, 12, b[1]);
            K::put(r, 16, b[2]);
        }
        K::put(r, 4, b[3 + (i & 6)]);
        K::put(r, 8, b[4 + (i & 6)]);
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const unsigned sm = k_scale(r[0], r[1], r[2], r[3], i & 7), s = lo2(sm), m = hi2(sm);
        const int sh = 4 * (i & 1), b = i & 7;
        const auto f = [&](int k) { return ((r[4 + k] >> sh) & 0x0F0F0F0Fu) | ((r[12 + k] >> b) & 0x01010101u) << 4; };
        V70_UNROLL
        for (int c = 0; c < 4; ++c) o[c] = scaled8(f(2 * c), f(2 * c + 1), s, m);
    }
};

template <>
struct Format<GGML_TYPE_Q5_1> {   // {fp16 d, m; 32 high bits; 32 nibbles: the low ones first}
    static constexpr int BLOCK = 24, VALUES = 32, WORDS = 6;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        const uint2* w = reinterpret_cast<const uint2*>(p + i * BLOCK);
        V70_UNROLL
        for (int k = 0; k < 3; ++k) {
            const uint2 v = w[k];
            r[2 * k] = v.x;
            r[2 * k + 1] = v.y;
        }
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int, uint4 (&o)[4]) {
        const unsigned sm = mul2(r[0], X64), s = lo2(sm), m = hi2(sm);
        const auto f = [&](int k) { return ((r[2 + (k & 3)] >> (k & 4)) & 0x0F0F0F0Fu) | spread4(r[1] >> (4 * k)) << 4; };   // values 4 k to 4 k + 3
        V70_UNROLL
        for (int c = 0; c < 4; ++c) o[c] = scaled8(f(2 * c), f(2 * c + 1), s, m);
    }
};

template <>
struct Format<GGML_TYPE_Q5_0> {   // {fp16 d; 32 high bits; 32 nibbles}: 22 bytes
    static constexpr int BLOCK = 22, VALUES = 32, WORDS = 6;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) { words<6>(p + i * BLOCK - 2 * (i & 1), r, 0); }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const int n = i & 1 ? 32 : 16;
        const unsigned s = mul2(i & 1 ? hi2(r[0]) : lo2(r[0]), X64), hb = shift(r[0], r[1], n);
        const auto f = [&](int k) {
            return ((shift(r[1 + (k & 3)], r[2 + (k & 3)], n) >> (k & 4)) & 0x0F0F0F0Fu) | spread4(hb >> (4 * k)) << 4;
        };
        V70_UNROLL
        for (int c = 0; c < 4; ++c) o[c] = times8(f(2 * c), f(2 * c + 1), less(16), s);
    }
};

template <>
struct Format<GGML_TYPE_Q8_0> {   // {fp16 d; 32 int8}: 34 bytes
    static constexpr int BLOCK = 34, VALUES = 32, WORDS = 9;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) { words<9>(p + i * BLOCK - 2 * (i & 1), r, 0); }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const unsigned s = mul2(i & 1 ? hi2(r[0]) : lo2(r[0]), X64);
        const auto f = [&](int k) { return shift(r[k], r[k + 1], i & 1 ? 32 : 16) ^ 0x80808080u; };   // plus 128
        V70_UNROLL
        for (int c = 0; c < 4; ++c) o[c] = times8(f(2 * c), f(2 * c + 1), less(128), s);
    }
};

template <>
struct Format<GGML_TYPE_Q2_0> {   // {fp16 d; 64 2-bit codes, code 0 is -1}: 18 bytes for two steps
    static constexpr int BLOCK = 18, VALUES = 64, WORDS = 5;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        if (!(i & 1)) words<5>(p + (i >> 1) * BLOCK - (i & 2), r, 0);
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const unsigned s = mul2(i & 2 ? hi2(r[0]) : lo2(r[0]), X64);
        const unsigned w[3] = {i & 1 ? r[2] : r[0], i & 1 ? r[3] : r[1], i & 1 ? r[4] : r[2]};   // the step's eight bytes
        V70_UNROLL
        for (int c = 0; c < 4; ++c) {   // a chunk: 16 bits, their even codes and their odd ones
            const unsigned q = shift(w[c >> 1], w[(c >> 1) + 1], i & 2 ? 32 : 16) >> (16 * (c & 1));
            constexpr unsigned T = 0x403C00BCu;   // the fp16 high bytes of -1, 0, 1, 2
            const unsigned even = perm(T, T, q), odd = perm(T, T, q >> 2);
            o[c] = join(high4(perm(even, odd, 0x5140), s), high4(perm(even, odd, 0x7362), s));
        }
    }
};

template <>
struct Format<GGML_TYPE_Q2_K> {   // {16 bytes: a 4-bit scale and min for 16 values each; 64 bytes of 2-bit codes; fp16 d, dmin}
    static constexpr int BLOCK = 84, VALUES = 256, WORDS = 10;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        const uint8_t* b = p + (i >> 3) * BLOCK;
        if ((i & 3) == 0) words<8>(b + 16 + 8 * (i & 4), r, 0);   // four steps share 32 bytes, two bits a byte each
        r[8] = word(b + 80);
        r[9] = half_word(b + 2 * (i & 7));
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const unsigned dm = mul2(r[8], 0xD4005400u);   // {64 d, -64 dmin}
        V70_UNROLL
        for (int h = 0; h < 2; ++h) {
            const unsigned n = r[9] >> (8 * h), sm = mul2(dm, add2(0x64006400u | (n & 15u) | (n & 0xF0u) << 12, less(0)));
            const unsigned s = lo2(sm), m = hi2(sm);
            const auto f = [&](int k) { return (r[k] >> (2 * (i & 3))) & 0x03030303u; };
            o[2 * h] = scaled8(f(4 * h), f(4 * h + 1), s, m);
            o[2 * h + 1] = scaled8(f(4 * h + 2), f(4 * h + 3), s, m);
        }
    }
};

template <>
struct Format<GGML_TYPE_Q3_K> {   // {32 bytes of high bits; 64 bytes of 2-bit codes; 16 6-bit scales in 12 bytes; fp16 d}: 110 bytes
    static constexpr int BLOCK = 110, VALUES = 256, WORDS = 20;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        const uint8_t *b = p + (i >> 3) * BLOCK, *a = b - ((i >> 2) & 2);   // a: on four bytes
        if ((i & 7) == 0) words<9>(a, r, 0);
        if ((i & 3) == 0) words<9>(a + 32 + 8 * (i & 4), r, 9);
        r[18] = half_word(b + 108);
        // the low four bits of the scales of the step's two halves, and their high two
        r[19] = half_word(b + 96 + 2 * (i & 3)) | half_word(b + 104 + (i & 1) * 2) << 16;
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const int n = 2 * ((i >> 3) & 1) * 8, b = i & 7, j = i & 3;   // b: the high bits' place; j: the codes'
        const unsigned d = mul2(lo2(r[18]), X64);
        V70_UNROLL
        for (int h = 0; h < 2; ++h) {
            const unsigned lo = (r[19] >> (8 * h + (i & 4))) & 15u, hi = (r[19] >> (16 + 8 * h + (i & 6))) & 3u;
            const unsigned s = mul2(d, add2((0x6400u | lo | hi << 4) * 0x00010001u, less(32)));
            const auto f = [&](int k) {
                return ((shift(r[9 + k], r[10 + k], n) >> (2 * j)) & 0x03030303u) | ((shift(r[k], r[k + 1], n) >> b) & 0x01010101u) << 2;
            };
            o[2 * h] = times8(f(4 * h), f(4 * h + 1), less(4), s);
            o[2 * h + 1] = times8(f(4 * h + 2), f(4 * h + 3), less(4), s);
        }
    }
};

template <>
struct Format<GGML_TYPE_Q6_K> {   // {128 bytes of nibbles; 64 bytes of the high two bits; 16 int8 scales; fp16 d}: 210 bytes
    static constexpr int BLOCK = 210, VALUES = 256, WORDS = 19;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        const uint8_t *b = p + (i >> 3) * BLOCK, *a = b - ((i >> 2) & 2);
        words<9>(a + 16 * (i & 4) + 32 * (i & 1), r, 0);   // steps 0 and 2 of four read the same nibbles' bytes, 1 and 3 the next
        if ((i & 3) == 0) words<9>(a + 128 + 8 * (i & 4), r, 9);
        r[18] = half_word(b + 192 + 2 * (i & 7)) | half_word(b + 208) << 16;
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const int n = 2 * ((i >> 3) & 1) * 8, j = i & 3;
        const unsigned d = mul2(hi2(r[18]), X64);
        V70_UNROLL
        for (int h = 0; h < 2; ++h) {
            const unsigned s = mul2(d, add2((0x6400u | (((r[18] >> (8 * h)) & 0xFFu) ^ 0x80u)) * 0x00010001u, less(128)));
            const auto f = [&](int k) {
                return ((shift(r[k], r[k + 1], n) >> (2 * (j & 2))) & 0x0F0F0F0Fu) |
                       ((shift(r[9 + k], r[10 + k], n) >> (2 * j)) & 0x03030303u) << 4;
            };
            o[2 * h] = times8(f(4 * h), f(4 * h + 1), less(32), s);
            o[2 * h + 1] = times8(f(4 * h + 2), f(4 * h + 3), less(32), s);
        }
    }
};

template <>
struct Format<GGML_TYPE_NVFP4> {   // {4 UE4M3 scales, of 16 values each; 64 E2M1 codes}: 36 bytes for two steps, exact
    static constexpr int BLOCK = 36, VALUES = 64, WORDS = 5;
    static constexpr float SCALE = 1.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        const uint8_t* b = p + (i >> 1) * BLOCK;
        if (!(i & 1)) r[0] = word(b);
        words<4>(b + 4 + 16 * (i & 1), r, 1);
    }
    /// a UE4M3 scale as ggml reads it (half its value, the codes' being doubled; 0x7F is 0, bit 7 ignored), twice: normal, the fp16
    /// of exponent e + 7; below, an eighth of the high bytes 0, 14, 18, 1A, 1C, 1D, 1E, 1F (dense_decode.cuh's)
    static V70_FN unsigned scale(unsigned x) {
        const unsigned v = x & 0x7Fu;
        const unsigned sub = perm(0x1A181400u, 0x1F1E1D1Cu, (v & 7u) * 0x1010u), nor = v * 0x00800080u + 0x1C001C00u;
        return v == 0x7Fu ? 0u : v < 8 ? sub : nor;
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        V70_UNROLL
        for (int h = 0; h < 2; ++h) {   // a sub-block: eight bytes, values 0-7 in their low nibbles, 8-15 in the high ones
            const unsigned s = scale(r[0] >> (16 * (i & 1) + 8 * h));
            const uint2 a = fp4_codes(r[1 + 2 * h]), b = fp4_codes(r[2 + 2 * h]);
            o[2 * h] = join(high4(a.x, s), high4(b.x, s));
            o[2 * h + 1] = join(high4(a.y, s), high4(b.y, s));
        }
    }
};

template <>
struct Format<GGML_TYPE_MXFP4> {   // {E8M0 scale; 32 E2M1 codes, the low nibbles first}: 17 bytes
    static constexpr int BLOCK = 17, VALUES = 32, WORDS = 5;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) { words<5>(p + i * BLOCK - (i & 3), r, 0); }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const int n = 8 * (i & 3), e = (int) ((r[0] >> n) & 0xFFu) - 107;   // 64 2^(scale - 128): the fp16 of exponent e
        const unsigned s = (e >= 31 ? 0x7BFFu : e > 0 ? (unsigned) e << 10 : e > -10 ? 0x400u >> (1 - e) : 0u) * 0x00010001u;
        V70_UNROLL
        for (int h = 0; h < 2; ++h) {
            const uint2 a = fp4_codes(shift(r[2 * h], r[2 * h + 1], n + 8)), b = fp4_codes(shift(r[2 * h + 1], r[2 * h + 2], n + 8));
            o[h] = join(high4(a.x, s), high4(b.x, s));
            o[h + 2] = join(high4(a.y, s), high4(b.y, s));
        }
    }
};

template <>
struct Format<GGML_TYPE_IQ4_NL> {   // {fp16 d; 32 codes of a table of 16, the low nibbles first}: 18 bytes
    static constexpr int BLOCK = 18, VALUES = 32, WORDS = 5;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) { words<5>(p + i * BLOCK - 2 * (i & 1), r, 0); }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const unsigned s = mul2(i & 1 ? hi2(r[0]) : lo2(r[0]), X64);
        const int n = i & 1 ? 32 : 16;
        codes(shift(r[0], r[1], n), shift(r[1], r[2], n), shift(r[2], r[3], n), shift(r[3], r[4], n), s, o);
    }
    static V70_FN void codes(unsigned q0, unsigned q1, unsigned q2, unsigned q3, unsigned s, uint4 (&o)[4]) {
        const uint2 a = nl_codes(q0), b = nl_codes(q1), c = nl_codes(q2), d = nl_codes(q3);
        o[0] = times8(a.x, b.x, less(128), s);
        o[1] = times8(c.x, d.x, less(128), s);
        o[2] = times8(a.y, b.y, less(128), s);
        o[3] = times8(c.y, d.y, less(128), s);
    }
};

template <>
struct Format<GGML_TYPE_IQ4_XS> {   // {fp16 d; eight 6-bit scales: the high bits in 2 bytes, the low ones in 4; 128 bytes of IQ4_NL codes}
    static constexpr int BLOCK = 136, VALUES = 256, WORDS = 6;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        const uint2* b = reinterpret_cast<const uint2*>(p + (i >> 3) * BLOCK);
        V70_UNROLL
        for (int k = 0; k < 3; ++k) {
            const uint2 v = b[k ? 2 * (i & 7) + k : 0];
            r[2 * k] = v.x;
            r[2 * k + 1] = v.y;
        }
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const int b = i & 7;
        const unsigned ls = ((r[1] >> (4 * b)) & 15u) | ((r[0] >> (16 + 2 * b)) & 3u) << 4;
        const unsigned s = mul2(mul2(lo2(r[0]), X64), add2((0x6400u | ls) * 0x00010001u, less(32)));
        Format<GGML_TYPE_IQ4_NL>::codes(r[2], r[3], r[4], r[5], s, o);
    }
};

// The i-quants of codebooks: eight values are an entry of ggml's grid. Their fp16 d is the first of the block's bytes (but
// IQ1_M's), which starts on two bytes: `a` is the four-byte boundary at or before it, and 8 (a's distance + 2) the shift of what
// follows d.
V70_FN unsigned small_scale(unsigned d, unsigned times, unsigned n) { return mul2(mul2(lo2(d), times), int2h(2 * n + 1)); }
constexpr unsigned X8 = 0x48004800u, X16 = 0x4C004C00u;

template <>
struct Format<GGML_TYPE_IQ2_XXS> {   // a step: four 8-bit entries, then 4 x 7 signs and a 4-bit scale
    static constexpr int BLOCK = 66, VALUES = 256, WORDS = 4;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        const uint8_t* b = p + (i >> 3) * BLOCK;
        words<3>(b - ((i >> 2) & 2) + 8 * (i & 7), r, 0);
        r[3] = half_word(b);
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const int n = (i >> 3) & 1 ? 32 : 16;
        const unsigned q = shift(r[0], r[1], n), g = shift(r[1], r[2], n), s = small_scale(r[3], X8, g >> 28);
        V70_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint64_t e = iq2xxs_grid[(q >> (8 * l)) & 0xFFu];
            o[l] = signed8((unsigned) e, (unsigned) (e >> 32), signs7(g >> (7 * l)), s);
        }
    }
};

template <>
struct Format<GGML_TYPE_IQ2_XS> {   // a step: four {9-bit entry, 7 signs}; after them, two 4-bit scales a step
    static constexpr int BLOCK = 74, VALUES = 256, WORDS = 4;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        const uint8_t* b = p + (i >> 3) * BLOCK;
        words<3>(b - ((i >> 2) & 2) + 8 * (i & 7), r, 0);
        r[3] = half_word(b) | (unsigned) b[66 + (i & 7)] << 16;
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const int n = (i >> 3) & 1 ? 32 : 16;
        V70_UNROLL
        for (int l = 0; l < 4; ++l) {
            const unsigned q = shift(r[l >> 1], r[(l >> 1) + 1], n) >> (16 * (l & 1));
            const uint64_t e = iq2xs_grid[q & 511u];
            o[l] = signed8((unsigned) e, (unsigned) (e >> 32), signs7(q >> 9), small_scale(r[3], X8, (r[3] >> (16 + 4 * (l >> 1))) & 15u));
        }
    }
};

template <>
struct Format<GGML_TYPE_IQ2_S> {   // 4 bytes of entries a step, 4 of signs, a byte of the entries' high bits, one of two scales
    static constexpr int BLOCK = 82, VALUES = 256, WORDS = 6;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        const uint8_t *b = p + (i >> 3) * BLOCK, *a = b - ((i >> 2) & 2);
        words<2>(a + 4 * (i & 7), r, 0);
        words<2>(a + 32 + 4 * (i & 7), r, 2);
        r[4] = half_word(b);
        r[5] = (unsigned) b[66 + (i & 7)] | (unsigned) b[74 + (i & 7)] << 8;
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const int n = (i >> 3) & 1 ? 32 : 16;
        const unsigned q = shift(r[0], r[1], n), g = shift(r[2], r[3], n);
        V70_UNROLL
        for (int l = 0; l < 4; ++l) {
            const uint64_t e = iq2s_grid[((q >> (8 * l)) & 0xFFu) | ((r[5] >> (2 * l)) & 3u) << 8];
            o[l] = signed8((unsigned) e, (unsigned) (e >> 32), g >> (8 * l), small_scale(r[4], X8, (r[5] >> (8 + 4 * (l >> 1))) & 15u));
        }
    }
};

template <>
struct Format<GGML_TYPE_IQ3_XXS> {   // a step: eight 8-bit entries of four values; after all of them, 4 x 7 signs and a 4-bit scale
    static constexpr int BLOCK = 98, VALUES = 256, WORDS = 6;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        const uint8_t *b = p + (i >> 3) * BLOCK, *a = b - ((i >> 2) & 2);
        words<3>(a + 8 * (i & 7), r, 0);
        words<2>(a + 64 + 4 * (i & 7), r, 3);
        r[5] = half_word(b);
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const int n = (i >> 3) & 1 ? 32 : 16;
        const unsigned g = shift(r[3], r[4], n), s = small_scale(r[5], X16, g >> 28);
        V70_UNROLL
        for (int l = 0; l < 4; ++l) {
            const unsigned q = shift(r[l >> 1], r[(l >> 1) + 1], n) >> (16 * (l & 1));
            o[l] = signed8(iq3xxs_grid[q & 0xFFu], iq3xxs_grid[(q >> 8) & 0xFFu], signs7(g >> (7 * l)), s);
        }
    }
};

template <>
struct Format<GGML_TYPE_IQ3_S> {   // 8 bytes of entries a step, a byte of their high bits, 4 of signs; a 4-bit scale
    static constexpr int BLOCK = 110, VALUES = 256, WORDS = 7;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        const uint8_t *b = p + (i >> 3) * BLOCK, *a = b - ((i >> 2) & 2);
        words<3>(a + 8 * (i & 7), r, 0);
        words<2>(a + 72 + 4 * (i & 7), r, 3);
        r[5] = half_word(b);
        r[6] = (unsigned) b[66 + (i & 7)] | (unsigned) b[106 + ((i & 7) >> 1)] << 8;
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const int n = (i >> 3) & 1 ? 32 : 16;
        const unsigned g = shift(r[3], r[4], n), s = small_scale(r[5], X64, (r[6] >> (8 + 4 * (i & 1))) & 15u);
        V70_UNROLL
        for (int l = 0; l < 4; ++l) {
            const unsigned q = shift(r[l >> 1], r[(l >> 1) + 1], n) >> (16 * (l & 1));
            const unsigned h = r[6] >> (2 * l);
            o[l] = signed8(iq3s_grid[(q & 0xFFu) | (h & 1u) << 8], iq3s_grid[((q >> 8) & 0xFFu) | (h & 2u) << 7], g >> (8 * l), s);
        }
    }
};

/// IQ1's eight values g + delta (g: -1, 0, 1, a nibble g + 1 of the entry; delta: an eighth, or minus one), eight times, times s
V70_FN uint4 ternary8(unsigned e, bool minus, unsigned s) {
    const unsigned k = minus ? less(9) : less(7);
    return times8((e & 0x0F0F0F0Fu) << 3, ((e >> 4) & 0x0F0F0F0Fu) << 3, k, s);
}

template <>
struct Format<GGML_TYPE_IQ1_S> {   // 4 bytes of entries a step; {4 x 3 high bits, a 3-bit scale, the sign of delta} a step
    static constexpr int BLOCK = 50, VALUES = 256, WORDS = 3;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        const uint8_t* b = p + (i >> 3) * BLOCK;
        words<2>(b - ((i >> 2) & 2) + 4 * (i & 7), r, 0);
        r[2] = half_word(b) | half_word(b + 34 + 2 * (i & 7)) << 16;
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const unsigned q = shift(r[0], r[1], (i >> 3) & 1 ? 32 : 16), h = r[2] >> 16, s = small_scale(r[2], X8, (h >> 12) & 7u);
        V70_UNROLL
        for (int l = 0; l < 4; ++l) o[l] = ternary8(iq1s_grid_gpu[((q >> (8 * l)) & 0xFFu) | ((h >> (3 * l)) & 7u) << 8], h >> 15, s);
    }
};

template <>
struct Format<GGML_TYPE_IQ1_M> {   // 4 bytes of entries a step, 2 of {3 high bits, the sign of delta}; 4 x 12 bits of 3-bit scales under d's nibbles
    static constexpr int BLOCK = 56, VALUES = 256, WORDS = 4;
    static constexpr float SCALE = 64.0f;
    static V70_FN void load(const uint8_t* p, unsigned (&r)[WORDS], int i) {
        const uint8_t* b = p + (i >> 3) * BLOCK;
        r[0] = word(b + 4 * (i & 7));
        r[1] = half_word(b + 32 + 2 * (i & 7));
        words<2>(b + 48, r, 2);
    }
    static V70_FN void emit(const unsigned (&r)[WORDS], int i, uint4 (&o)[4]) {
        const unsigned d = ((r[2] >> 12) & 15u) | ((r[2] >> 24) & 0xF0u) | ((r[3] >> 4) & 0xF00u) | ((r[3] >> 16) & 0xF000u);
        const unsigned sc = (i & 4 ? r[3] : r[2]) >> (16 * ((i >> 1) & 1) + 6 * (i & 1));
        V70_UNROLL
        for (int l = 0; l < 4; ++l) {
            const unsigned h = r[1] >> (4 * l);
            o[l] = ternary8(iq1s_grid_gpu[((r[0] >> (8 * l)) & 0xFFu) | (h & 7u) << 8], (h & 8u) != 0, small_scale(d, X8, (sc >> (3 * (l >> 1))) & 7u));
        }
    }
};

}  // namespace rows

/// The formats, once: the kernels' instances, the sizes and `supported` all come from this list.
#define V70_FORMATS(X)                                                                                                            \
    X(GGML_TYPE_Q4_K) X(GGML_TYPE_Q5_K) X(GGML_TYPE_Q5_1) X(GGML_TYPE_Q8_0) X(GGML_TYPE_NVFP4) X(GGML_TYPE_Q6_K) X(GGML_TYPE_Q5_0) \
    X(GGML_TYPE_Q3_K) X(GGML_TYPE_Q2_K) X(GGML_TYPE_Q2_0) X(GGML_TYPE_IQ4_NL) X(GGML_TYPE_IQ4_XS) X(GGML_TYPE_MXFP4)              \
    X(GGML_TYPE_IQ2_XXS) X(GGML_TYPE_IQ2_XS) X(GGML_TYPE_IQ2_S) X(GGML_TYPE_IQ3_XXS) X(GGML_TYPE_IQ3_S) X(GGML_TYPE_IQ1_S)        \
    X(GGML_TYPE_IQ1_M)

/// A lane's weight row: 32 values of K a step. `give` hands `put` the four chunks of step i.
template <int TY>
struct Row {
    using F = rows::Format<TY>;
    static constexpr int BLOCK = F::BLOCK;
    const uint8_t* p;
    unsigned r[F::WORDS];
    V70_FN void load(int i) { F::load(p, r, i); }
    V70_FN void emit(int i, uint4 (&o)[4]) const { F::emit(r, i, o); }
    template <class Put>
    V70_FN void give(int i, Put&& put) const {
        uint4 o[4];
        emit(i, o);
        put(o);
    }
};

/// The same for a type known when the kernel runs: the gate's warps and the up's read two formats.
constexpr int ANY_TYPE = -1;
constexpr int most_words() {
    int m = 0;
#define V70_MOST(T) m = rows::Format<T>::WORDS > m ? rows::Format<T>::WORDS : m;
    V70_FORMATS(V70_MOST)
#undef V70_MOST
    return m;
}
constexpr int kMostWords = most_words();
template <>
struct Row<ANY_TYPE> {
    const uint8_t* p;
    int type;
    unsigned r[kMostWords];
    template <int W>
    V70_FN unsigned (&part())[W] { return reinterpret_cast<unsigned (&)[W]>(r); }
    template <int W>
    V70_FN const unsigned (&part() const)[W] { return reinterpret_cast<const unsigned (&)[W]>(r); }
    V70_FN void load(int i) {
        switch (type) {
#define V70_LOAD(T) case T: rows::Format<T>::load(p, part<rows::Format<T>::WORDS>(), i); break;
            V70_FORMATS(V70_LOAD)
#undef V70_LOAD
            default: break;
        }
    }
    template <class Put>
    V70_FN void give(int i, Put&& put) const {   // each format stores its own chunks: sixteen registers less than one store after them
        switch (type) {
#define V70_GIVE(T)                                                   \
    case T: {                                                         \
        uint4 o[4];                                                   \
        rows::Format<T>::emit(part<rows::Format<T>::WORDS>(), i, o);  \
        put(o);                                                       \
        break;                                                        \
    }
            V70_FORMATS(V70_GIVE)
#undef V70_GIVE
            default: break;
        }
    }
};

/// bytes of a weight row of `cols` values, or 0: no kernel reads it. Two steps at a time (64 values), rows on four bytes.
constexpr int row_bytes(int type, int cols) {
    switch (type) {
#define V70_BYTES(T)                                                                                          \
    case T: {                                                                                                 \
        const int n = cols / rows::Format<T>::VALUES * rows::Format<T>::BLOCK;                                \
        return cols % rows::Format<T>::VALUES == 0 && cols % 64 == 0 && n % 4 == 0 ? n : 0;                   \
    }
        V70_FORMATS(V70_BYTES)
#undef V70_BYTES
        default: return 0;
    }
}
/// what a format's fp16 weights are times their values
constexpr float weight_scale(int type) {
    switch (type) {
#define V70_SCALE(T) case T: return rows::Format<T>::SCALE;
        V70_FORMATS(V70_SCALE)
#undef V70_SCALE
        default: return 1.0f;
    }
}

}  // namespace basalt::prefill::v70
