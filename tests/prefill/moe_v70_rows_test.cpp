// tests/prefill/moe_v70_rows_test.cpp - (Lapilli, V100) the weight rows of the prompt experts' kernels (moe_v70_rows.cuh) on the
// host: the code the kernels run, with only their instructions emulated, against ggml's own decoders, value by value. Random
// blocks (any code, any scale index, the largest of both), ggml's reference quantizers' where they need no importance matrix,
// every NVFP4 and MXFP4 scale, rows of every parity; the same rows through the kernel that knows its format only when it runs;
// and no byte read outside the matrix, nor a word off its boundary (under the address and undefined behaviour sanitizers).
//
// A value may differ from SCALE times ggml's by the roundings fp16 makes: the scale, the min and the result, a 2^-11 part of
// each, and half the step of fp16's subnormal numbers. An FP4 value is exact.
#include "../../src/prefill/moe_v70_rows.cuh"
#include "mmq_random_blocks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <random>
#include <vector>

using namespace basalt::prefill::v70;

namespace {

int fails = 0;
#define CHECK(c, ...)                              \
    do {                                           \
        if (!(c)) {                                \
            if (++fails <= 20) std::printf("FAIL " __VA_ARGS__); \
        }                                          \
    } while (0)

struct Matrix {   // exactly the matrix's bytes, on sixteen: the address sanitizer sees a read past them
    size_t n;
    uint8_t* p;
    explicit Matrix(size_t bytes) : n(bytes), p(static_cast<uint8_t*>(::operator new(bytes, std::align_val_t(16)))) {}
    Matrix(const Matrix&) = delete;
    ~Matrix() { ::operator delete(p, std::align_val_t(16)); }
    uint8_t* data() { return p; }
};

// a row's values as the kernel's loop gets them: the loads of step i + 1 follow the chunks of step i
template <class R>
std::vector<unsigned> decode(R& row, int cols) {
    std::vector<unsigned> out;
    const int steps = cols / 32;
    row.load(0);
    for (int i = 0; i < steps; ++i) {
        row.give(i, [&](const uint4 (&o)[4]) {
            for (const uint4& c : o)
                for (const unsigned w : {c.x, c.y, c.z, c.w}) {
                    out.push_back(w & 0xFFFFu);
                    out.push_back(w >> 16);
                }
        });
        if (i + 1 < steps) row.load(i + 1);
    }
    return out;
}

// the block's value with every code at zero: a K-quant's min, which its own rounding follows; nothing in the others
void clear_codes(int type, uint8_t* p, size_t bytes) {
    const size_t sz = ggml_type_size((ggml_type) type);
    size_t from = sz, to = sz;
    if (type == GGML_TYPE_Q2_K) from = 16, to = 80;
    else if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) from = 16;
    else if (type == GGML_TYPE_Q5_1) from = 4;
    for (size_t i = 0; i + sz <= bytes; i += sz) std::memset(p + i + from, 0, to - from);
}

struct Worst { double share = 0; long long n = 0; };

template <int TY>
void check_matrix(int rows, int cols, Matrix& m, Worst& worst) {
    const int stride = row_bytes(TY, cols);
    const size_t nv = (size_t) rows * cols;
    std::vector<float> want(nv), low(nv, 0.0f);
    const auto to_float = ggml_get_type_traits((ggml_type) TY)->to_float;
    to_float(m.data(), want.data(), (int64_t) nv);
    const bool min = TY == GGML_TYPE_Q2_K || TY == GGML_TYPE_Q4_K || TY == GGML_TYPE_Q5_K || TY == GGML_TYPE_Q5_1;
    if (min) {
        Matrix z(m.n);
        std::memcpy(z.data(), m.data(), m.n);
        clear_codes(TY, z.data(), m.n);
        to_float(z.data(), low.data(), (int64_t) nv);
    }
    const double S = rows::Format<TY>::SCALE, u = std::ldexp(1.01, -11);
    const bool exact = TY == GGML_TYPE_NVFP4 || TY == GGML_TYPE_MXFP4;
    for (int r = 0; r < rows; ++r) {
        Row<TY> a;
        a.p = m.data() + (size_t) r * stride;
        Row<ANY_TYPE> b;
        b.p = a.p;
        b.type = TY;
        const std::vector<unsigned> x = decode(a, cols);
        CHECK(x == decode(b, cols), "%s: the kernel of two formats reads row %d otherwise\n", mmq_test::name_of((ggml_type) TY), r);
        for (int k = 0; k < cols; ++k) {
            const double w = S * want[(size_t) r * cols + k], w0 = S * low[(size_t) r * cols + k], got = rows::value_of(x[(size_t) k]);
            const double tol = exact ? 0.0 : u * (std::fabs(w - w0) + std::fabs(w0) + std::fabs(w)) + std::ldexp(130.0, -25);
            const double e = std::fabs(got - w);
            CHECK(e <= tol, "%s, %d values a row, row %d value %d: %.9g, ggml's %.9g (bound %.3g)\n", mmq_test::name_of((ggml_type) TY), cols, r, k, got, w, tol);
            if (tol > 0) worst.share = std::max(worst.share, e / tol);
            ++worst.n;
        }
    }
}

template <int TY>
void check_format(std::mt19937& rng) {
    Worst worst;
    const ggml_type t = (ggml_type) TY;
    int sizes = 0;
    CHECK(rows::Format<TY>::BLOCK == (int) ggml_type_size(t) && rows::Format<TY>::VALUES == (int) ggml_blck_size(t), "%s: its block is ggml's\n", mmq_test::name_of(t));
    for (const int cols : {64, 128, 256, 512, 640, 768, 1024, 2048, 2560}) {
        const int stride = row_bytes(TY, cols);
        if (stride == 0) continue;
        ++sizes;
        const int rows = 24;
        Matrix m((size_t) rows * stride);
        mmq_test::random_blocks(t, m.data(), m.n, rng);
        check_matrix<TY>(rows, cols, m, worst);
        if (mmq_test::quantizable(t)) {
            std::normal_distribution<float> nd(0.0f, 0.02f);
            std::vector<float> w((size_t) rows * cols);
            for (float& v : w) v = nd(rng) * (rng() % 61 == 0 ? 9.0f : 1.0f);
            ggml_quantize_chunk(t, w.data(), m.data(), 0, rows, cols);
            check_matrix<TY>(rows, cols, m, worst);
        }
    }
    if constexpr (TY == GGML_TYPE_NVFP4) {   // every scale byte with every code
        Matrix m(256 / 4 * 36);
        for (int b = 0; b < 64; ++b)
            for (int j = 0; j < 36; ++j) m.data()[b * 36 + j] = (uint8_t) (j < 4 ? 4 * b + j : (j & 1 ? 0x89ABCDEF : 0x01234567) >> (8 * (j >> 1 & 3)));
        check_matrix<TY>(1, 64 * 64, m, worst);
    }
    if constexpr (TY == GGML_TYPE_MXFP4) {   // every scale whose values fp16 holds, 2^-30 to 2^6
        Matrix m(36 * 17 * 4);
        for (int b = 0; b < 36 * 4; ++b)
            for (int j = 0; j < 17; ++j) m.data()[b * 17 + j] = (uint8_t) (j == 0 ? 98 + b / 4 : 0x10 * ((j + b) & 15) + ((3 * j + b) & 15));
        check_matrix<TY>(36, 128, m, worst);
    }
    CHECK(sizes >= 3, "%s: %d row sizes\n", mmq_test::name_of(t), sizes);
    if (worst.share > 0) std::printf("%-7s %8lld values, the worst at %.2f of its bound\n", mmq_test::name_of(t), worst.n, worst.share);
    else std::printf("%-7s %8lld values, exact\n", mmq_test::name_of(t), worst.n);
}

// the emulated instructions against ggml's conversions and, for the arithmetic, long double
void check_instructions(std::mt19937& rng) {
    for (unsigned h = 0; h < 65536; ++h) {
        const float f = ggml_fp16_to_fp32((ggml_fp16_t) h);
        if (std::isnan(f)) continue;
        CHECK(rows::value_of(h) == (double) f, "fp16 %04x is %g\n", h, (double) f);
        CHECK(rows::half_of(rows::value_of(h)) == h, "fp16 %04x does not come back\n", h);
    }
    for (int i = 0; i < 2000000; ++i) {
        const unsigned bits = rng();
        float f;
        std::memcpy(&f, &bits, 4);
        if (std::isnan(f)) continue;
        CHECK(rows::half_of((double) f) == ggml_fp32_to_fp16(f), "%.9g to fp16\n", (double) f);
        const unsigned a = rng() & 0x7BFF, b = rng() & 0xBFFF & ~0x4000u, c = rng() & 0xFBFF;
        if ((a & 0x7C00) == 0x7C00 || (c & 0x7C00) == 0x7C00) continue;
        const long double e = (long double) rows::value_of(a) * rows::value_of(b) + rows::value_of(c);
        const double lo = (double) e;   // the exact sum fits a long double's 64 bits but for the widest spreads, skipped
        const long double back = e - (long double) rows::value_of(c);
        if (back != (long double) rows::value_of(a) * rows::value_of(b)) continue;
        // the exact value lies on one side of the two fp16 around it: compare with the halfway point
        const unsigned got = rows::fma1(a, b, c);
        const double g = rows::value_of(got);
        if (!std::isfinite(g)) continue;
        const unsigned up = got & 0x7FFF, sg = got & 0x8000;
        const double next = rows::value_of(sg | (up + 1)), prev = up ? rows::value_of(sg | (up - 1)) : -rows::value_of(sg | 1);
        const long double d = std::fabs((double) (e - g) == 0 ? 0.0L : e - (long double) g);
        CHECK(d <= std::fabs(e - (long double) next) && d <= std::fabs(e - (long double) prev), "fma %04x %04x %04x: %g for %g\n", a, b, c, g, lo);
    }
    CHECK(rows::perm(0x33221100u, 0x77665544u, 0x7362u) == 0x77336622u, "perm\n");
    CHECK(rows::perm(0x33221100u, 0x77665544u, 0xFBEAu) == 0x77336622u, "perm: the top bit of a nibble does not count\n");
    CHECK(rows::shift(0x11112222u, 0x33334444u, 16) == 0x44441111u && rows::shift(1, 2, 32) == 2 && rows::shift(1, 2, 0) == 1, "shift\n");
}

}  // namespace

int main() {
    std::mt19937 rng(31);
    check_instructions(rng);
#define V70_CHECK(T) check_format<T>(rng);
    V70_FORMATS(V70_CHECK)
#undef V70_CHECK
    CHECK(row_bytes(GGML_TYPE_Q4_K, 640) == 0 && row_bytes(0, 640) == 0, "sizes no kernel reads\n");
    CHECK(row_bytes(GGML_TYPE_Q6_K, 768) == 0, "rows off a four-byte boundary\n");
    std::printf("moe_v70_rows_test: %s\n", fails ? "FAILS" : "ok");
    return fails ? 1 : 0;
}
