// tests/models/qwen4exp/prefill/direct_product_v70_parity.cpp - (Lapilli, V100) a prompt chunk's product that reads its matrix's Q8_0 blocks
// itself (direct_product_v70.hpp) against the one on their fp16 image (kernels::dequant_f16, then Gemm::f16: the algorithm whose bits the
// engine fixes), every tile, at the shapes of the Q8_0 matrices of the Flash-Next and of the Qwen4-35B that have such an algorithm:
//   1. the same bits at 1 to 4,097 rows, nothing written past the rows nor between them when they are further apart than N values;
//   2. Gemm::native, which takes the blocks' product up to 512 rows, gives the image's bits at a shape's first launch, where it compares
//      them, and after, with and without the matrices of a read in two lanes kept.
// (The matrices of few rows, for which cuBLAS has no one algorithm, take another product: narrow_product_v70_parity.)
// Scales as a model's, and some so small that the values pass below fp16's normal numbers.  Exit 77 without a V100, 1 on a difference.
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/prefill/direct_product_v70.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace v70 = basalt::prefill::v70;

namespace {
int failures = 0;
std::mt19937 rng(5);

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
uint16_t half(float v) {
    const __half h = __float2half(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof u);
    return u;
}
template <typename T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { ck(cudaMalloc((void**) &p, n * sizeof(T)), "cudaMalloc"); }
    explicit Buffer(const std::vector<T>& h) : Buffer(h.size()) { ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "copy"); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

// Rows of Q8_0 blocks: any codes, scales as a model's, one in 53 five thousand times smaller, one in 211 zero.
std::vector<uint8_t> blocks_of(int64_t N, int64_t K) {
    std::vector<uint8_t> w((size_t) (N * K / 32 * 34));
    for (uint8_t& b : w) b = (uint8_t) (rng() >> 11);
    for (size_t b = 0; b * 34 < w.size(); ++b) {
        const float s = 0.0004f + 0.002f * (float) (rng() >> 8) / 16777216.0f;
        const uint16_t h = half(b % 211 == 7 ? 0.0f : b % 53 == 3 ? s * 0.0002f : s);
        std::memcpy(w.data() + b * 34, &h, 2);
    }
    return w;
}
std::vector<uint16_t> rows_of(int64_t T, int64_t K) {
    static const std::vector<uint16_t> table = [] {
        std::normal_distribution<float> nd(0.f, 0.7f);
        std::vector<uint16_t> t(1 << 16);
        for (uint16_t& v : t) v = half(nd(rng));
        return t;
    }();
    std::vector<uint16_t> x((size_t) (T * K));
    for (uint16_t& v : x) v = table[rng() & 0xFFFF];
    return x;
}

struct Shape {
    const char* name;
    int64_t N, K;
};
const Shape kShapes[] = {{"attn_qkv", 10240, 2560}, {"attn_gate", 6144, 2560}, {"output", 2560, 6144}, {"attn_q", 12288, 2560}, {"shared down", 2560, 640},
                         {"35B: attn_qkv", 8192, 2048}, {"35B: attn_gate", 4096, 2048}, {"35B: output", 2048, 4096}};
constexpr int64_t kMost = 4097;

void shape(const Shape& s) {
    const std::vector<uint8_t> hw = blocks_of(s.N, s.K);
    const std::vector<uint16_t> hx = rows_of(kMost, s.K);
    const Buffer<uint8_t> w(hw);
    const Buffer<uint16_t> x(hx), image((size_t) (s.N * s.K));
    const int64_t wide = s.N + 64, pad = 2;   // rows further apart, and rows past the last one: nobody may touch either
    const Buffer<float> y((size_t) ((kMost + pad) * wide));
    basalt::kernels::dequant_f16(8, w.p, 0, s.N, s.K, image.p, nullptr);
    basalt::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(nullptr, 0, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        std::exit(1);
    }
    // the rows of a launch, the space around them checked and left out
    size_t stray = 0;
    const auto run = [&](const std::function<void()>& launch, int64_t T, int64_t ldy) {
        ck(cudaMemset(y.p, 0xFF, (size_t) ((T + pad) * ldy) * 4), "memset");
        launch();
        std::vector<float> all((size_t) ((T + pad) * ldy)), out((size_t) (T * s.N));
        ck(cudaMemcpy(all.data(), y.p, all.size() * 4, cudaMemcpyDeviceToHost), "run");
        for (int64_t t = 0; t < T + pad; ++t) {
            const float* r = all.data() + t * ldy;
            if (t < T) std::memcpy(out.data() + t * s.N, r, (size_t) s.N * 4);
            for (int64_t f = t < T ? s.N : 0; f < ldy; ++f) {
                uint32_t u;
                std::memcpy(&u, r + f, 4);
                stray += u != 0xFFFFFFFFu;
            }
        }
        return out;
    };
    const auto off = [](const float* a, const float* b, size_t n) {
        size_t d = 0;
        for (size_t i = 0; i < n; ++i) d += std::memcmp(a + i, b + i, 4) != 0;
        return d;
    };
    // what every launch is held to: the image's product
    const std::vector<float> ref = run([&] { gemm.f16(x.p, image.p, y.p, kMost, s.N, s.K); }, kMost, s.N);
    for (int tile = 0; tile < v70::direct_tiles(); ++tile) {
        v70::DirectMatrix m{w.p, y.p, s.N, s.N};
        if (v70::direct_tile_blocks(tile) != v70::Blocks::Q8_0) continue;
        if (!v70::direct_takes(tile, x.p, &m, 1, s.K)) {
            std::printf("%-14s %lld x %lld, %s: not its sizes\n", s.name, (long long) s.N, (long long) s.K, v70::direct_tile_name(tile));
            continue;
        }
        size_t d = 0, n = 0;
        stray = 0;
        for (const int64_t T : {1, 2, 7, 31, 33, 64, 100, 128, 129, 300, 511, 1000, 2049, 4097})
            for (const int64_t ldy : {s.N, wide}) {
                if (ldy == wide && T > 300) continue;
                const int64_t r0 = T == kMost ? 0 : (int64_t) (rng() % (uint32_t) (kMost - T));   // rows from anywhere: their place in the launch changes
                m.ldy = ldy;
                const std::vector<float> got = run([&] { v70::direct_product(tile, x.p + r0 * s.K, &m, 1, T, s.K, nullptr); }, T, ldy);
                d += off(got.data(), ref.data() + r0 * s.N, got.size());
                n += got.size();
            }
        std::printf("%-14s %lld x %lld, %s: %zu of %zu values differ from the image's product, %zu written beside the rows\n", s.name, (long long) s.N,
                    (long long) s.K, v70::direct_tile_name(tile), d, n, stray);
        failures += d != 0 || stray != 0;
    }
    // the engine's own choice, at a shape's first launch (where it compares the two) and after
    for (const bool keep : {false, true}) {
        basalt::prefill::Gemm g;
        if (!g.init(nullptr, 2 * s.N * s.K, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            std::exit(1);
        }
        size_t d = 0, n = 0;
        for (const int64_t T : {1, 37, 64, 300, 512, 700, 2049}) {
            g.keep_weights(keep);
            for (int lane = 0; lane < 2; ++lane) {
                const int64_t r0 = lane * T % (kMost - T);
                const std::vector<float> got = run([&] { g.native(x.p + r0 * s.K, 8, w.p, y.p, T, s.N, s.K); }, T, s.N);
                d += off(got.data(), ref.data() + r0 * s.N, got.size());
                n += got.size();
            }
        }
        std::printf("%-14s %lld x %lld, as the engine chooses, %s: %zu of %zu values differ from the image's product\n", s.name, (long long) s.N,
                    (long long) s.K, keep ? "two lanes" : "one lane", d, n);
        failures += d != 0;
    }
}
}  // namespace

int main() {
    int devices = 0, major = 0, minor = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
    if (major != 7 || minor >= 5) {
        std::printf("not a V100: skipped\n");
        return 77;
    }
    for (const Shape& s : kShapes) shape(s);
    std::printf(failures ? "FAIL\n" : "PASS\n");
    return failures ? 1 : 0;
}
