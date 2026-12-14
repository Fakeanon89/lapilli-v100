// tests/models/qwen4exp/prefill/narrow_product_v70_parity.cpp - (Lapilli, V100) a prompt chunk's products by matrices of few rows
// (narrow_product_v70.hpp), at the shapes of the Flash-Next and of the Qwen4-35B that cuBLAS has no one algorithm for:
//   1. a row's outputs have the same bits at every width from 1 to 32,768 rows, wherever it lies and whatever the height of the blocks, and
//      nothing is written beside them;
//   2. their error against the exact product is no larger than cublasGemmEx's, which ran these shapes, or under 2^-21 of the product's size:
//      of fp16 rows by fp16 weights only the fp32 sums' own error is left, a few of their last bits, less or more with the pieces K is cut in;
//   3. the streams' sums, which the last of four blocks adds, are right over hundreds of launches, and the counters end at zero;
//   4. Gemm's entries give those bits: native and native_pair, bf16 and bf16_w, hc_reads.
// Exit 77 without a V100, 1 on a difference.
#include "basalt/core/diag.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/prefill/narrow_product_v70.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace v70 = basalt::prefill::v70;
using basalt::kernels::f16_from_bf16;
using basalt::kernels::f32_from_f16;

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
std::vector<uint16_t> normal_halves(size_t n, float scale) {
    static const std::vector<float> table = [] {
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> t(1 << 16);
        for (float& v : t) v = nd(rng);
        return t;
    }();
    std::vector<uint16_t> bits(1 << 16), x(n);
    for (size_t i = 0; i < bits.size(); ++i) bits[i] = half(table[i] * scale);
    for (uint16_t& v : x) v = bits[rng() & 0xFFFF];
    return x;
}
float a_scale() { return (0.0004f + 0.002f * (float) (rng() >> 8) / 16777216.0f) * (rng() % 53 == 3 ? 0.0002f : 1.0f); }   // a model's, some tiny

enum class Form { Q8, Bf16, Copy };   // ggml blocks; bf16, whose image is multiplied by; an 8-bit copy
struct Shape {
    const char* name;
    Form form;
    int64_t N, K;
    int count;        // matrices in one launch
    bool streams;     // a hyper-connection's: four streams of K, and the injections' four rows
};
const Shape kShapes[] = {
    {"router", Form::Bf16, 512, 2560, 1, false},       {"shared gate and up", Form::Q8, 640, 2560, 2, false}, {"keys and values", Form::Q8, 512, 2560, 2, false},
    {"low rank, 8-bit copy", Form::Copy, 320, 10240, 1, true}, {"low rank, bf16", Form::Bf16, 320, 10240, 1, true},
    {"35B: router", Form::Bf16, 256, 2048, 1, false},  {"35B: shared gate and up", Form::Q8, 512, 2048, 2, false},
    {"35B: low rank", Form::Copy, 256, 8192, 1, true},
};
constexpr int64_t kBase = 4096, kMost = 32768;   // the distinct rows of X, which follow each other again and again up to the widest launch

void shape(const Shape& s) {
    // the matrices as they are stored, as the fp16 the kernel makes of them, and their exact values
    const size_t cells = (size_t) (s.N * s.K);
    std::vector<std::vector<uint8_t>> stored((size_t) s.count);
    std::vector<std::vector<uint16_t>> image((size_t) s.count);
    std::vector<std::vector<double>> exact((size_t) s.count);
    std::vector<uint16_t> scales;
    const int64_t srow = (s.K / 32 + 7) & ~(int64_t) 7;
    for (int m = 0; m < s.count; ++m) {
        auto& b = stored[(size_t) m];
        auto& e = exact[(size_t) m];
        e.resize(cells);
        if (s.form == Form::Bf16) {
            const std::vector<uint16_t> f = normal_halves(cells, 0.03f);
            b.resize(cells * 2);
            image[(size_t) m].resize(cells);
            for (size_t i = 0; i < cells; ++i) {
                const float v = f32_from_f16(f[i]);
                uint32_t u;
                std::memcpy(&u, &v, 4);
                const uint16_t bf = (uint16_t) (u >> 16);
                std::memcpy(b.data() + 2 * i, &bf, 2);
                image[(size_t) m][i] = f16_from_bf16(bf);
                e[i] = (double) f32_from_f16(image[(size_t) m][i]);
            }
        } else {
            const bool q8 = s.form == Form::Q8;
            b.resize(q8 ? cells / 32 * 34 : cells);
            if (!q8) scales.assign((size_t) (s.N * srow), 0);
            for (size_t g = 0; g < cells / 32; ++g) {
                const uint16_t h = g % 211 == 7 ? (uint16_t) 0 : half(a_scale());
                uint8_t* const to = b.data() + (q8 ? g * 34 + 2 : g * 32);
                if (q8) std::memcpy(to - 2, &h, 2);
                else scales[g / (size_t) (s.K / 32) * (size_t) srow + g % (size_t) (s.K / 32)] = h;
                for (int i = 0; i < 32; ++i) {
                    to[i] = (uint8_t) (rng() >> 11);
                    e[g * 32 + (size_t) i] = (double) (int8_t) to[i] * (double) f32_from_f16(h);
                }
            }
        }
    }
    const std::vector<uint16_t> hx = normal_halves((size_t) (kBase * s.K), 0.7f);
    std::vector<uint16_t> four;
    if (s.streams)
        for (const uint16_t h : normal_halves((size_t) (4 * s.K), 0.02f)) {
            const float v = f32_from_f16(h);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            four.push_back((uint16_t) (u >> 16));
        }

    const Buffer<uint16_t> x((size_t) (kMost * s.K));
    for (int64_t r = 0; r < kMost; r += kBase) ck(cudaMemcpy(x.p + r * s.K, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "rows");
    const int64_t wide = s.N + 64, pad = 2;   // rows further apart, and rows past the last one: nobody may touch either
    const Buffer<float> y((size_t) ((kMost + pad) * (s.count == 2 ? wide : s.N))), y2((size_t) (s.count == 2 ? (kMost + pad) * wide : 1)),
        inj((size_t) (s.streams ? (kMost + pad) * 4 : 1));
    std::vector<uint8_t> flat;   // both matrices' bytes, the second 4 bytes off a 16-byte word
    const size_t second = (stored[0].size() + 15) / 16 * 16 + (s.form == Form::Q8 ? 4 : 0);
    flat.resize(s.count == 2 ? second + stored[1].size() : stored[0].size());
    for (int m = 0; m < s.count; ++m) std::memcpy(flat.data() + (m ? second : 0), stored[(size_t) m].data(), stored[(size_t) m].size());
    const Buffer<uint8_t> w(flat);
    const Buffer<uint16_t> dimage(cells), dfour((size_t) std::max<int64_t>(1, (int64_t) four.size()));
    if (!four.empty()) ck(cudaMemcpy(dfour.p, four.data(), four.size() * 2, cudaMemcpyHostToDevice), "injections");
    // an 8-bit copy as the engine holds it
    int8_t* q = nullptr;
    uint16_t* sc = nullptr;
    const void* key = nullptr;
    basalt::kernels::Hc8View view;
    if (s.form == Form::Copy) {
        key = basalt::kernels::hc8_register(nullptr, (int) s.N, (int) s.K, &q, &sc);
        if (key == nullptr || !basalt::kernels::hc8_view(key, view) || view.srow != srow) {
            std::printf("%-24s no 8-bit copy\n", s.name);
            ++failures;
            return;
        }
        ck(cudaMemcpy(q, stored[0].data(), stored[0].size(), cudaMemcpyHostToDevice), "codes");
        ck(cudaMemcpy(sc, scales.data(), scales.size() * 2, cudaMemcpyHostToDevice), "scales");
    }
    // the image cuBLAS multiplied by
    if (s.form == Form::Q8) basalt::kernels::dequant_f16(8, w.p, 0, s.N, s.K, dimage.p, nullptr);
    else if (s.form == Form::Copy) basalt::kernels::hc8_dequant_f16(view, 0, s.N, dimage.p, nullptr);
    else ck(cudaMemcpy(dimage.p, image[0].data(), cells * 2, cudaMemcpyHostToDevice), "image");

    const size_t room_bytes = (size_t) 32 << 20;
    const Buffer<uint8_t> room(s.streams ? room_bytes : 1);
    const Buffer<unsigned> counts(v70::kNarrowCounts);
    ck(cudaMemset(counts.p, 0, v70::kNarrowCounts * 4), "counts");
    const auto own = [&](int64_t r0, int64_t T, int64_t ldy) {
        if (s.streams) {
            const v70::NarrowCopy copy{view.q, view.s, view.srow};
            v70::narrow_streams(x.p + r0 * s.K, s.form == Form::Copy ? &copy : nullptr, dimage.p, y.p, dfour.p, inj.p, T, s.N, s.K, room.p, room_bytes, counts.p, nullptr);
            return;
        }
        const void* const ws[2] = {s.form == Form::Q8 ? (const void*) w.p : dimage.p, w.p + second};
        float* const ys[2] = {y.p, y2.p};
        v70::narrow_product(s.form == Form::Q8 ? v70::NarrowForm::Q8_0 : v70::NarrowForm::F16, x.p + r0 * s.K, ws, ys, s.count, T, s.N, s.K, ldy, nullptr);
    };
    // one launch's outputs, the space around them checked: [matrix, or the injections last][T, its rows]
    size_t stray = 0;
    const auto run = [&](const std::function<void()>& launch, int64_t T, int64_t ldy, bool with_inj) {
        std::vector<std::vector<float>> out;
        struct Part { float* p; int64_t n, ld; };
        std::vector<Part> parts{{y.p, s.N, ldy}};
        if (s.count == 2) parts.push_back({y2.p, s.N, ldy});
        if (s.streams && with_inj) parts.push_back({inj.p, 4, 4});
        for (const Part& a : parts) ck(cudaMemset(a.p, 0xFF, (size_t) ((T + pad) * a.ld) * 4), "memset");
        launch();
        for (const Part& a : parts) {
            std::vector<float> all((size_t) ((T + pad) * a.ld)), o((size_t) (T * a.n));
            ck(cudaMemcpy(all.data(), a.p, all.size() * 4, cudaMemcpyDeviceToHost), "run");
            for (int64_t t = 0; t < T + pad; ++t) {
                const float* r = all.data() + t * a.ld;
                if (t < T) std::memcpy(o.data() + t * a.n, r, (size_t) a.n * 4);
                for (int64_t f = t < T ? a.n : 0; f < a.ld; ++f) {
                    uint32_t u;
                    std::memcpy(&u, r + f, 4);
                    stray += u != 0xFFFFFFFFu;
                }
            }
            out.push_back(std::move(o));
        }
        return out;
    };
    const std::vector<std::vector<float>> ref = run([&] { own(0, kBase, s.N); }, kBase, s.N, true);
    const auto off = [&](const std::vector<std::vector<float>>& got, int64_t r0, int64_t T) {   // against the same rows of the reference
        size_t d = 0;
        for (size_t p = 0; p < got.size(); ++p) {
            const std::vector<float>& want = ref[p];
            const int64_t n = (int64_t) got[p].size() / T;
            for (int64_t t = 0; t < T; ++t)
                if (std::memcmp(got[p].data() + t * n, want.data() + (r0 + t) % kBase * n, (size_t) n * 4) != 0)
                    for (int64_t f = 0; f < n; ++f) d += std::memcmp(&got[p][(size_t) (t * n + f)], &want[(size_t) ((r0 + t) % kBase * n + f)], 4) != 0;
        }
        return d;
    };
    const auto somewhere = [&](int64_t T) { return T == kMost ? 0 : (int64_t) (rng() % (uint32_t) (kMost - T)); };

    // 1. every width, every height of block
    size_t d = 0, n = 0;
    for (const int64_t T : {1, 2, 7, 15, 16, 17, 31, 32, 33, 48, 49, 63, 64, 65, 80, 81, 100, 128, 129, 200, 300, 511, 512, 700, 1000, 2049, 4096, 8191, 32768})
        for (const int rows : {0, 16, 32, 64}) {
            if (rows != 0 && T > 2049) continue;
            for (const int64_t ldy : {s.N, wide}) {
                if (ldy == wide && (s.count != 2 || T > 300)) continue;
                v70::narrow_block_rows(rows);
                const int64_t r0 = somewhere(T);
                const auto got = run([&] { own(r0, T, ldy); }, T, ldy, true);
                d += off(got, r0, T);
                for (const auto& g : got) n += g.size();
            }
        }
    v70::narrow_block_rows(0);
    std::printf("%-24s %4lld x %5lld: %zu of %zu values differ from the same rows in another launch, %zu written beside the rows\n", s.name, (long long) s.N,
                (long long) s.K, d, n, stray);
    failures += d != 0 || stray != 0;

    // 2. the error, over 512 rows of cuBLAS's choice and as many of ours: the root mean square of both against the product in fp64
    {
        cublasHandle_t h = nullptr;
        const int64_t T = 512, R = 48;
        const float one = 1.0f, zero = 0.0f;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS ||
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) s.N, (int) T, (int) s.K, &one, dimage.p, CUDA_R_16F, (int) s.K, x.p, CUDA_R_16F, (int) s.K, &zero, y.p,
                         CUDA_R_32F, (int) s.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "cuBLAS failed\n");
            std::exit(1);
        }
        std::vector<float> theirs((size_t) (R * s.N));
        ck(cudaMemcpy(theirs.data(), y.p, theirs.size() * 4, cudaMemcpyDeviceToHost), "cuBLAS");
        cublasDestroy(h);
        double a = 0, b = 0, size = 0;
        for (int64_t t = 0; t < R; ++t)
            for (int64_t f = 0; f < s.N; ++f) {
                double sum = 0;
                for (int64_t k = 0; k < s.K; ++k) sum += (double) f32_from_f16(hx[(size_t) (t * s.K + k)]) * exact[0][(size_t) (f * s.K + k)];
                const double mine = (double) ref[0][(size_t) (t * s.N + f)] - sum, cu = (double) theirs[(size_t) (t * s.N + f)] - sum;
                a += mine * mine;
                b += cu * cu;
                size += sum * sum;
            }
        const bool less = std::sqrt(a) <= 1.05 * std::sqrt(b), ok = less || std::sqrt(a / size) < 1.0 / (1 << 21);
        std::printf("%-24s error against the exact product: %.3g of its size, cuBLAS's %.3g%s\n", s.name, std::sqrt(a / size), std::sqrt(b / size),
                    less ? "" : ok ? " (larger, both at the sums' last bits)" : ": LARGER");
        failures += !ok;
    }

    // 3. the sums over blocks, many times
    if (s.streams) {
        d = 0;
        for (int i = 0; i < 400; ++i) {
            const int64_t T = 1 + (int64_t) (rng() % 700), r0 = somewhere(T);
            d += off(run([&] { own(r0, T, s.N); }, T, s.N, true), r0, T);
        }
        std::vector<unsigned> left(v70::kNarrowCounts);
        ck(cudaMemcpy(left.data(), counts.p, left.size() * 4, cudaMemcpyDeviceToHost), "counts");
        const size_t set = (size_t) std::count_if(left.begin(), left.end(), [](unsigned c) { return c != 0; });
        std::printf("%-24s 400 launches: %zu values differ, %zu counters left set\n", s.name, d, set);
        failures += d != 0 || set != 0;
    }

    // 4. the engine's entries
    basalt::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(nullptr, 4 * s.N * s.K, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        std::exit(1);
    }
    size_t alone = 0, together = 0;
    for (const int64_t T : {1, 37, 64, 300, 513, 2049, 5000}) {
        const int64_t r0 = somewhere(T);
        const uint16_t* const rows = x.p + r0 * s.K;
        if (s.streams) {
            const auto* const down = (const uint16_t*) (s.form == Form::Copy ? key : (const void*) w.p);
            bool took = true;
            together += off(run([&] { took = gemm.hc_reads(rows, down, y.p, s.N, dfour.p, inj.p, T, s.K, true); }, T, s.N, true), r0, T);
            if (!took) {
                std::printf("%-24s Gemm::hc_reads did not take it\n", s.name);
                ++failures;
                break;
            }
            alone += off(run([&] { gemm.bf16_w(rows, down, y.p, T, s.N, s.K, 0, true); }, T, s.N, false), r0, T);
        } else if (s.form == Form::Q8) {
            alone += off(run([&] { gemm.native(rows, 8, w.p, y.p, T, s.N, s.K); gemm.native(rows, 8, w.p + second, y2.p, T, s.N, s.K); }, T, s.N, false), r0, T);
            together += off(run([&] { gemm.native_pair(rows, 8, {w.p, w.p + second}, {y.p, y2.p}, T, s.N, s.K); }, T, s.N, false), r0, T);
        } else {
            alone += off(run([&] { gemm.bf16(rows, (const uint16_t*) w.p, y.p, T, s.N, s.K, 0, 0.0f, true); }, T, s.N, false), r0, T);
            together += off(run([&] { gemm.bf16_w(rows, (const uint16_t*) w.p, y.p, T, s.N, s.K, 0, true); }, T, s.N, false), r0, T);
        }
    }
    std::printf("%-24s through Gemm: %zu values differ one matrix at a time, %zu together\n", s.name, alone, together);
    failures += alone != 0 || together != 0;
}
}  // namespace

int main() {
    basalt::core::diagnostics().exp["prefill_narrow"] = 2;   // the V100's own kernel at every width: the bits held here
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
