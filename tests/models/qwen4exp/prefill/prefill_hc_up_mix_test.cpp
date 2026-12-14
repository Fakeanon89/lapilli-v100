// tests/models/qwen4exp/prefill/prefill_hc_up_mix_test.cpp - gr_up_mix (the hc up product and the mix in one kernel) against the two
// steps it replaces (Gemm::bf16_w, then gr_mix_r) and a double-precision CPU product and mix (GPU, synthetic, no model):
//
//   1. every output (FP32, BF16 and its low part, FP16) bitwise equal to the two steps' at chunk widths from
//      kUpMixMinT up to a long prompt's chunk, with the weights as a BF16 matrix and as an 8-bit copy;
//   2. the mixed rows against the CPU reference (max abs and rel error, for the kernel and for the two steps);
//   3. a token's outputs do not depend on the chunk width or on the token's place in the chunk;
//   4. output hashes of both paths (FNV-1a over the three images);
//   5. unless --no-bench: us per call, TFLOP/s of the product and GB/s of the bytes moved, against the two steps;
//   6. (Lapilli) on a V100, gr_up_mix_v70 from FP16 images: the two steps' bits at every width, its BF16 rows or their image, with
//      any output left out, wherever a token stands, with gates in the hundreds (where it leaves its own sigmoid for the division) and
//      outputs past either end of FP16; and its time from a short prompt's lane to a long chunk.
//
//     build/prefill_hc_up_mix_test [--no-bench] [--v70]   (--v70: part 6 alone)
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/volta_card.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace P = basalt::prefill;
namespace K = basalt::kernels;

namespace {

constexpr int N = 2560, HC = 4, D = N * HC, LR = 320;

uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
double f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
int g_fail = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { std::printf("FAIL: %s\n", what.c_str()); ++g_fail; }
}
uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// the outputs of one path over T tokens
struct Out {
    float* mixed = nullptr;
    uint16_t *m16 = nullptr, *m16lo = nullptr, *mh = nullptr;
    void alloc(int64_t T) {
        cudaMalloc((void**) &mixed, (size_t) T * N * 4);
        cudaMalloc((void**) &m16, (size_t) T * N * 2);
        cudaMalloc((void**) &m16lo, (size_t) T * N * 2);
        cudaMalloc((void**) &mh, (size_t) T * N * 2);
    }
    void clear(int64_t T) {
        cudaMemset(mixed, 0xff, (size_t) T * N * 4);
        cudaMemset(m16, 0xff, (size_t) T * N * 2);
        cudaMemset(m16lo, 0xff, (size_t) T * N * 2);
        cudaMemset(mh, 0xff, (size_t) T * N * 2);
    }
};
// rows [t0, t0 + n) of a and b bitwise equal, b's rows starting at b_t0
size_t diff_rows(const Out& a, int64_t a_t0, const Out& b, int64_t b_t0, int64_t n) {
    const size_t e = (size_t) n * N;
    std::vector<uint32_t> x(e), y(e);
    std::vector<uint16_t> u(e), v(e);
    size_t bad = 0;
    cudaMemcpy(x.data(), a.mixed + a_t0 * N, e * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), b.mixed + b_t0 * N, e * 4, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < e; ++i) bad += x[i] != y[i];
    const uint16_t* pa[3] = {a.m16, a.m16lo, a.mh};
    const uint16_t* pb[3] = {b.m16, b.m16lo, b.mh};
    for (int k = 0; k < 3; ++k) {
        cudaMemcpy(u.data(), pa[k] + a_t0 * N, e * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(v.data(), pb[k] + b_t0 * N, e * 2, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < e; ++i) bad += u[i] != v[i];
    }
    return bad;
}
uint64_t hash_out(const Out& o, int64_t T) {
    std::vector<uint8_t> h((size_t) T * N * 4);
    uint64_t x = 1469598103934665603ull;
    cudaMemcpy(h.data(), o.mixed, (size_t) T * N * 4, cudaMemcpyDeviceToHost);
    x = fnv(h.data(), (size_t) T * N * 4, x);
    for (const uint16_t* p : {o.m16, o.mh}) {
        cudaMemcpy(h.data(), p, (size_t) T * N * 2, cudaMemcpyDeviceToHost);
        x = fnv(h.data(), (size_t) T * N * 2, x);
    }
    return x;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool bench = true, only_v70 = false;
    for (int i = 1; i < argc; ++i) {
        bench = bench && std::string(argv[i]) != "--no-bench";
        only_v70 = only_v70 || std::string(argv[i]) == "--v70";
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
    if (!only_v70 && basalt::volta::card()) {   // (Lapilli) a V100's two steps read FP16 images, and the engine never launches gr_up_mix there
        std::printf("a V100: gr_up_mix is never launched there (BASALT_UP_MIX=1 aside); part 6, its own kernel, alone\n");
        only_v70 = true;
    }
    const int64_t TM = 27798;   // one chunk of a long prompt
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    // inputs as the prompt path has them: lo16 = bf16(silu(lo / 4)), R the residual rows, rs their norms' scales,
    // w_norm about 1, w_up with a spread of magnitudes (and the 8-bit copy of it)
    std::vector<uint16_t> lo((size_t) TM * LR), wu((size_t) D * LR);
    for (auto& x : lo) { const float v = 2.0f * nd(rng) / HC; x = bf16(v / (1.0f + std::exp(-v))); }
    for (auto& x : wu) x = bf16(0.05f * nd(rng) * std::exp2((float) (int) (rng() % 6) - 3.0f));
    std::vector<float> R((size_t) TM * D), rs((size_t) TM * HC), wn(D);
    for (auto& x : R) x = nd(rng) * 0.7f;
    for (auto& x : rs) x = 1.0f + 0.25f * std::fabs(nd(rng));
    for (auto& x : wn) x = 1.0f + 0.3f * nd(rng);

    uint16_t *dlo, *dwu;
    float *dR, *drs, *dwn, *gated;
    cudaMalloc((void**) &dlo, lo.size() * 2); cudaMalloc((void**) &dwu, wu.size() * 2);
    cudaMalloc((void**) &dR, R.size() * 4); cudaMalloc((void**) &drs, rs.size() * 4); cudaMalloc((void**) &dwn, D * 4);
    cudaMalloc((void**) &gated, (size_t) TM * D * 4);
    cudaMemcpy(dlo, lo.data(), lo.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(drs, rs.data(), rs.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwn, wn.data(), D * 4, cudaMemcpyHostToDevice);
    cudaStream_t st;
    cudaStreamCreate(&st);
    P::Gemm gm;
    std::string err;
    if (!gm.init(st, 32ll << 20, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
    const void* wq = K::hc8_adopt(dwu, D, LR);   // the 8-bit copy, as the engine holds the hc matrices
    expect(wq != nullptr, "hc8_adopt");
    if (g_fail) return 1;
    Out a, b;
    a.alloc(TM); b.alloc(TM);
    // the two steps, and the kernel on the same BF16 weights
    auto two_steps = [&](const uint16_t* W, int64_t t0, int64_t T, const Out& o) {
        gm.bf16_w(dlo + t0 * LR, W, gated, T, D, LR);
        P::gr_mix_r(dR + t0 * D, drs + t0 * HC, dwn, gated, o.mixed, o.m16, T, st, o.mh, o.m16lo);
    };
    auto fused = [&](const uint16_t* W, int64_t t0, int64_t T, const Out& o, int64_t o_t0) {
        const uint16_t* w = gm.bf16_rows(W, D, LR);
        const bool ok = w != nullptr && P::gr_up_mix(dlo + t0 * LR, w, dR + t0 * D, drs + t0 * HC, dwn,
                                                     o.mixed + o_t0 * N, o.m16 + o_t0 * N, T, st, o.mh + o_t0 * N,
                                                     o.m16lo + o_t0 * N);
        expect(ok, "gr_up_mix launched");
    };

    // ---------------------------------------------------------------- 1. bitwise vs the two steps
    const int64_t widths[] = {P::kUpMixMinT, 64, 100, 127, 128, 129, 1000, 4099, 16384, TM};
    for (int wsel = 0; wsel < 2 && !only_v70; ++wsel) {
        const uint16_t* W = wsel == 0 ? dwu : (const uint16_t*) wq;
        for (int64_t T : widths) {
            a.clear(T); b.clear(T);
            two_steps(W, 0, T, a);
            fused(W, 0, T, b, 0);
            cudaStreamSynchronize(st);
            const size_t bad = diff_rows(a, 0, b, 0, T);
            std::printf("%s T=%-6lld outputs differing from the two steps: %zu of %lld\n", wsel ? "8-bit copy" : "bf16      ",
                        (long long) T, bad, (long long) T * N * 4);
            expect(bad == 0, "bitwise vs the two steps at T=" + std::to_string(T));
        }
    }
    expect(cudaGetLastError() == cudaSuccess, "no CUDA error");

    // ---------------------------------------------------------------- 2. CPU reference (sampled tokens of the last run)
    if (!only_v70) {
        const int64_t T = TM;
        std::vector<float> mk((size_t) T * N), m2((size_t) T * N);
        cudaMemcpy(mk.data(), b.mixed, mk.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(m2.data(), a.mixed, m2.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<uint16_t> wd(wu.size());
        const uint16_t* wdev = gm.bf16_rows((const uint16_t*) wq, D, LR);
        cudaMemcpy(wd.data(), wdev, wd.size() * 2, cudaMemcpyDeviceToHost);
        double ea = 0, eb = 0, ref = 0;
        for (int s = 0; s < 64; ++s) {
            const int64_t t = s == 0 ? 0 : s == 63 ? T - 1 : (int64_t) (rng() % T);
            for (int d = 0; d < N; ++d) {
                double m = 0;
                for (int c = 0; c < HC; ++c) {
                    const size_t j = (size_t) c * N + d;
                    double g = 0;
                    for (int k = 0; k < LR; ++k) g += f32(lo[(size_t) t * LR + k]) * f32(wd[j * LR + k]);
                    const double x = (double) R[(size_t) t * D + j] * rs[(size_t) t * HC + c] * wn[j];
                    m += x / (1.0 + std::exp(-g));
                }
                m /= HC;
                ea = std::max(ea, std::fabs(mk[(size_t) t * N + d] - m));
                eb = std::max(eb, std::fabs(m2[(size_t) t * N + d] - m));
                ref = std::max(ref, std::fabs(m));
            }
        }
        std::printf("vs CPU double (64 tokens of T=%lld): gr_up_mix max abs %.3e rel %.3e; two steps max abs %.3e rel %.3e\n",
                    (long long) T, ea, ea / ref, eb, eb / ref);
        expect(ea / ref < 1e-5, "gr_up_mix near the CPU reference");
    }

    // ---------------------------------------------------------------- 3. width and position independence
    if (!only_v70) {
        const int64_t T = 1000;
        b.clear(T);
        fused(dwu, 0, T, b, 0);
        Out c;
        c.alloc(T);
        c.clear(T);
        struct Part { int64_t t0, n; } parts[] = {{0, 33}, {33, 300}, {333, 129}, {462, 538}};
        for (const Part& p : parts) fused(dwu, p.t0, p.n, c, p.t0);
        cudaStreamSynchronize(st);
        size_t bad = diff_rows(b, 0, c, 0, T);
        // a token at a different place in its chunk: tokens 77.. as the first rows of a chunk
        c.clear(T);
        fused(dwu, 77, 200, c, 0);
        cudaStreamSynchronize(st);
        bad += diff_rows(b, 77, c, 0, 200);
        std::printf("width / position independence: %zu outputs differ\n", bad);
        expect(bad == 0, "outputs independent of the chunk width and the token's place");
    }

    // ---------------------------------------------------------------- 4. hashes
    if (!only_v70) {
        const int64_t T = 4099;
        a.clear(T); b.clear(T);
        two_steps((const uint16_t*) wq, 0, T, a);
        fused((const uint16_t*) wq, 0, T, b, 0);
        cudaStreamSynchronize(st);
        const uint64_t ha = hash_out(a, T), hb = hash_out(b, T);
        std::printf("hash T=%lld: two steps %016llx, gr_up_mix %016llx\n", (long long) T, (unsigned long long) ha,
                    (unsigned long long) hb);
        expect(ha == hb, "hashes equal");
    }

    // ---------------------------------------------------------------- 5. microbench
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto time_us = [&](auto&& f) {
        for (int i = 0; i < 3; ++i) f();
        cudaEventRecord(e0, st);
        const int reps = 20;
        for (int i = 0; i < reps; ++i) f();
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        return 1000.0 * ms / reps;
    };
    if (bench && !only_v70) {
        const int64_t T = TM;
        const double t2 = time_us([&] { two_steps((const uint16_t*) wq, 0, T, a); });
        const double tf = time_us([&] { fused((const uint16_t*) wq, 0, T, b, 0); });
        const double fl = 2.0 * T * D * LR;
        const double by2 = (double) T * D * 4 * 3 + (double) T * N * (4 + 2 + 2 + 2);   // gate write + read, R, outputs
        const double byf = (double) T * D * 4 + (double) T * N * (4 + 2 + 2 + 2);
        std::printf("bench T=%lld: two steps %.1f us (%.1f TFLOP/s, %.0f GB/s); gr_up_mix %.1f us (%.1f TFLOP/s, %.0f GB/s), "
                    "x%.2f\n",
                    (long long) T, t2, fl / t2 / 1e6, by2 / t2 / 1e3, tf, fl / tf / 1e6, byf / tf / 1e3, t2 / tf);
    }

    // ---------------------------------------------------------------- 6. the V100's own kernel (Lapilli)
    if (gm.takes_f16_rows(D * LR)) {
        std::vector<uint16_t> lh(lo.size());
        for (size_t i = 0; i < lo.size(); ++i) lh[i] = K::f16_from_bf16(lo[i]);
        uint16_t* dlh;
        cudaMalloc((void**) &dlh, lh.size() * 2);
        cudaMemcpy(dlh, lh.data(), lh.size() * 2, cudaMemcpyHostToDevice);
        auto own = [&](const uint16_t* W, int64_t t0, int64_t T, const Out& o, int64_t o_t0, bool image) {
            const uint16_t* w = gm.f16_rows(W, D, LR);
            const auto at = [&](auto* p) { return p == nullptr ? nullptr : p + o_t0 * N; };
            const bool ok = w != nullptr && P::gr_up_mix_v70(dlh + t0 * LR, w, dR + t0 * D, drs + t0 * HC, dwn, at(o.mixed), at(o.m16), at(o.mh), T, st, image);
            expect(ok, "gr_up_mix_v70 launched");
        };
        // the values of `o` that differ from the two steps' in `a`, the image of BF16 rows among them
        auto off = [&](const Out& o, int64_t o_t0, int64_t t0, int64_t T, bool image) {
            const size_t e = (size_t) T * N;
            std::vector<uint32_t> x(e), y(e);
            std::vector<uint16_t> u(e), v(e);
            size_t bad = 0;
            cudaMemcpy(x.data(), a.mixed + t0 * N, e * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(y.data(), o.mixed + o_t0 * N, e * 4, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < e; ++i) bad += x[i] != y[i];
            cudaMemcpy(u.data(), a.m16 + t0 * N, e * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(v.data(), o.m16 + o_t0 * N, e * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < e; ++i) bad += (image ? K::f16_from_bf16(u[i]) : u[i]) != v[i];
            cudaMemcpy(u.data(), a.mh + t0 * N, e * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(v.data(), o.mh + o_t0 * N, e * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < e; ++i) bad += u[i] != v[i];
            return bad;
        };
        const int64_t wide[] = {P::kUpMixMinT, 40, 63, 64, 65, 97, 127, 128, 129, 191, 256, 385, 640, 1000, 1280, 2560, 4099, 8192, 8193, 16384, TM};
        for (int wsel = 0; wsel < 2; ++wsel) {
            const uint16_t* W = wsel == 0 ? dwu : (const uint16_t*) wq;
            for (int64_t T : wide) {
                const bool image = (T ^ wsel) & 1;
                a.clear(T); b.clear(T);
                two_steps(W, 0, T, a);
                own(W, 0, T, b, 0, image);
                cudaStreamSynchronize(st);
                const size_t bad = off(b, 0, 0, T, image);
                std::printf("V100 kernel, %s T=%-6lld %s: values differing from the two steps: %zu of %lld\n", wsel ? "8-bit copy" : "bf16      ",
                            (long long) T, image ? "images" : "bf16  ", bad, (long long) T * N * 3);
                expect(bad == 0, "gr_up_mix_v70 bitwise vs the two steps at T=" + std::to_string(T));
            }
        }
        {   // hard rows over the first ones: a token in 13 with gates in the hundreds, past either end of the exponential and of the
            // reciprocal; a few with outputs past either end of FP16.  Then the first rows back.
            const int64_t TH = 1281;
            std::vector<uint16_t> l2(lo.begin(), lo.begin() + TH * LR), h2((size_t) TH * LR);
            std::vector<float> r2(R.begin(), R.begin() + TH * D);
            for (int64_t t = 0; t < TH; ++t) {
                if (t % 13 == 7) for (int64_t k = 0; k < LR; ++k) l2[(size_t) (t * LR + k)] = bf16((float) f32(l2[(size_t) (t * LR + k)]) * 400.0f);
                const float a = t % 97 == 5 ? 3e6f : t % 89 == 3 ? 2e-7f : 1.0f;
                for (int64_t d = 0; a != 1.0f && d < D; ++d) r2[(size_t) (t * D + d)] *= a;
            }
            for (size_t i = 0; i < h2.size(); ++i) h2[i] = K::f16_from_bf16(l2[i]);
            cudaMemcpy(dlo, l2.data(), l2.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dlh, h2.data(), h2.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dR, r2.data(), r2.size() * 4, cudaMemcpyHostToDevice);
            for (int64_t T : {(int64_t) P::kUpMixMinT, (int64_t) 100, (int64_t) 129, (int64_t) 1000, TH}) {
                a.clear(T); b.clear(T);
                two_steps((const uint16_t*) wq, 0, T, a);
                own((const uint16_t*) wq, 0, T, b, 0, true);
                cudaStreamSynchronize(st);
                const size_t bad = off(b, 0, 0, T, true);
                std::vector<float> g((size_t) T * D);
                cudaMemcpy(g.data(), gated, g.size() * 4, cudaMemcpyDeviceToHost);   // the two steps' gates
                size_t low = 0, high = 0;
                for (float v : g) { low += v < -88.0f; high += v > 88.0f; }
                std::printf("V100 kernel, hard rows T=%-5lld: values differing from the two steps: %zu of %lld (%zu gates under -88, %zu over 88)\n",
                            (long long) T, bad, (long long) T * N * 3, low, high);
                expect(bad == 0 && low > 0 && high > 0, "gr_up_mix_v70 bitwise on hard rows at T=" + std::to_string(T));
            }
            cudaMemcpy(dlo, lo.data(), (size_t) TH * LR * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dlh, lh.data(), (size_t) TH * LR * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dR, R.data(), (size_t) TH * D * 4, cudaMemcpyHostToDevice);
        }
        {   // parts of a chunk, a token at another place, outputs left out, nothing written past the rows
            const int64_t T = 1000;
            a.clear(T); b.clear(T + 8);
            two_steps((const uint16_t*) wq, 0, T, a);
            struct Part { int64_t t0, n; } parts[] = {{0, 33}, {33, 300}, {333, 129}, {462, 538}};
            for (const Part& p : parts) own((const uint16_t*) wq, p.t0, p.n, b, p.t0, true);
            cudaStreamSynchronize(st);
            size_t bad = off(b, 0, 0, T, true);
            std::vector<uint16_t> past((size_t) 8 * N);
            cudaMemcpy(past.data(), b.m16 + T * N, past.size() * 2, cudaMemcpyDeviceToHost);
            for (uint16_t v : past) bad += v != 0xffff;
            b.clear(T);
            own((const uint16_t*) wq, 77, 200, b, 0, true);
            Out some = b;
            some.mixed = nullptr;                                     // the attention half asks for no FP32 rows
            own((const uint16_t*) wq, 77 + 200, 200, some, 200, true);
            cudaStreamSynchronize(st);
            bad += off(b, 0, 77, 200, true);
            std::vector<uint16_t> u((size_t) 200 * N), v(u.size());
            cudaMemcpy(u.data(), a.mh + 277 * N, u.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(v.data(), b.mh + 200 * N, v.size() * 2, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < u.size(); ++i) bad += u[i] != v[i];
            std::vector<uint32_t> none((size_t) 200 * N);
            cudaMemcpy(none.data(), b.mixed + 200 * N, none.size() * 4, cudaMemcpyDeviceToHost);
            for (uint32_t x : none) bad += x != 0xffffffffu;
            std::printf("V100 kernel, parts of a chunk, other places, an output left out: %zu values off\n", bad);
            expect(bad == 0, "gr_up_mix_v70 independent of the width and the place");
        }
        if (bench)
            for (int64_t T : {64, 256, 1280, 4096, 8192, 16384}) {
                const double t2 = time_us([&] { two_steps((const uint16_t*) wq, 0, T, a); });
                const double to = time_us([&] { own((const uint16_t*) wq, 0, T, b, 0, true); });
                std::printf("bench T=%-6lld: two steps %.1f us; V100 kernel %.1f us (%.1f TFLOP/s, %.0f GB/s), x%.2f\n", (long long) T, t2, to,
                            2.0 * T * D * LR / to / 1e6, ((double) T * D * 4 + (double) T * N * 8) / to / 1e3, t2 / to);
            }
        cudaFree(dlh);
    } else {
        std::printf("V100 kernel: another card, skipped\n");
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
