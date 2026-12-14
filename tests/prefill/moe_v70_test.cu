// tests/prefill/moe_v70_test.cu - (Lapilli, V100) a prompt chunk's routed experts on the tensor cores (moe_v70.hpp) against a
// double-precision reference, against themselves (a row's bits with other rows beside it, in another launch or alone), and
// against MMQ's path (gate/up, silu, the hidden rows to q8_1, down): the two paths' distances to the exact products of the
// fp32 activations, and their times at the chunk sizes the engine reads. Every weight format, an NVFP4 file's fp32 factors,
// gate and up in two formats. The weights are ggml's quantizers' where they need no importance matrix, random blocks elsewhere.
//     moe_v70_test [--no-bench | --rows N ...]          exit 1 on a failure, 77 without a V100
// --rows N ...: only the Flash-Next's shapes, 64 experts of N rows a launch, as a prompt's, twenty launches each
#include "basalt/ggml/ggml.h"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_v70.hpp"
#include "mmq_random_blocks.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace mmq = basalt::prefill::mmq;
namespace v70 = basalt::prefill::v70;

constexpr int E = 16;
int fails = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
struct Dev {
    uint8_t* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc((void**) &p, n + 4096), "cudaMalloc"); ck(cudaMemset(p, 0, n + 4096), "cudaMemset"); }
    Dev(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    template <class T> T* as() const { return reinterpret_cast<T*>(p); }
};
void up(void* d, const void* h, size_t n) { ck(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice), "upload"); }
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}
template <class F> void parallel(int n, F f) {
    const int k = std::max(1, (int) std::thread::hardware_concurrency() / 2);
    std::vector<std::thread> th;
    for (int t = 0; t < k; ++t) th.emplace_back([&, t] { for (int i = t; i < n; i += k) f(i); });
    for (auto& t : th) t.join();
}

size_t al16(size_t n) { return (n + 15) / 16 * 16; }

// NVFP4 blocks are random: an NVFP4 file's use their scales' whole range, and its fp32 factors bring them back
bool quantized(ggml_type t) { return mmq_test::quantizable(t) && t != GGML_TYPE_NVFP4; }

struct Pack {   // the experts' matrices and the values they hold, an NVFP4 file's factors in them
    ggml_type gt, ut, dt;
    int embd, ff;
    size_t gb, ub, db, up_at, down_at, tail_at, stride;
    bool tails;
    double gain = 1.0;                           // the activations' size for which the products stay near one
    std::vector<uint8_t> blobs;                  // gate, up, down, {gate, up, down factors, 0} an expert
    std::vector<std::vector<float>> w;
    Pack(ggml_type g, ggml_type u, ggml_type d, int n, int f, int distinct)
        : gt(g), ut(u), dt(d), embd(n), ff(f), tails(g == GGML_TYPE_NVFP4 || u == GGML_TYPE_NVFP4 || d == GGML_TYPE_NVFP4) {
        gb = mmq::matrix_bytes(gt, ff, embd);
        ub = mmq::matrix_bytes(ut, ff, embd);
        db = mmq::matrix_bytes(dt, embd, ff);
        up_at = al16(gb);
        down_at = up_at + al16(ub);
        tail_at = down_at + al16(db);
        stride = (tail_at + 16 + 4095) / 4096 * 4096;
        blobs.assign(stride * E, 0);
        w.resize(E);
        const size_t nv = (size_t) embd * ff;
        std::vector<double> square((size_t) distinct);
        parallel(distinct, [&](int e) {
            std::mt19937 rng(100 + e);
            std::normal_distribution<float> nd(0.0f, 0.02f);
            std::vector<float> v(nv);
            w[(size_t) e].resize(3 * nv);
            uint8_t* b = blobs.data() + stride * (size_t) e;
            const auto fill = [&](ggml_type t, size_t at, size_t bytes, int rows, int cols, float* out, float scale) {
                if (quantized(t)) {
                    for (float& x : v) x = nd(rng);
                    ggml_quantize_chunk(t, v.data(), b + at, 0, rows, cols);
                } else {   // twice: the second time at a model's weights' size
                    const std::mt19937 same = rng;
                    mmq_test::random_blocks(t, b + at, bytes, rng);
                    ggml_get_type_traits(t)->to_float(b + at, out, (int64_t) nv);
                    double s = 0;
                    for (size_t k = 0; k < nv; ++k) s += (double) out[k] * out[k] / (double) nv;
                    rng = same;
                    mmq_test::random_blocks(t, b + at, bytes, rng, std::max(0, (int) std::lround(std::log2(std::sqrt(s) / 0.02))));
                }
                ggml_get_type_traits(t)->to_float(b + at, out, (int64_t) nv);
                for (size_t k = 0; k < nv; ++k) out[k] *= scale;
            };
            float tail[4] = {1.0f, 1.0f, 1.0f, 0.0f};
            if (tails)
                for (int k = 0; k < 3; ++k) tail[k] = 0.0007f * (float) (1 + rng() % 5);
            std::memcpy(b + tail_at, tail, 16);
            fill(gt, 0, gb, ff, embd, w[(size_t) e].data(), tail[0]);
            fill(ut, up_at, ub, ff, embd, w[(size_t) e].data() + nv, tail[1]);
            fill(dt, down_at, db, embd, ff, w[(size_t) e].data() + 2 * nv, tail[2]);
            for (size_t k = 0; k < 2 * nv; ++k) square[(size_t) e] += (double) w[(size_t) e][k] * w[(size_t) e][k] / (2.0 * (double) nv);
        });
        gain = 0.02 / std::sqrt(*std::max_element(square.begin(), square.end()));
        for (int e = distinct; e < E; ++e) {
            std::memcpy(blobs.data() + stride * (size_t) e, blobs.data() + stride * (size_t) (e % distinct), stride);
            w[(size_t) e] = w[(size_t) (e % distinct)];
        }
    }
};

struct Chunk {   // the activations of `T` tokens and each expert's rows
    int T;
    std::vector<float> x;
    std::vector<int32_t> bounds, src;
    Chunk(int tokens, int embd, const std::vector<int>& n, std::mt19937& rng, double gain = 1.0) : T(tokens) {
        x.resize((size_t) T * embd);
        std::normal_distribution<float> nx(0.0f, 1.0f);
        for (int t = 0; t < T; ++t) {
            const float a = (float) gain * std::ldexp(1.0f, (int) (rng() % 7) - 3);
            for (int c = 0; c < embd; ++c) x[(size_t) t * embd + c] = a * nx(rng) * (rng() % 97 == 0 ? 12.0f : 1.0f);
        }
        bounds.push_back(0);
        for (int e = 0; e < E; ++e) {
            for (int r = 0; r < n[(size_t) e]; ++r) src.push_back((int32_t) (rng() % (unsigned) T));
            bounds.push_back((int32_t) src.size());
        }
    }
};

// the rows' outputs in double precision, from the activations as they are or as their q8_1 values
std::vector<double> reference(const Pack& p, const Chunk& c, bool q8) {
    const int R = c.bounds.back();
    std::vector<double> out((size_t) R * p.embd);
    std::vector<int> expert((size_t) R);
    for (int e = 0; e < E; ++e)
        for (int r = c.bounds[(size_t) e]; r < c.bounds[(size_t) e + 1]; ++r) expert[(size_t) r] = e;
    parallel(R, [&](int r) {
        std::vector<double> x((size_t) p.embd), h((size_t) p.ff);
        const float* xr = c.x.data() + (size_t) c.src[(size_t) r] * p.embd;
        for (int b = 0; b < p.embd; b += 32) {
            float m = 0.0f;
            for (int k = 0; k < 32; ++k) m = std::max(m, std::fabs(xr[b + k]));
            const float d = m / 127.0f;
            for (int k = 0; k < 32; ++k) x[(size_t) (b + k)] = q8 ? (d > 0 ? std::round(xr[b + k] / d) * (double) d : 0.0) : xr[b + k];
        }
        const float* w = p.w[(size_t) expert[(size_t) r]].data();
        for (int f = 0; f < p.ff; ++f) {
            double g = 0, u = 0;
            const float *wg = w + (size_t) f * p.embd, *wu = w + (size_t) (p.ff + f) * p.embd;
            for (int k = 0; k < p.embd; ++k) { g += wg[k] * x[(size_t) k]; u += wu[k] * x[(size_t) k]; }
            h[(size_t) f] = g / (1.0 + std::exp(-g)) * u;
        }
        const float* wd = w + (size_t) 2 * p.ff * p.embd;
        for (int o = 0; o < p.embd; ++o) {
            double s = 0;
            for (int k = 0; k < p.ff; ++k) s += wd[(size_t) o * p.ff + k] * h[(size_t) k];
            out[(size_t) r * p.embd + o] = s;
        }
    });
    return out;
}
// the largest and the mean, over the rows, of |a - ref| / |ref| (2-norms)
std::pair<double, double> distance(const std::vector<float>& a, const std::vector<double>& ref, int cols) {
    double worst = 0, sum = 0;
    const size_t R = ref.size() / (size_t) cols;
    for (size_t r = 0; r < R; ++r) {
        double d = 0, n = 0;
        for (int c = 0; c < cols; ++c) {
            const double v = ref[r * cols + c], e = a[r * cols + c] - v;
            d += e * e;
            n += v * v;
        }
        const double q = std::sqrt(d / std::max(n, 1e-300));
        worst = std::isfinite(q) ? std::max(worst, q) : INFINITY;
        sum += q;
    }
    return {worst, sum / (double) R};
}

struct Card {
    Dev blobs, x, src, x16, h16, out, xq, gu, h, hq, gateb, upb, downb, bounds, ids, tail;
    mmq::Context ctx;
    const Pack& p;
    Card(const Pack& pk, int T, int R)
        : blobs(pk.blobs.size()), x((size_t) T * pk.embd * 4), src((size_t) R * 4), x16((size_t) T * pk.embd * 2), h16((size_t) R * pk.ff * 2),
          out((size_t) R * pk.embd * 4), xq(mmq::q8_bytes(R, pk.embd)), gu((size_t) R * 2 * pk.ff * 4 + mmq::q8_bytes(T, pk.embd)), h((size_t) R * pk.ff * 4),
          hq(mmq::q8_bytes(R, pk.ff)), gateb((pk.gb + pk.ub) * E + 65536), upb(pk.ub * E + 65536), downb(pk.db * E + 65536), bounds((E + 1) * 4),
          ids((size_t) R * 4), tail(16 * E), p(pk) {
        up(blobs.p, pk.blobs.data(), pk.blobs.size());
        const size_t g = gate_bytes();
        for (int e = 0; e < E; ++e) {
            const uint8_t* b = blobs.p + pk.stride * (size_t) e;
            const auto copy = [&](uint8_t* d, size_t at, size_t n) { ck(cudaMemcpy(d, b + at, n, cudaMemcpyDeviceToDevice), "MMQ's layout"); };
            copy(gateb.p + g * (size_t) e, 0, pk.gb);
            copy(pk.gt == pk.ut ? gateb.p + g * (size_t) e + pk.gb : upb.p + pk.ub * (size_t) e, pk.up_at, pk.ub);
            copy(downb.p + pk.db * (size_t) e, pk.down_at, pk.db);
            copy(tail.p + 16 * e, pk.tail_at, 16);
        }
        mmq::iota(ids.as<int32_t>(), R, nullptr);
        mmq::load(pk.gt, (pk.gt == pk.ut ? 2 : 1) * pk.ff);
        mmq::load(pk.ut, (pk.gt == pk.ut ? 2 : 1) * pk.ff);
        mmq::load(pk.dt, pk.embd);
    }
    size_t gate_bytes() const { return p.gt == p.ut ? p.gb + p.ub : p.gb; }   // one product for both, or one each
    v70::Group group(const Chunk& c, int from, int to) const {
        v70::Group g;
        g.gu_type = p.gt; g.up_type = p.ut; g.d_type = p.dt; g.embd = p.embd; g.ff = p.ff;
        g.up_at = p.up_at; g.down_at = p.down_at; g.tail_at = p.tails ? p.tail_at : 0;
        for (int e = from; e < to; ++e) {
            const uint8_t* b = blobs.p + p.stride * (size_t) e;
            g.add(b, c.bounds[(size_t) e], c.bounds[(size_t) e + 1] - c.bounds[(size_t) e]);
        }
        return g;
    }
    void load(const Chunk& c) { up(x.p, c.x.data(), c.x.size() * 4); up(src.p, c.src.data(), c.src.size() * 4); up(bounds.p, c.bounds.data(), c.bounds.size() * 4); }
    void run_v70(const Chunk& c) {
        mmq::quantize(x.as<float>(), nullptr, gu.p, v70::kActType, p.embd, p.embd, c.T, nullptr);
        v70::activations(gu.p, c.T, p.embd, x16.as<uint16_t>(), nullptr);
        v70::experts(group(c, 0, E), x16.as<uint16_t>(), src.as<int32_t>(), h16.as<uint16_t>(), out.as<float>(), nullptr);
    }
    void run_mmq(const Chunk& c) {
        const int R = c.bounds.back();
        int most = 0;
        for (int e = 0; e < E; ++e) most = std::max(most, c.bounds[(size_t) e + 1] - c.bounds[(size_t) e]);
        mmq::quantize(x.as<float>(), src.as<int32_t>(), xq.p, p.gt, p.embd, p.embd, R, nullptr);
        mmq::Product g;
        g.w = gateb.p; g.type = p.gt; g.w_rows = (p.gt == p.ut ? 2 : 1) * p.ff; g.w_cols = p.embd; g.expert_bytes = gate_bytes(); g.n = E; g.xq = xq.p;
        g.bounds = bounds.as<int32_t>(); g.ids = ids.as<int32_t>(); g.total_rows = R; g.max_rows = most; g.dst = gu.as<float>(); g.ld_dst = 2 * p.ff;
        ctx.run(g, nullptr);
        if (p.gt != p.ut) {
            mmq::quantize(x.as<float>(), src.as<int32_t>(), xq.p, p.ut, p.embd, p.embd, R, nullptr);   // up's layout of the rows
            g.w = upb.p; g.type = p.ut; g.expert_bytes = p.ub; g.dst = gu.as<float>() + p.ff;
            ctx.run(g, nullptr);
        }
        mmq::swiglu(gu.as<float>(), h.as<float>(), R, p.ff, false, nullptr, p.tails ? tail.as<float>() : nullptr, bounds.as<int32_t>(), E);
        mmq::quantize(h.as<float>(), nullptr, hq.p, p.dt, p.ff, p.ff, R, nullptr);
        mmq::Product d = g;
        d.w = downb.p; d.type = p.dt; d.w_rows = p.embd; d.w_cols = p.ff; d.expert_bytes = p.db; d.xq = hq.p; d.dst = out.as<float>(); d.ld_dst = p.embd;
        ctx.run(d, nullptr);
    }
};

std::vector<int> rows_around(int mean, std::mt19937& rng) {   // many small experts, a few long ones, as a routing gives
    std::exponential_distribution<double> d(1.0);
    std::vector<int> n((size_t) E);
    for (int& v : n) v = (int) (mean * d(rng) + 0.5);
    return n;
}
double time_us(Card& c, const Chunk& k, bool v) {
    std::vector<double> t;
    for (int i = 0; i < 9; ++i) {
        ck(cudaDeviceSynchronize(), "sync");
        const auto a = std::chrono::steady_clock::now();
        for (int j = 0; j < 4; ++j) v ? c.run_v70(k) : c.run_mmq(k);
        ck(cudaDeviceSynchronize(), "sync");
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / 4);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

void check(const Pack& p, std::mt19937& rng) {
    std::vector<int> n = rows_around(9, rng);
    n[2] = 0; n[5] = 1; n[9] = 135; n[15] = 17;
    const Chunk c(97, p.embd, n, rng, p.gain);
    const int R = c.bounds.back();
    Card card(p, c.T, R);
    card.load(c);
    card.run_v70(c);
    ck(cudaDeviceSynchronize(), "v70");
    const std::vector<float> a = down(card.out.as<float>(), (size_t) R * p.embd);
    const std::vector<double> q8 = reference(p, c, true), fp = reference(p, c, false);
    const auto own = distance(a, q8, p.embd), far = distance(a, fp, p.embd);
    card.run_mmq(c);
    ck(cudaDeviceSynchronize(), "mmq");
    const auto mm = distance(down(card.out.as<float>(), (size_t) R * p.embd), fp, p.embd);
    // the same rows: one expert a launch, then one row a launch
    size_t diff = 0;
    ck(cudaMemset(card.out.p, 0, (size_t) R * p.embd * 4), "memset");
    for (int e = 0; e < E; ++e) v70::experts(card.group(c, e, e + 1), card.x16.as<uint16_t>(), card.src.as<int32_t>(), card.h16.as<uint16_t>(), card.out.as<float>(), nullptr);
    ck(cudaDeviceSynchronize(), "one expert a launch");
    const std::vector<float> b = down(card.out.as<float>(), (size_t) R * p.embd);
    for (size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0;
    for (int k = 0; k < 12; ++k) {
        v70::Group g = card.group(c, 9, 10);
        const int r = g.row[0] + (int) (rng() % 135);
        g.row[0] = r;
        g.rows[0] = 1;
        v70::experts(g, card.x16.as<uint16_t>(), card.src.as<int32_t>(), card.h16.as<uint16_t>(), card.out.as<float>(), nullptr);
        ck(cudaDeviceSynchronize(), "one row");
        const std::vector<float> o = down(card.out.as<float>() + (size_t) r * p.embd, (size_t) p.embd);
        diff += std::memcmp(o.data(), a.data() + (size_t) r * p.embd, o.size() * 4) != 0;
    }
    // random blocks mix scales of twelve binades in a row: their sums cancel more, and the same roundings weigh more
    const bool bad = !(own.first < (quantized(p.gt) && quantized(p.ut) && quantized(p.dt) ? 4e-3 : 8e-3)) || diff != 0;
    fails += bad;
    std::printf("%-7s gate, %-7s up, %-7s down, %d x %d, %d rows: %s; against the double products of the same q8_1 activations %.2e at most, "
                "%.2e on average; against those of the fp32 activations %.3e on average, MMQ %.3e; other launches: %zu differences\n",
                mmq_test::name_of(p.gt), mmq_test::name_of(p.ut), mmq_test::name_of(p.dt), p.embd, p.ff, R, bad ? "FAILS" : "ok", own.first, own.second,
                far.second, mm.second, diff);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = !(argc > 1 && std::strcmp(argv[1], "--no-bench") == 0);
    int n = 0, major = 0, minor = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
    if (major != 7 || minor >= 5) return 77;
    try {
        std::mt19937 rng(7);
        if (argc > 2 && std::strcmp(argv[1], "--rows") == 0) {
            const Pack p(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, 2560, 640, 2);
            for (int i = 2; i < argc; ++i) {
                const int N = std::atoi(argv[i]);
                const Chunk c(std::max(64, 10 * N), p.embd, std::vector<int>((size_t) E, N), rng);
                Card card(p, c.T, 4 * c.bounds.back());   // the hidden rows of four times the pack's experts
                card.load(c);
                card.run_v70(c);
                v70::Group g = card.group(c, 0, E);
                for (int k = 1; k < 4; ++k)
                    for (int e = 0; e < E; ++e) g.add(g.blob[e], g.row[e], g.rows[e]);
                const auto go = [&] { v70::experts(g, card.x16.as<uint16_t>(), card.src.as<int32_t>(), card.h16.as<uint16_t>(), card.out.as<float>(), nullptr); };
                go();
                ck(cudaDeviceSynchronize(), "sync");
                const auto a = std::chrono::steady_clock::now();
                for (int k = 0; k < 20; ++k) go();
                ck(cudaDeviceSynchronize(), "sync");
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / 20, fl = 8.0 * c.bounds.back() * 3 * p.ff * p.embd;
                std::printf("%4d rows an expert, %d experts: %7.0f us, %5.1f an expert (%4.1f TFLOP/s)\n", N, g.n, us, us / g.n, fl / us * 1e-6);
            }
            return 0;
        }
        struct Kind { ggml_type g, u, d; int embd, ff; bool bench = false; };
        std::vector<Kind> kinds = {{GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, 2560, 640, true},
                                   {GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, 2560, 640, true},
                                   {GGML_TYPE_Q5_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, 2560, 640, true},
                                   {GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, 2048, 512, true},
                                   {GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, 2560, 640},
                                   {GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, 2560, 640},     // gate and up in two formats
                                   {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, 2560, 640},
                                   {GGML_TYPE_IQ2_XS, GGML_TYPE_Q3_K, GGML_TYPE_IQ4_NL, 2560, 640},
                                   {GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1, 2048, 512},
                                   {GGML_TYPE_Q5_1, GGML_TYPE_Q5_1, GGML_TYPE_Q4_K, 2048, 512}};
        // the others as gate and up before a common down, then as down where its 512 values hold whole blocks
        for (const ggml_type f : {GGML_TYPE_Q6_K, GGML_TYPE_Q5_0, GGML_TYPE_Q3_K, GGML_TYPE_Q2_K, GGML_TYPE_Q2_0, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
                                  GGML_TYPE_MXFP4, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                                  GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M}) {
            kinds.push_back({f, f, GGML_TYPE_Q8_0, 2560, 640});
            kinds.push_back({f, f, f, 2048, 512});
        }
        for (const Kind& k : kinds) {
            const Pack p(k.g, k.u, k.d, k.embd, k.ff, k.bench ? 4 : 2);
            if (!v70::supported(k.g, k.d, k.embd, k.ff, k.u)) {
                std::printf("%s, %s and %s, %d x %d: not supported\n", mmq_test::name_of(k.g), mmq_test::name_of(k.u), mmq_test::name_of(k.d), k.embd, k.ff);
                ++fails;
                continue;
            }
            check(p, rng);
            if (!bench || !k.bench) continue;
            for (const int mean : {8, 20, 40, 80, 160, 325, 600}) {
                const std::vector<int> rows = rows_around(mean, rng);
                const Chunk c(std::max(64, mean * 50), k.embd, rows, rng, p.gain);
                const int R = c.bounds.back();
                Card card(p, c.T, R);
                card.load(c);
                const double tv = time_us(card, c, true), tm = time_us(card, c, false), fl = 2.0 * R * 3 * k.ff * k.embd;
                std::printf("  %5d rows (%4d at most): MMQ %7.0f us (%4.1f TFLOP/s), V100 kernels %7.0f us (%4.1f TFLOP/s): x%.2f\n", R,
                            *std::max_element(rows.begin(), rows.end()), tm, fl / tm * 1e-6, tv, fl / tv * 1e-6, tm / tv);
                std::fflush(stdout);
            }
        }
    } catch (const std::exception& e) {
        std::printf("moe_v70_test: error: %s\n", e.what());
        return 1;
    }
    std::printf("moe_v70_test: %s\n", fails ? "FAILS" : "OK");
    return fails ? 1 : 0;
}
