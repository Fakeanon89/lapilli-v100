// tests/kernels/gdn_conv_recurrence_parity.cpp - (Lapilli, V100) gdn_conv_recurrence, whose kernels compute the prompt's convolution on
// the rows they read (gdn_prompt_v70.cu), against gdn_conv then gdn_recurrence: the output before and after the closing norm, the state
// and the convolution's history bitwise, 48 and 32 value heads, chunks of 1 to 8,192 tokens and chunks cut in two or more at odd
// places; that nothing is written past the rows; and the two's times.  The hard rows are huge where the convolution would look past
// the chunk's end.  Exit 77 without a GPU or on a card where the function is the two calls, 1 on a difference.
#include "basalt/kernels/gdn_prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {
constexpr int S = 128, HK = 16;
constexpr size_t kGuard = 4096;   // bytes after each buffer that nobody may touch

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
// a device buffer of n values and its guard, all bytes 0xFF until written
template <typename T> struct Buffer {
    T* p = nullptr;
    size_t n;
    explicit Buffer(size_t count) : n(count) {
        ck(cudaMalloc((void**) &p, bytes() + kGuard), "cudaMalloc");
        clear();
    }
    explicit Buffer(const std::vector<T>& h) : Buffer(h.size()) { set(h); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    size_t bytes() const { return n * sizeof(T); }
    void clear() { ck(cudaMemset(p, 0xFF, bytes() + kGuard), "memset"); }
    void set(const std::vector<T>& h) { ck(cudaMemcpy(p, h.data(), bytes(), cudaMemcpyHostToDevice), "copy"); }
    std::vector<T> get() const {
        std::vector<T> h(n);
        ck(cudaMemcpy(h.data(), p, bytes(), cudaMemcpyDeviceToHost), "copy");
        return h;
    }
    bool untouched(size_t from, size_t count) const {   // bytes
        std::vector<unsigned char> h(count);
        ck(cudaMemcpy(h.data(), (const char*) p + from, count, cudaMemcpyDeviceToHost), "copy");
        return std::all_of(h.begin(), h.end(), [](unsigned char c) { return c == 0xFF; });
    }
    bool guarded() const { return untouched(bytes(), kGuard); }
};
template <typename T> size_t differ(const std::vector<T>& a, const std::vector<T>& b) {
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return d;
}
struct Result {
    std::vector<float> y, yn, state, history;
    std::vector<uint16_t> y16;
    size_t from(const Result& o) const {
        return differ(y, o.y) + differ(yn, o.yn) + differ(y16, o.y16) + differ(state, o.state) + differ(history, o.history);
    }
};
}  // namespace

int main() {
    int devices = 0, major = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), "attribute");
    if (major >= 8 || std::getenv("BASALT_GDN_SERIAL")) {
        std::printf("the convolution and the recurrence are two calls here: skipped\n");
        return 77;
    }
    std::mt19937 rng(11);
    std::vector<float> normal(1 << 16);
    {
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : normal) v = nd(rng);
    }
    const auto noise = [&](size_t n, float scale) {
        std::vector<float> h(n);
        for (auto& v : h) v = scale * normal[rng() & 0xFFFF];
        return h;
    };
    const auto uniform = [&](size_t n, float lo, float hi) {
        std::vector<float> h(n);
        for (auto& v : h) v = lo + (hi - lo) * (float) (rng() >> 8) / 16777216.0f;
        return h;
    };
    struct Case {
        std::vector<int> parts;   // the chunk, or the parts it is read in
        bool hard = false;
    };
    const std::vector<Case> cases = {{{1}},          {{15}},           {{16}},         {{17}},          {{300}},           {{1281}},
                                     {{8192}},       {{1, 1, 1, 14}},  {{151, 149}},   {{2, 1279}},     {{4097, 4095}},    {{5}, true},
                                     {{17}, true},   {{300}, true},    {{151, 149}, true}};
    int fails = 0;
    for (const int HV : {48, 32}) {
        const size_t C = 2 * HK * S + HV * S, VD = (size_t) HV * S;
        for (const Case& c : cases) {
            size_t T = 0, widest = 0;
            for (const int n : c.parts) T += n, widest = std::max<size_t>(widest, n);
            std::vector<float> rows = noise(T * C, 1.0f), taps = noise(C * 4, 0.5f), history = noise(C * 3, 1.0f), state = noise(S * VD, 0.1f);
            if (c.hard) {
                // q and k hold nothing in the keys where the state is huge but at the last token, as the largest values are the last
                // token's: each under a null tap of its own token, so only a row past the end would show them
                for (size_t i = 0; i < S / 2 * VD; ++i) state[i] *= 1e13f;
                for (size_t i = 0; i < C; ++i) {
                    const bool key = i < 2 * HK * S;
                    if (key && i % S >= S / 2) continue;
                    taps[i * 4 + 3] = 0.0f;
                    if (!key) rows[(T - 1) * C + i] *= 1e13f;
                    for (size_t t = 0; key && t + 1 < T; ++t) rows[t * C + i] = 0.0f;
                    for (int j = 0; key && j < 3; ++j) history[i * 3 + j] = 0.0f;
                }
            }
            const Buffer<float> gate(uniform(T * HV, -0.52f, -0.02f)), beta(uniform(T * HV, 0.f, 1.f)), z(noise(T * VD, 1.0f)), gamma(uniform(S, 0.5f, 1.5f)), w(taps);
            Buffer<float> qkv(rows), hist(history), st(state), y(T * VD), yn(T * VD);
            Buffer<uint16_t> y16(T * VD);
            const size_t scratch = std::max<size_t>(widest * C * 4, k::gdn_work_bytes((int64_t) widest, HV));
            Buffer<float> h(scratch / 4), work(k::gdn_work_bytes((int64_t) widest, HV) / 4);
            const auto run = [&](bool one) {
                size_t at = 0;
                for (const int n : c.parts) {
                    float* const x = qkv.p + at * C;
                    if (one) {
                        k::gdn_conv_recurrence(hist.p, st.p, x, w.p, h.p, gate.p + at * HV, beta.p + at * HV, z.p + at * VD, gamma.p, 1e-6f, nullptr,
                                               y.p + at * VD, y16.p + at * VD, n, nullptr, k::GdnGate::Silu, yn.p + at * VD, HV);
                    } else {
                        k::gdn_conv(hist.p, x, w.p, h.p, n, nullptr, HV);
                        k::gdn_recurrence(st.p, h.p, gate.p + at * HV, beta.p + at * HV, z.p + at * VD, gamma.p, 1e-6f, work.p, y.p + at * VD,
                                          y16.p + at * VD, n, nullptr, k::GdnGate::Silu, yn.p + at * VD, nullptr, nullptr, HV);
                    }
                    at += n;
                }
            };
            Result r[2];
            bool kept = true, folded = true;
            for (const bool one : {false, true}) {
                hist.set(history), st.set(state);
                h.clear(), y.clear(), yn.clear(), y16.clear();
                run(one);
                ck(cudaDeviceSynchronize(), "sync");
                r[one] = {y.get(), yn.get(), st.get(), hist.get(), y16.get()};
                kept = kept && y.guarded() && yn.guarded() && y16.guarded() && h.guarded() && st.guarded() && hist.guarded() && qkv.guarded();
                // (its scratch is less than the convolution's rows, whose last ones are then left as they were)
                const size_t used = k::gdn_work_bytes((int64_t) widest, HV);
                if (one && used < scratch) folded = h.untouched(used, scratch - used);
            }
            const size_t d = r[1].from(r[0]);
            std::string name;
            for (const int n : c.parts) name += (name.empty() ? "" : " + ") + std::to_string(n);
            std::printf("%d value heads, %s tokens%s: %s%s%s", HV, name.c_str(), c.hard ? ", hard rows" : "",
                        d ? (std::to_string(d) + " values DIFFER").c_str() : "bitwise", kept ? "" : ", WRITTEN PAST THE ROWS",
                        folded ? "" : ", the convolution's rows WRITTEN");
            fails += d != 0 || !kept || !folded;
            if (c.parts.size() == 1 && !c.hard) {   // each in turn, so that neither finds its code warmer than the other
                std::vector<float> ms[2];
                for (int i = 0; i < 14; ++i) {
                    cudaEvent_t e0, e1;
                    cudaEventCreate(&e0), cudaEventCreate(&e1);
                    cudaEventRecord(e0);
                    run(i & 1);
                    cudaEventRecord(e1);
                    cudaEventSynchronize(e1);
                    float t = 0;
                    cudaEventElapsedTime(&t, e0, e1);
                    ms[i & 1].push_back(t);
                    cudaEventDestroy(e0), cudaEventDestroy(e1);
                }
                for (auto& v : ms) std::sort(v.begin(), v.end());
                std::printf("; the two calls %8.1f us, one %8.1f", 1e3 * ms[0][3], 1e3 * ms[1][3]);
            }
            std::printf("\n");
        }
    }
    std::printf(fails ? "FAIL\n" : "PASS\n");
    return fails ? 1 : 0;
}
