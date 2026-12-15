// tests/kernels/lora_parity.cpp - the LoRA kernels (include/basalt/kernels/lora.hpp) against FP64, and a row's bits whatever
// its window (rule "C"). GPU, synthetic, no model.
//
//     lora_parity [--bench]
//
// Eight adapters of random FP16 matrices (a pair's rank 8 to 37, with zero rows and columns to a multiple of 8; an adapter's
// stack up to 48), three outputs of 256, 136 and 72 values that some adapters leave alone, inputs of 64, 520, 2,816 and 4,096
// values in FP32, BF16 and FP16, rows that mix zero to four adapters at forces in [-2, 2]. Checked:
//   - every value of a row alone, and its h, against the sequence of operations the header writes, done on the CPU: the same
//     bits; and on a third of the rows against FP64 from the same FP16 matrices and inputs, within a bound (relative to the
//     sum of magnitudes);
//   - each row alone, then in windows of 2, 3, 8, 17, 64, 300 and 600 rows at random places beside other mixes and bare rows:
//     the same bits. Each window passes what an engine would: the adapters its rows use, and h as wide as their widest stack;
//     its size picks the tiles of both kernels (on a V100 down takes its 1 x 1 tile up to 64 rows here, its 2 x 2 at 300 and
//     its 4 x 4 at 600; up its 4-row tile up to four rows, its 16-row one past them);
//   - a prompt's 200 rows in one window, then cut at random places: the same bits;
//   - an output no adapter of a row changes keeps that row's bits (a NaN pattern), and h is written only where it is used;
//   - force 2 with B against force 1 with 2B: the same bits.
// --bench: down, up and both, timed at a public Gemma 4 adapter's shape (o, rank 8, inputs of 4,096 and 8,192) and at large
// ranks.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/lora.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;
namespace L = basalt::kernels::lora;

namespace {

constexpr int kOutputs = 3;
constexpr int kN[kOutputs] = {256, 136, 72};
constexpr int kPool = 600;

int failures = 0;
long checks = 0;

void expect(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 20) std::printf("FAIL %s\n", what.c_str());
}

void cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
T* dev(size_t n) {
    void* p = nullptr;
    cuda(cudaMalloc(&p, n * sizeof(T) + 16), "cudaMalloc");
    return static_cast<T*>(p);
}

template <class T>
void put(T* d, const std::vector<T>& h) { cuda(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "copy in"); }
template <class T>
void get(std::vector<T>& h, const T* d) { cuda(cudaMemcpy(h.data(), d, h.size() * sizeof(T), cudaMemcpyDeviceToHost), "copy out"); }

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// One output's pair of an adapter: B [n][rank padded], rows [r0, r0 + rank) of the adapter's h, unscale.
struct Pair {
    bool on = false;
    int rank = 0, padded = 0, r0 = 0;
    float unscale = 1.0f;
    std::vector<uint16_t> b;   // n x padded, FP16
};

struct Adapter {
    int stack = 0;               // its h's rows, the pairs' padded ranks together
    std::vector<uint16_t> a;     // stack x k, FP16, the padding rows zero
    Pair out[kOutputs];
};

struct World {
    int k = 0;
    L::X form = L::X::F32;
    int hr = 0;
    Adapter ad[L::kAdapters];
    std::vector<uint16_t> x16;   // kPool x k, BF16 or FP16 bits
    std::vector<float> x32;      // kPool x k, the values (FP32 form, or the 16-bit values exactly)
    std::vector<L::Mix> mix;     // kPool
    std::vector<float> y0[kOutputs];   // kPool x n: a row's starting values (a NaN pattern where no adapter of it changes it)
};

float h16(uint16_t v) { return f32_from_f16(v); }

/// The same world with every B doubled (exact: the values are far from FP16's largest).
World doubled(const World& like) {
    World w = like;
    for (auto& a : w.ad)
        for (auto& p : a.out)
            for (auto& v : p.b) v = f16_from_f32(2.0f * h16(v));
    return w;
}

World make_world(int k, L::X form, std::mt19937& rng) {
    World w;
    w.k = k;
    w.form = form;
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::uniform_int_distribution<int> coin(0, 99);
    // Every stack is 48 at most and adapter 0's is 48: on a V100 (80 SMs), down then takes its 1 x 1 tile up to 64 rows, its
    // 2 x 2 at 300 and its 4 x 4 at 600. Adapter 5 has a rank of 37 (40 with its zero rows).
    const int ranks[] = {8, 16, 11};
    for (int a = 0; a < L::kAdapters; ++a) {
        Adapter& A = w.ad[a];
        A.stack = 0;
        for (int z = 0; z < kOutputs; ++z) {
            Pair& p = A.out[z];
            p.on = a == 0 || (a == 5 ? z < 2 : coin(rng) < 75);
            if (!p.on) continue;
            p.rank = a == 0 ? 16 : a == 5 ? (z == 0 ? 37 : 8) : ranks[(a + 2 * z + coin(rng)) % 3];
            p.padded = (p.rank + 7) / 8 * 8;
            p.r0 = A.stack;
            A.stack += p.padded;
            p.unscale = std::ldexp(1.0f, -(6 + coin(rng) % 9));
            p.b.assign((size_t) kN[z] * p.padded, 0);
            for (int i = 0; i < kN[z]; ++i)
                for (int j = 0; j < p.rank; ++j) p.b[(size_t) i * p.padded + j] = f16_from_f32(u(rng) * 4096.0f);
        }
        if (A.stack == 0) {   // an adapter that changes only output 1
            Pair& p = A.out[1];
            p.on = true;
            p.rank = p.padded = 8;
            p.r0 = 0;
            A.stack = 8;
            p.b.assign((size_t) kN[1] * 8, 0);
            for (auto& v : p.b) v = f16_from_f32(u(rng) * 4096.0f);
        }
        A.a.assign((size_t) A.stack * k, 0);
        for (int z = 0; z < kOutputs; ++z) {
            const Pair& p = A.out[z];
            if (!p.on) continue;
            for (int j = 0; j < p.rank; ++j)
                for (int c = 0; c < k; ++c) A.a[(size_t) (p.r0 + j) * k + c] = f16_from_f32(u(rng) * 8192.0f);
        }
        w.hr = std::max(w.hr, A.stack);
    }
    w.x32.resize((size_t) kPool * k);
    w.x16.resize((size_t) kPool * k);
    for (size_t i = 0; i < w.x32.size(); ++i) {
        const float v = u(rng) * 3.0f;
        if (form == L::X::BF16) { w.x16[i] = bf16_from_f32(v); w.x32[i] = f32_from_bf16(w.x16[i]); }
        else if (form == L::X::F16) { w.x16[i] = f16_from_f32(v); w.x32[i] = h16(w.x16[i]); }
        else w.x32[i] = v;
    }
    w.mix.resize(kPool);
    for (int t = 0; t < kPool; ++t) {
        L::Mix& m = w.mix[t];
        const int c = coin(rng);
        const int n = c < 15 ? 0 : c < 65 ? 1 : c < 80 ? 2 : c < 92 ? 3 : 4;
        std::vector<int> ids(L::kAdapters);
        for (int i = 0; i < L::kAdapters; ++i) ids[(size_t) i] = i;
        std::shuffle(ids.begin(), ids.end(), rng);
        std::sort(ids.begin(), ids.begin() + n);
        for (int s = 0; s < L::kMixed; ++s) {
            m.who[s] = (int8_t) (s < n ? ids[(size_t) s] : -1);
            m.scale[s] = s < n ? (coin(rng) < 20 ? 1.0f : 2.0f * u(rng)) : 0.0f;
        }
    }
    for (int z = 0; z < kOutputs; ++z) {
        w.y0[z].resize((size_t) kPool * kN[z]);
        for (int t = 0; t < kPool; ++t) {
            bool touched = false;
            for (int s = 0; s < L::kMixed; ++s) touched |= w.mix[t].who[s] >= 0 && w.ad[w.mix[t].who[s]].out[z].on;
            for (int i = 0; i < kN[z]; ++i)
                w.y0[z][(size_t) t * kN[z] + i] = touched ? u(rng) : from_bits(0x7F800001u + (uint32_t) ((t * 7 + i) % 0x3FFFFF));
        }
    }
    return w;
}

/// The device copies of a world's matrices, and the kernels' argument lists.
struct Device {
    uint16_t* a[L::kAdapters] = {};
    uint16_t* b[L::kAdapters][kOutputs] = {};
    L::Down d;
    L::Up u;
};

Device upload(const World& w) {
    Device D;
    D.d.n = D.u.n = L::kAdapters;
    D.u.nout = kOutputs;
    for (int a = 0; a < L::kAdapters; ++a) {
        D.a[a] = dev<uint16_t>(w.ad[a].a.size());
        put(D.a[a], w.ad[a].a);
        D.d.id[a] = D.u.id[a] = a;
        D.d.a[a] = D.a[a];
        D.d.rank[a] = w.ad[a].stack;
        for (int z = 0; z < kOutputs; ++z) {
            const Pair& p = w.ad[a].out[z];
            if (!p.on) continue;
            D.b[a][z] = dev<uint16_t>(p.b.size());
            put(D.b[a][z], p.b);
            D.u.out[z].b[a] = D.b[a][z];
            D.u.out[z].rank[a] = p.padded;
            D.u.out[z].r0[a] = p.r0;
            D.u.out[z].unscale[a] = p.unscale;
        }
    }
    return D;
}

void release(Device& D) {
    for (auto* p : D.a) cudaFree(p);
    for (auto& row : D.b)
        for (auto* p : row) cudaFree(p);
}

/// Scratch for one window of up to kPool rows.
struct Scratch {
    void* x = nullptr;
    L::Mix* mix = nullptr;
    float* h = nullptr;
    float* y[kOutputs] = {};
    size_t h_floats = 0;
};

/// Runs `rows` (pool indices, in window order) through down and up, as an engine would: the lists hold the adapters the
/// window's rows use, in increasing number, and h's rows are as wide as the widest of their stacks (`hr_out`). Returns the
/// window's y, output by output.
std::vector<std::vector<float>> run(const World& w, const Device& D, Scratch& S, const std::vector<int>& rows,
                                    std::vector<float>* h_out = nullptr, int* hr_out = nullptr) {
    const int n = (int) rows.size();
    const int k = w.k;
    bool present[L::kAdapters] = {};
    for (int r = 0; r < n; ++r)
        for (int s = 0; s < L::kMixed; ++s)
            if (w.mix[(size_t) rows[(size_t) r]].who[s] >= 0) present[w.mix[(size_t) rows[(size_t) r]].who[s]] = true;
    L::Down d;
    L::Up u;
    u.nout = kOutputs;
    int hr = 8;
    for (int a = 0; a < L::kAdapters; ++a) {
        if (!present[a]) continue;
        const int i = d.n++;
        u.n = d.n;
        d.id[i] = u.id[i] = a;
        d.a[i] = D.d.a[a];
        d.rank[i] = D.d.rank[a];
        hr = std::max(hr, D.d.rank[a]);
        for (int z = 0; z < kOutputs; ++z) {
            u.out[z].b[i] = D.u.out[z].b[a];
            u.out[z].rank[i] = D.u.out[z].rank[a];
            u.out[z].r0[i] = D.u.out[z].r0[a];
            u.out[z].unscale[i] = D.u.out[z].unscale[a];
        }
    }
    if (hr_out) *hr_out = hr;
    if (w.form == L::X::F32) {
        std::vector<float> x((size_t) n * k);
        for (int r = 0; r < n; ++r) std::memcpy(&x[(size_t) r * k], &w.x32[(size_t) rows[(size_t) r] * k], (size_t) k * 4);
        put(static_cast<float*>(S.x), x);
    } else {
        std::vector<uint16_t> x((size_t) n * k);
        for (int r = 0; r < n; ++r) std::memcpy(&x[(size_t) r * k], &w.x16[(size_t) rows[(size_t) r] * k], (size_t) k * 2);
        put(static_cast<uint16_t*>(S.x), x);
    }
    std::vector<L::Mix> mix((size_t) n);
    for (int r = 0; r < n; ++r) mix[(size_t) r] = w.mix[(size_t) rows[(size_t) r]];
    put(S.mix, mix);
    std::vector<float> hpat((size_t) n * L::kMixed * hr);
    for (size_t i = 0; i < hpat.size(); ++i) hpat[i] = from_bits(0xFFC00000u | (uint32_t) (i % 0x3FFFFF));
    put(S.h, hpat);
    for (int z = 0; z < kOutputs; ++z) {
        std::vector<float> y((size_t) n * kN[z]);
        for (int r = 0; r < n; ++r)
            std::memcpy(&y[(size_t) r * kN[z]], &w.y0[z][(size_t) rows[(size_t) r] * kN[z]], (size_t) kN[z] * 4);
        put(S.y[z], y);
        u.out[z].y = S.y[z];
        u.out[z].ldy = kN[z];
        u.out[z].n = kN[z];
    }
    L::down(d, w.form, S.x, k, k, n, S.mix, S.h, hr, nullptr);   // no adapter in the window: both return at once
    L::up(u, n, S.mix, S.h, hr, nullptr);
    cuda(cudaDeviceSynchronize(), "kernels");
    std::vector<std::vector<float>> out(kOutputs);
    for (int z = 0; z < kOutputs; ++z) {
        out[(size_t) z].resize((size_t) n * kN[z]);
        get(out[(size_t) z], S.y[z]);
    }
    if (h_out) {
        h_out->resize((size_t) n * L::kMixed * hr);
        get(*h_out, S.h);
    }
    return out;
}

/// FP64 for one row: A x of each adapter of its mix (and the sums of the magnitudes), then any output value from them.
struct Reference {
    std::vector<double> s[L::kMixed], mag[L::kMixed];   // a slot's stack: sum_k x A[j][k], sum_k |x A[j][k]|

    Reference(const World& w, int t) {
        if (t < 0) return;
        const L::Mix& m = w.mix[(size_t) t];
        for (int slot = 0; slot < L::kMixed; ++slot) {
            if (m.who[slot] < 0) continue;
            const Adapter& A = w.ad[m.who[slot]];
            s[slot].assign((size_t) A.stack, 0.0);
            mag[slot].assign((size_t) A.stack, 0.0);
            for (int j = 0; j < A.stack; ++j)
                for (int c = 0; c < w.k; ++c) {
                    const double v = (double) w.x32[(size_t) t * w.k + c] * h16(A.a[(size_t) j * w.k + c]);
                    s[slot][(size_t) j] += v;
                    mag[slot][(size_t) j] += std::fabs(v);
                }
        }
    }
    void value(const World& w, int t, int z, int i, double& value, double& magnitude) const {
        value = w.y0[z][(size_t) t * kN[z] + i];
        magnitude = std::fabs(value);
        const L::Mix& m = w.mix[(size_t) t];
        for (int slot = 0; slot < L::kMixed; ++slot) {
            if (m.who[slot] < 0) continue;
            const Pair& p = w.ad[m.who[slot]].out[z];
            if (!p.on) continue;
            double u = 0.0, umag = 0.0;
            for (int j = 0; j < p.rank; ++j) {
                const double bj = h16(p.b[(size_t) i * p.padded + j]);
                u += bj * s[slot][(size_t) (p.r0 + j)] * m.scale[slot];
                umag += std::fabs(bj) * mag[slot][(size_t) (p.r0 + j)] * std::fabs(m.scale[slot]);
            }
            value += u * p.unscale;
            magnitude += umag * p.unscale;
        }
    }
};

/// a x b + c rounded once to a float, as the card's fused multiply-add does, without the C library's fmaf (one that rounds
/// twice would make this test fail on its own): the product is exact in double, the sum's error exact (two-sum), and a sum that
/// lands halfway between two floats goes the way the exact value lies.
float fma_once(float a, float b, float c) {
    const double p = (double) a * (double) b;
    const double s = p + (double) c;
    const double z = s - p;
    const double err = (p - (s - z)) + ((double) c - z);
    float f = (float) s;
    if (err != 0.0 && std::isfinite(s)) {
        const double fd = (double) f;
        if (fd != s) {
            const float g = std::nextafter(f, s > fd ? INFINITY : -INFINITY);
            if (std::fabs((double) g - s) == std::fabs(s - fd)) f = ((err > 0) == ((double) g > fd)) ? g : f;
        }
    }
    return f;
}

/// The sequence of operations include/basalt/kernels/lora.hpp writes, on the CPU, for one row: its h (slot by slot) and its y.
/// The card must give these bits: whatever its tiles, a row's values come out of this sequence and no other.
struct Canonical {
    std::vector<float> h[L::kMixed];
    std::vector<float> y[kOutputs];

    Canonical(const World& w, int t) {
        const L::Mix& m = w.mix[(size_t) t];
        const float* x = &w.x32[(size_t) t * w.k];
        for (int slot = 0; slot < L::kMixed; ++slot) {
            if (m.who[slot] < 0) continue;
            const Adapter& A = w.ad[m.who[slot]];
            h[slot].resize((size_t) A.stack);
            for (int j = 0; j < A.stack; ++j) {
                const uint16_t* a = &A.a[(size_t) j * w.k];
                float S = 0.0f;
                for (int c0 = 0; c0 < w.k; c0 += 512) {
                    float lane[32];
                    for (int l = 0; l < 32; ++l) {
                        float part = 0.0f;
                        for (int e = 0; e < 16 && c0 + 16 * l + e < w.k; ++e)
                            part = fma_once(x[c0 + 16 * l + e], h16(a[c0 + 16 * l + e]), part);
                        lane[l] = part;
                    }
                    for (int off = 16; off >= 1; off /= 2) {
                        float next[32];
                        for (int l = 0; l < 32; ++l) next[l] = lane[l] + lane[l ^ off];
                        std::memcpy(lane, next, sizeof lane);
                    }
                    S = S + lane[0];
                }
                h[slot][(size_t) j] = m.scale[slot] * S;
            }
        }
        for (int z = 0; z < kOutputs; ++z) {
            y[z].resize((size_t) kN[z]);
            for (int i = 0; i < kN[z]; ++i) {
                float tot = 0.0f;
                bool any = false;
                for (int slot = 0; slot < L::kMixed; ++slot) {   // the slots hold increasing numbers: the lists' order
                    if (m.who[slot] < 0) continue;
                    const Pair& p = w.ad[m.who[slot]].out[z];
                    if (!p.on) continue;
                    float acc = 0.0f;
                    for (int j = 0; j < p.padded; ++j)
                        acc = fma_once(h16(p.b[(size_t) i * p.padded + j]), h[slot][(size_t) (p.r0 + j)], acc);
                    tot = tot + p.unscale * acc;   // a power of two times acc: exact, then one rounding
                    any = true;
                }
                const float y0 = w.y0[z][(size_t) t * kN[z] + i];
                y[z][(size_t) i] = any ? y0 + tot : y0;
            }
        }
    }
};

void check_world(const World& w, std::mt19937& rng, const char* name) {
    Device D = upload(w);
    Scratch S;
    S.x = dev<float>((size_t) kPool * w.k);
    S.mix = dev<L::Mix>(kPool);
    S.h_floats = (size_t) kPool * L::kMixed * w.hr;
    S.h = dev<float>(S.h_floats);
    for (int z = 0; z < kOutputs; ++z) S.y[z] = dev<float>((size_t) kPool * kN[z]);

    // every row alone: the bits of the sequence, which all the windows must give; FP64 on a third of the rows; its h written
    // only where it is used, with the sequence's bits
    std::vector<std::vector<uint32_t>> alone((size_t) kPool * kOutputs);
    double worst = 0.0;
    long unwritten_bad = 0, h_bad = 0, not_sequence = 0, h_not_sequence = 0;
    for (int t = 0; t < kPool; ++t) {
        std::vector<float> h;
        int hr = 0;
        const auto y = run(w, D, S, {t}, &h, &hr);
        const bool exact = t % 3 == 0;   // FP64 on a third of the rows: enough, and quick
        const Reference ref_t = exact ? Reference(w, t) : Reference(w, -1);
        const Canonical seq(w, t);
        for (int z = 0; z < kOutputs; ++z) {
            auto& keep = alone[(size_t) t * kOutputs + z];
            keep.resize((size_t) kN[z]);
            for (int i = 0; i < kN[z]; ++i) {
                const float got = y[(size_t) z][(size_t) i];
                keep[(size_t) i] = bits(got);
                if (bits(got) != bits(seq.y[z][(size_t) i]) && ++not_sequence <= 3)
                    std::printf("lora_parity %s: row %d output %d[%d]: %a, the sequence gives %a\n", name, t, z, i, got, seq.y[z][(size_t) i]);
                const float y0 = w.y0[z][(size_t) t * kN[z] + i];
                if (std::isnan(y0)) {
                    if (bits(got) != bits(y0)) ++unwritten_bad;
                    continue;
                }
                if (!exact) continue;
                double ref = 0.0, mag = 0.0;
                ref_t.value(w, t, z, i, ref, mag);
                const double err = std::fabs((double) got - ref) / (mag > 0 ? mag : 1.0);
                const double bound = (64.0 + w.k / 512.0 + 64.0) * std::ldexp(1.0, -23);
                worst = std::max(worst, err);
                if (!(err <= bound))
                    expect(false, std::string(name) + ": row " + std::to_string(t) + " output " + std::to_string(z) + "[" +
                                      std::to_string(i) + "] " + std::to_string(got) + " against " + std::to_string(ref));
            }
        }
        for (int s = 0; s < L::kMixed; ++s) {
            const int id = w.mix[(size_t) t].who[s];
            const int used = id >= 0 ? w.ad[id].stack : 0;
            for (int j = 0; j < hr; ++j) {
                const uint32_t b = bits(h[(size_t) s * hr + j]);
                const bool pattern = (b & 0xFFC00000u) == 0xFFC00000u;
                if ((j < used) == pattern) ++h_bad;
                else if (j < used && b != bits(seq.h[s][(size_t) j])) ++h_not_sequence;
            }
        }
    }
    expect(not_sequence == 0, std::string(name) + ": " + std::to_string(not_sequence) + " values of rows alone differ from the "
                                  "sequence of operations the header writes");
    expect(h_not_sequence == 0, std::string(name) + ": " + std::to_string(h_not_sequence) + " values of h differ from the sequence");
    expect(unwritten_bad == 0, std::string(name) + ": " + std::to_string(unwritten_bad) + " values written where no adapter changes them");
    expect(h_bad == 0, std::string(name) + ": h written where it is not used, or not where it is: " + std::to_string(h_bad));

    // windows: random rows at random places, against each row alone
    long differ = 0, compared = 0;
    const auto compare = [&](const std::vector<int>& rows, const std::vector<std::vector<float>>& y) {
        for (size_t r = 0; r < rows.size(); ++r)
            for (int z = 0; z < kOutputs; ++z)
                for (int i = 0; i < kN[z]; ++i) {
                    ++compared;
                    differ += bits(y[(size_t) z][r * kN[z] + i]) != alone[(size_t) rows[r] * kOutputs + z][(size_t) i];
                }
    };
    for (int W : {2, 3, 8, 17, 64, 300, 600})
        for (int trial = 0; trial < (W >= 300 ? 2 : 6); ++trial) {
            std::vector<int> rows(kPool);
            for (int i = 0; i < kPool; ++i) rows[(size_t) i] = i;
            std::shuffle(rows.begin(), rows.end(), rng);
            rows.resize((size_t) W);
            compare(rows, run(w, D, S, rows));
        }
    expect(differ == 0, std::string(name) + ": " + std::to_string(differ) + " of " + std::to_string(compared) +
                            " values in windows differ from the row alone");

    // a prompt: the pool's first 200 inputs under the mix (and starting values) of the row with the most adapters, in one
    // window, then cut in three at random places
    long cut_differ = 0, cut_compared = 0;
    {
        int busiest = 0, most = -1;
        for (int t = 0; t < kPool; ++t) {
            int n = 0;
            for (int s = 0; s < L::kMixed; ++s) n += w.mix[(size_t) t].who[s] >= 0;
            if (n > most) { most = n; busiest = t; }
        }
        World p = w;
        for (int t = 0; t < kPool; ++t) p.mix[(size_t) t] = w.mix[(size_t) busiest];
        for (int z = 0; z < kOutputs; ++z)
            for (int t = 0; t < kPool; ++t)
                for (int i = 0; i < kN[z]; ++i) p.y0[z][(size_t) t * kN[z] + i] = w.y0[z][(size_t) busiest * kN[z] + i];
        std::vector<int> all(200);
        for (int i = 0; i < 200; ++i) all[(size_t) i] = i;
        const auto whole = run(p, D, S, all);
        std::uniform_int_distribution<int> cut(1, 199);
        for (int trial = 0; trial < 4; ++trial) {
            int a = cut(rng), b = cut(rng);
            if (a > b) std::swap(a, b);
            for (const auto& piece : {std::vector<int>{0, a}, std::vector<int>{a, b}, std::vector<int>{b, 200}}) {
                if (piece[0] == piece[1]) continue;
                std::vector<int> rows;
                for (int i = piece[0]; i < piece[1]; ++i) rows.push_back(i);
                const auto y = run(p, D, S, rows);
                for (size_t r = 0; r < rows.size(); ++r)
                    for (int z = 0; z < kOutputs; ++z)
                        for (int i = 0; i < kN[z]; ++i) {
                            ++cut_compared;
                            cut_differ += bits(y[(size_t) z][r * kN[z] + i]) != bits(whole[(size_t) z][(size_t) rows[r] * kN[z] + i]);
                        }
            }
        }
    }
    expect(cut_differ == 0, std::string(name) + ": " + std::to_string(cut_differ) + " of " + std::to_string(cut_compared) +
                                " values of a prompt differ once it is cut");

    // force 2 with B, against force 1 with 2B
    {
        World f2 = w, b2 = doubled(w);
        for (auto* v : {&f2, &b2})
            for (int t = 0; t < kPool; ++t)
                for (int s = 0; s < L::kMixed; ++s) v->mix[(size_t) t].scale[s] = v == &f2 ? 2.0f : 1.0f;
        Device D2 = upload(b2);
        std::vector<int> rows(64);
        for (int i = 0; i < 64; ++i) rows[(size_t) i] = i;
        const auto a = run(f2, D, S, rows), b = run(b2, D2, S, rows);
        long d = 0;
        for (int z = 0; z < kOutputs; ++z)
            for (size_t i = 0; i < a[(size_t) z].size(); ++i) d += bits(a[(size_t) z][i]) != bits(b[(size_t) z][i]);
        expect(d == 0, std::string(name) + ": force 2 with B and force 1 with 2B differ on " + std::to_string(d) + " values");
        release(D2);
    }
    std::printf("lora_parity %s: worst error %.3g of the magnitudes; %ld values compared across windows, %ld across cuts\n", name,
                worst, compared, cut_compared);
    release(D);
    cudaFree(S.x);
    cudaFree(S.mix);
    cudaFree(S.h);
    for (auto* y : S.y) cudaFree(y);
}

/// --bench: one adapter (rank `rank` on each of `outs` outputs of `n` values), `rows` rows, inputs of `k` values.
void bench(const char* what, int k, L::X form, int rank, int outs, int n, int rows) {
    const int padded = (rank + 7) / 8 * 8, stack = padded * outs;
    std::vector<uint16_t> a((size_t) stack * k, f16_from_f32(0.5f)), b((size_t) n * padded, f16_from_f32(0.25f));
    uint16_t* da = dev<uint16_t>(a.size());
    put(da, a);
    std::vector<uint16_t*> db((size_t) outs);
    L::Down d;
    L::Up u;
    d.n = u.n = 1;
    d.a[0] = da;
    d.rank[0] = stack;
    u.nout = outs;
    std::vector<float*> y((size_t) outs);
    for (int z = 0; z < outs; ++z) {
        db[(size_t) z] = dev<uint16_t>(b.size());
        put(db[(size_t) z], b);
        y[(size_t) z] = dev<float>((size_t) rows * n);
        cuda(cudaMemset(y[(size_t) z], 0, (size_t) rows * n * 4), "memset");
        u.out[z] = L::Out{};
        u.out[z].y = y[(size_t) z];
        u.out[z].ldy = n;
        u.out[z].n = n;
        u.out[z].b[0] = db[(size_t) z];
        u.out[z].rank[0] = padded;
        u.out[z].r0[0] = z * padded;
        u.out[z].unscale[0] = 1.0f / 1024.0f;
    }
    const size_t xb = form == L::X::F32 ? 4 : 2;
    void* x = dev<float>((size_t) rows * k);
    cuda(cudaMemset(x, 0, (size_t) rows * k * xb), "memset");
    std::vector<L::Mix> mix((size_t) rows);
    for (auto& m : mix) {
        m.who[0] = 0;
        m.who[1] = m.who[2] = m.who[3] = -1;
        m.scale[0] = 1.0f;
        m.scale[1] = m.scale[2] = m.scale[3] = 0.0f;
    }
    L::Mix* dm = dev<L::Mix>(mix.size());
    put(dm, mix);
    float* h = dev<float>((size_t) rows * L::kMixed * stack);
    cudaStream_t s;
    cuda(cudaStreamCreate(&s), "stream");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const auto time_it = [&](int which) {
        const int reps = rows >= 512 ? 40 : 400;
        for (int i = 0; i < 20; ++i) {
            if (which != 2) L::down(d, form, x, k, k, rows, dm, h, stack, s);
            if (which != 1) L::up(u, rows, dm, h, stack, s);
        }
        cudaEventRecord(e0, s);
        for (int i = 0; i < reps; ++i) {
            if (which != 2) L::down(d, form, x, k, k, rows, dm, h, stack, s);
            if (which != 1) L::up(u, rows, dm, h, stack, s);
        }
        cudaEventRecord(e1, s);
        cuda(cudaEventSynchronize(e1), "bench");
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        return 1000.0 * ms / reps;
    };
    const double both = time_it(0), down_us = time_it(1), up_us = time_it(2);
    const double bytes = (double) stack * k * 2 + (double) outs * n * padded * 2 + (double) rows * k * xb + 2.0 * outs * rows * n * 4;
    const double flops = 2.0 * rows * ((double) stack * k + (double) outs * n * padded);
    std::printf("lora_parity bench %-34s rows %5d: down %8.2f us, up %8.2f us, both %8.2f us = %7.1f GB/s, %6.2f TFLOP/s\n", what,
                rows, down_us, up_us, both, bytes / both / 1e3, flops / both / 1e6);
    cudaFree(da);
    for (auto* p : db) cudaFree(p);
    for (auto* p : y) cudaFree(p);
    cudaFree(x);
    cudaFree(dm);
    cudaFree(h);
    cudaStreamDestroy(s);
}

}  // namespace

int main(int argc, char** argv) {
    const bool want_bench = argc > 1 && std::string(argv[1]) == "--bench";
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        (void) cudaGetLastError();
        std::printf("lora_parity: no CUDA device, skipped\n");
        return 77;
    }
    std::mt19937 rng(20261215);
    struct { int k; L::X form; const char* name; } kCases[] = {
        {64, L::X::F32, "k 64 FP32"},      {520, L::X::BF16, "k 520 BF16"},  {520, L::X::F16, "k 520 FP16"},
        {2816, L::X::BF16, "k 2816 BF16"}, {2816, L::X::F32, "k 2816 FP32"}, {4096, L::X::F16, "k 4096 FP16"},
    };
    for (const auto& c : kCases) {
        const World w = make_world(c.k, c.form, rng);
        check_world(w, rng, c.name);
    }
    if (want_bench) {
        for (int rows : {1, 4, 16, 64})
            bench("Gemma 4 o, rank 8", 4096, L::X::BF16, 8, 1, 2816, rows);
        for (int rows : {1, 16})
            bench("Gemma 4 o of a full layer, rank 8", 8192, L::X::BF16, 8, 1, 2816, rows);
        for (int rows : {4, 16})
            bench("27B gate and up, rank 64", 5120, L::X::F32, 64, 2, 17408, rows);
        for (int rows : {4, 16})
            bench("27B down, rank 64", 17408, L::X::F32, 64, 1, 5120, rows);
        for (int rows : {512, 4096})
            bench("Gemma 4 o, rank 8, a prompt", 4096, L::X::F32, 8, 1, 2816, rows);
        bench("27B gate and up, rank 64, a prompt", 5120, L::X::F32, 64, 2, 17408, 512);
    }
    std::printf("lora_parity: %ld checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
