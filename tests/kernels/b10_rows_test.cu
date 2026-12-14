// tests/kernels/b10_rows_test.cu - (Lapilli) rows_to_b10 and rows_from_b10_mapped: rows of ordinary, huge, tiny, zero and lone
// values there and back through host memory, each value off by half its block's step at most (a step: the block's largest |value|
// / 511, up to the next BF16) and the block's largest within it too; a row's bytes the same whatever rows travel with it. Then
// both passes' times against the FP16 rows'. Exit 1 on a failure, 77 without a card.
#include "basalt/kernels/elementwise.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    int bad = 0;
    for (const int64_t W : {(int64_t) 2560, (int64_t) 2048, (int64_t) 256}) {
        const int64_t R = 3072;
        std::mt19937 rng((unsigned) W);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> v((size_t) (R * W));
        for (int64_t r = 0; r < R; ++r)
            for (int64_t b = 0; b < W / 32; ++b) {
                const int kind = (int) (rng() % 16);
                const float a = kind == 0 ? 0.0f : kind == 1 ? 1e30f : kind == 2 ? 1e-30f : std::ldexp(1.0f, (int) (rng() % 30) - 20);
                const int lone = kind == 3 ? (int) (rng() % 32) : -1;
                for (int i = 0; i < 32; ++i) v[(size_t) (r * W + b * 32 + i)] = lone >= 0 && i != lone ? 0.0f : a * nd(rng);
            }
        const size_t rb = k::b10_row_bytes(W);
        float *src, *dst;
        uint8_t *packed, *host;
        uint16_t* half;
        cudaMalloc(&src, v.size() * 4);
        cudaMalloc(&dst, v.size() * 4);
        cudaMalloc(&packed, rb * (size_t) R);
        cudaMalloc(&half, (size_t) (R * W) * 2 + (size_t) R * 4);
        cudaHostAlloc((void**) &host, std::max(rb * (size_t) R, (size_t) (R * W) * 2 + (size_t) R * 4), cudaHostAllocMapped);
        cudaMemcpy(src, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(dst, 0xFF, v.size() * 4);
        k::rows_to_b10(src, packed, R, W, nullptr);
        cudaMemcpy(host, packed, rb * (size_t) R, cudaMemcpyDeviceToHost);
        k::rows_from_b10_mapped(dst, host, R, W, nullptr, 16);
        std::vector<float> w(v.size());
        cudaMemcpy(w.data(), dst, w.size() * 4, cudaMemcpyDeviceToHost);
        size_t off = 0;
        double worst = 0, sum = 0, all = 0;
        for (size_t i = 0; i < v.size(); i += 32) {
            float m = 0;
            for (size_t j = i; j < i + 32; ++j) m = std::max(m, std::fabs(v[j]));
            const double step = (double) m / 511.0 * (1.0 + 1.0 / 128.0);
            for (size_t j = i; j < i + 32; ++j) {
                const double e = std::fabs((double) w[j] - (double) v[j]);
                off += !(e <= 0.5001 * step + 1e-40);
                if (m > 0) worst = std::max(worst, e / step);
                if (m > 0 && m < 1e6f && m > 1e-12f) { sum += e * e / ((double) m * m); all += (double) v[j] * v[j] / ((double) m * m); }
            }
        }
        // 100 rows alone: the same bytes
        std::vector<uint8_t> a(rb * 100), b(rb * 100);
        std::memcpy(a.data(), host + rb * 700, a.size());
        k::rows_to_b10(src + 700 * W, packed, 100, W, nullptr);
        cudaMemcpy(b.data(), packed, b.size(), cudaMemcpyDeviceToHost);
        const bool same = a == b;
        const auto ms = [&](auto f) {
            float best = 1e30f;
            for (int i = 0; i < 6; ++i) {
                cudaEvent_t x, y;
                cudaEventCreate(&x); cudaEventCreate(&y);
                cudaEventRecord(x);
                f();
                cudaEventRecord(y);
                cudaDeviceSynchronize();
                float t = 0;
                cudaEventElapsedTime(&t, x, y);
                best = std::min(best, t);
                cudaEventDestroy(x); cudaEventDestroy(y);
            }
            return best;
        };
        float* const sc = (float*) (half + (size_t) (R * W));
        const float p10 = ms([&] { k::rows_to_b10(src, packed, R, W, nullptr); }), p16 = ms([&] { k::rows_to_f16_scaled(src, half, sc, R, W, nullptr); });
        const float u10 = ms([&] { k::rows_from_b10_mapped(dst, host, R, W, nullptr, 0); }), u16 = ms([&] { k::rows_from_f16_scaled_mapped(dst, host, (const float*) (host + (size_t) (R * W) * 2), R, W, nullptr, 0); });
        std::printf("width %lld: %zu values off by more than half a step (worst %.4f of a step, %.2e of the values on average), a row alone %s; packed in %.3f ms "
                    "(FP16 rows %.3f), read back in %.3f ms (%.3f)\n", (long long) W, off, worst, std::sqrt(sum / std::max(all, 1e-300)), same ? "the same" : "DIFFERS",
                    p10, p16, u10, u16);
        if (off || !same) bad = 1;
        cudaFree(src); cudaFree(dst); cudaFree(packed); cudaFree(half); cudaFreeHost(host);
    }
    std::printf("b10_rows_test: %s\n", bad ? "FAILS" : "OK");
    return bad;
}
