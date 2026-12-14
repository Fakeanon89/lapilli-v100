// tests/models/qwen4exp/prefill/gr_write_norm_test.cu - (Lapilli, V100) the hyper-connection's write and next norm with the FP16
// image of the normalized rows, in one wide pass, against the BF16 pass followed by its conversion: the same bits in the streams,
// in the rows' scales and in the images, for ordinary rows and for values past either end of fp16. Then both times.
// Exit 1 on a difference, 77 without a V100.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    int major = 0, minor = 0, n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
    if (major != 7 || minor >= 5) return 77;
    constexpr int64_t N = 2560, HC = 4, D = N * HC;   // the shape the process starts with
    const int64_t T = argc > 1 ? std::atoll(argv[1]) : 1500;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> R((size_t) (T * D)), bo((size_t) (T * N)), inj((size_t) (T * HC)), w((size_t) D);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t c = 0; c < HC; ++c) {
            const float a = std::ldexp(1.0f, (int) (rng() % 24) - 12);
            for (int64_t d = 0; d < N; ++d) R[(size_t) ((t * HC + c) * N + d)] = a * nd(rng);
        }
    for (float& v : bo) v = 0.3f * nd(rng);
    for (float& v : inj) v = 3.0f * nd(rng);
    for (size_t i = 0; i < w.size(); ++i) w[i] = i % 11 == 0 ? 1e-6f * nd(rng) : i % 13 == 0 ? 6e4f * nd(rng) : nd(rng);
    float *dR, *dbo, *dinj, *dw, *drs;
    uint16_t* dx;
    cudaMalloc(&dR, R.size() * 4); cudaMalloc(&dbo, bo.size() * 4); cudaMalloc(&dinj, inj.size() * 4);
    cudaMalloc(&dw, w.size() * 4); cudaMalloc(&drs, inj.size() * 4); cudaMalloc(&dx, R.size() * 2);
    cudaMemcpy(dbo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    std::vector<float> r[2], rs[2];
    std::vector<uint16_t> x[2];
    float ms[2] = {1e30f, 1e30f};
    for (int rep = 0; rep < 8; ++rep)
        for (int f = 0; f < 2; ++f) {
            cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
            cudaEvent_t a, b;
            cudaEventCreate(&a); cudaEventCreate(&b);
            cudaEventRecord(a);
            basalt::prefill::gr_write_norm_rs(dR, dbo, dinj, HC, dw, 1e-6f, drs, dx, T, nullptr, nullptr, f == 1);
            cudaEventRecord(b);
            if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("the kernel failed\n"); return 1; }
            float t = 0;
            cudaEventElapsedTime(&t, a, b);
            ms[f] = std::min(ms[f], t);
            cudaEventDestroy(a); cudaEventDestroy(b);
            if (rep > 0) continue;
            r[f].resize(R.size()); rs[f].resize(inj.size()); x[f].resize(R.size());
            cudaMemcpy(r[f].data(), dR, R.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(rs[f].data(), drs, inj.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(x[f].data(), dx, R.size() * 2, cudaMemcpyDeviceToHost);
        }
    size_t dr = 0, ds = 0, di = 0, big = 0, small = 0;
    for (size_t i = 0; i < R.size(); ++i) {
        dr += std::memcmp(&r[0][i], &r[1][i], 4) != 0;
        const uint16_t want = basalt::kernels::f16_from_bf16(x[0][i]);
        di += want != x[1][i];
        big += (want & 0x7FFF) == 0x7BFF;
        small += (want & 0x7C00) == 0;
    }
    for (size_t i = 0; i < inj.size(); ++i) ds += std::memcmp(&rs[0][i], &rs[1][i], 4) != 0;
    const bool bad = dr || ds || di || big == 0 || small == 0;
    std::printf("gr_write_norm: %lld tokens, %zu streams' values, %zu scales, %zu images differ (%zu images at the end of fp16, %zu below its normal numbers); "
                "BF16 pass %.2f ms, FP16 pass %.2f ms: %s\n", (long long) T, dr, ds, di, big, small, ms[0], ms[1], bad ? "FAILS" : "OK");
    return bad ? 1 : 0;
}
