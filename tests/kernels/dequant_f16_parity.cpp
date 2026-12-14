// tests/kernels/dequant_f16_parity.cpp - the device dequantizers' FP16 output on random blocks of the dense weight
// types: bitwise against the FP32 path rounded to half, against the artifact's CPU dequantizers, and a microbench
// line (us per call, GB/s over the bytes read and written).
//
// (Lapilli) Q8_0 once more, for the V100's conversion by aligned words: every kind of scale (signed, zero, subnormal, results that
// overflow, infinity), slices that start at any row of rows with an odd number of blocks, blocks and outputs at other alignments.
//
//     dequant_f16_parity [rows cols iters]
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/dequant_bf16.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Ty {
    int type, be, bb;
    const char* name;
    void (*cpu)(const uint8_t*, float*);
};

void cpu_q8_0(const uint8_t* b, float* o) { basalt::dequantize_q8_0(b, o); }
void cpu_iq4_xs(const uint8_t* b, float* o) { basalt::dequantize_iq4_xs(b, o); }
void cpu_q5_k(const uint8_t* b, float* o) { basalt::dequantize_q5_K(b, o); }
void cpu_q6_k(const uint8_t* b, float* o) { basalt::dequantize_q6_K(b, o); }

bool nan16(uint16_t h) { return (h & 0x7FFF) > 0x7C00; }

// The FP16 values of slices of a Q8_0 matrix against the FP32 ones rounded to half, NaN for NaN; returns the failures.
int q8_0_slices() {
    const int64_t rows = 61;
    int fails = 0;
    std::mt19937 rng(23);
    for (const int64_t cols : {32, 96, 2560, 2592}) {
        const int64_t row_bytes = cols / 32 * 34, n = rows * cols;
        std::vector<uint8_t> blk((size_t) (rows * row_bytes));
        for (auto& x : blk) x = (uint8_t) rng();
        const float scales[] = {0.0f, -0.0f, 5.9604645e-8f, 1.8e-7f, -3.1e-5f, 6.1e-5f, 0.0123f, -0.4f, 511.9f, 600.0f, -65504.0f, INFINITY};
        for (int64_t b = 0; b < rows * cols / 32; ++b)
            if (b % 5 != 4) {   // one block in five keeps its random scale
                const __half h = __float2half(scales[rng() % 12]);
                std::memcpy(blk.data() + (size_t) b * 34, &h, 2);
            }
        uint8_t* d_b = nullptr;
        uint16_t* d_h = nullptr;
        float* d_f = nullptr;
        cudaMalloc(&d_b, blk.size() + 16);
        cudaMalloc(&d_h, (size_t) n * 2 + 32);
        cudaMalloc(&d_f, (size_t) n * 4);
        std::vector<uint16_t> h((size_t) n + 8);
        std::vector<float> f((size_t) n);
        for (const int at : {0, 8, 4, 2, 1}) {           // where the blocks start: only a multiple of 8 takes the words
            cudaMemcpy(d_b + at, blk.data(), blk.size(), cudaMemcpyHostToDevice);
            for (const int out : {0, 8, 1}) {            // and the output, in values
                const int64_t r0 = at + out == 0 ? 0 : 1 + (int64_t) (rng() % (rows - 2)), nr = at + out == 0 ? rows : 1 + (int64_t) (rng() % (rows - r0));
                cudaMemset(d_h, 0xAB, (size_t) n * 2 + 32);
                basalt::kernels::dequant_f16(8, d_b + at, r0, nr, cols, d_h + out, nullptr);
                basalt::kernels::dequant_f32(8, d_b + at, r0, nr, cols, d_f, nullptr);
                cudaMemcpy(h.data(), d_h + out, (size_t) (nr * cols + 4) * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(f.data(), d_f, (size_t) (nr * cols) * 4, cudaMemcpyDeviceToHost);
                int64_t bad = 0;
                for (int64_t i = 0; i < nr * cols; ++i) {
                    const uint16_t want = __half_as_ushort(__float2half_rn(f[(size_t) i])), got = h[(size_t) i];
                    bad += nan16(want) ? !nan16(got) : got != want;
                }
                for (int64_t i = nr * cols; i < nr * cols + 4; ++i) bad += h[(size_t) i] != 0xABAB;   // nothing past the slice
                if (bad != 0) {
                    ++fails;
                    std::printf("Q8_0    rows %lld + %lld of %lld, blocks at %d, output at %d: %lld values off (FAIL)\n", (long long) r0, (long long) nr,
                                (long long) cols, at, out, (long long) bad);
                }
            }
        }
        cudaFree(d_b); cudaFree(d_h); cudaFree(d_f);
    }
    std::printf("Q8_0    every kind of scale, slices and alignments: %s\n", fails ? "FAIL" : "ok");
    return fails;
}

}  // namespace

int main(int argc, char** argv) {
    const int64_t rows = argc > 1 ? std::atoll(argv[1]) : 10240, cols = argc > 2 ? std::atoll(argv[2]) : 2560;
    const int iters = argc > 3 ? std::atoi(argv[3]) : 50;
    const Ty tys[] = {{23, 256, 136, "IQ4_XS", cpu_iq4_xs}, {8, 32, 34, "Q8_0", cpu_q8_0},
                      {13, 256, 176, "Q5_K", cpu_q5_k}, {14, 256, 210, "Q6_K", cpu_q6_k}};
    int fails = q8_0_slices();
    std::mt19937 rng(7);
    for (const Ty& t : tys) {
        const int64_t row_bytes = cols / t.be * t.bb, n = rows * cols;
        std::vector<uint8_t> blk((size_t) (rows * row_bytes));
        for (auto& x : blk) x = (uint8_t) rng();
        // a normal scale in every block (random bytes make NaN/inf scales that the comparison cannot order)
        for (int64_t b = 0; b < rows * cols / t.be; ++b) {
            uint8_t* p = blk.data() + (size_t) b * t.bb;
            const int off = (t.type == 14) ? 208 : 0;
            const __half h = __float2half(0.001f + (float) (rng() % 1000) * 1e-4f);
            std::memcpy(p + off, &h, 2);
            if (t.type == 12 || t.type == 13) { const __half m = __float2half(0.01f); std::memcpy(p + 2, &m, 2); }
        }
        uint8_t* d_b = nullptr;
        uint16_t *d_h = nullptr, *d_h2 = nullptr;
        float* d_f = nullptr;
        cudaMalloc(&d_b, blk.size());
        cudaMalloc(&d_h, (size_t) n * 2 + 16);
        cudaMalloc(&d_h2, (size_t) n * 2 + 16);
        cudaMalloc(&d_f, (size_t) n * 4);
        cudaMemcpy(d_b, blk.data(), blk.size(), cudaMemcpyHostToDevice);
        basalt::kernels::dequant_f16(t.type, d_b, 0, rows, cols, d_h, nullptr);
        basalt::kernels::dequant_f32(t.type, d_b, 0, rows, cols, d_f, nullptr);
        // the same output through the unaligned (scalar-store) instance
        basalt::kernels::dequant_f16(t.type, d_b, 0, rows, cols, d_h2 + 1, nullptr);
        std::vector<uint16_t> h((size_t) n), h2((size_t) n);
        std::vector<float> f((size_t) n);
        cudaMemcpy(h.data(), d_h, (size_t) n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(h2.data(), d_h2 + 1, (size_t) n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(f.data(), d_f, (size_t) n * 4, cudaMemcpyDeviceToHost);
        int64_t bad_f32 = 0, bad_scalar = 0, bad_cpu = 0;
        std::vector<float> ref(t.be);
        for (int64_t i = 0; i < n; ++i) {
            if (__half_as_ushort(__float2half_rn(f[(size_t) i])) != h[(size_t) i]) ++bad_f32;
            if (h[(size_t) i] != h2[(size_t) i]) ++bad_scalar;
        }
        const int64_t check_rows = std::min<int64_t>(rows, 64);
        for (int64_t r = 0; r < check_rows; ++r)
            for (int64_t b = 0; b < cols / t.be; ++b) {
                t.cpu(blk.data() + (size_t) (r * row_bytes + b * t.bb), ref.data());
                for (int k = 0; k < t.be; ++k) {
                    const float v = ref[(size_t) k];
                    const __half hv = __ushort_as_half(h[(size_t) (r * cols + b * t.be + k)]);
                    const double e = std::fabs((double) __half2float(hv) - v);
                    if (e > 1e-3 * std::fabs((double) v) + 1e-6) ++bad_cpu;
                }
            }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int i = 0; i < 5; ++i) basalt::kernels::dequant_f16(t.type, d_b, 0, rows, cols, d_h, nullptr);
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) basalt::kernels::dequant_f16(t.type, d_b, 0, rows, cols, d_h, nullptr);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        const double us = 1000.0 * ms / iters, gb = ((double) blk.size() + (double) n * 2) / (us * 1e3);
        const bool ok = bad_f32 == 0 && bad_scalar == 0 && bad_cpu == 0;
        if (!ok) ++fails;
        std::printf("%-7s %lld x %lld: vs f32 path %lld off, vs scalar-store %lld off, vs CPU %lld off (%s); %.1f us, %.0f GB/s\n",
                    t.name, (long long) rows, (long long) cols, (long long) bad_f32, (long long) bad_scalar,
                    (long long) bad_cpu, ok ? "ok" : "FAIL", us, gb);
        cudaFree(d_b); cudaFree(d_h); cudaFree(d_h2); cudaFree(d_f);
    }
    std::printf("dequant_f16_parity: %s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
