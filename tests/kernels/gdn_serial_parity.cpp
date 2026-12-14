// tests/kernels/gdn_serial_parity.cpp - (Lapilli, V100) the prompt's token-by-token recurrence with a batch's loads ahead of it
// against the one that loads first: the state and the output rows bitwise, 48 and 32 value heads, FP32 rows, any T; and their
// times.  And the recurrence by blocks of sixteen tokens on the V100's tensor cores (gdn_prompt_v70.cu) against it: the relative
// error of the output and of the state (tests/.../gdn_chunk_parity.cu holds it to a double-precision one).  Exit 77 without a GPU
// or on a card that runs the recurrence by chunks of its own, 1 on a difference.
#include "basalt/kernels/gdn_prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
template<typename T>
T* up(const std::vector<T>& h) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, h.size() * sizeof(T)), "cudaMalloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
    return p;
}
std::vector<float> down(const float* p, size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), p, n * 4, cudaMemcpyDeviceToHost), "copy");
    return h;
}
}  // namespace

int main() {
    int devices = 0, major = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), "attribute");
    if (major >= 8) {
        std::printf("a card that runs the recurrence by chunks: skipped\n");
        return 77;
    }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> un(0.f, 1.f);
    int fails = 0;
    constexpr int S = 128, HK = 16, Tmax = 4096;
    for (const int HV : {48, 32}) {
        const int C = 2 * HK * S + HV * S;
        std::vector<float> h((size_t) Tmax * C), gate((size_t) Tmax * HV), beta(gate.size()), z((size_t) Tmax * HV * S), gamma((size_t) HV * S);
        for (auto& v : h) v = nd(rng);
        for (auto& v : gate) v = -0.02f - 0.5f * un(rng);
        for (auto& v : beta) v = un(rng);
        for (auto& v : z) v = nd(rng);
        for (auto& v : gamma) v = 1.0f;
        std::vector<float> st0((size_t) S * HV * S);
        for (auto& v : st0) v = 0.1f * nd(rng);
        float *dh = up(h), *dg = up(gate), *db = up(beta), *dz = up(z), *dm = up(gamma);
        float *y = nullptr, *yn = nullptr;
        void* work = nullptr;
        ck(cudaMalloc((void**) &y, (size_t) Tmax * HV * S * 4), "cudaMalloc");
        ck(cudaMalloc((void**) &yn, (size_t) Tmax * HV * S * 4), "cudaMalloc");
        ck(cudaMalloc(&work, k::gdn_work_bytes(Tmax, HV)), "cudaMalloc");
        for (const int T : {1, 2, 5, 15, 16, 17, 33, 300, 4096}) {
            std::vector<float> ys[3], ss[3];
            double ms[3] = {0, 0, 0};
            for (const int mode : {1, 0, 2}) {   // 2: by blocks
                k::gdn_serial_mode(mode == 2 ? -1 : mode);
                float* st = up(st0);
                ck(cudaMemset(y, 0xFF, (size_t) Tmax * HV * S * 4), "memset");
                k::gdn_recurrence(st, dh, dg, db, dz, dm, 1e-6f, work, y, nullptr, T, nullptr, k::GdnGate::Silu, yn, nullptr, nullptr, HV);
                ck(cudaDeviceSynchronize(), "sync");
                ys[mode] = down(y, (size_t) T * HV * S);
                ss[mode] = down(st, st0.size());
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                cudaEventRecord(e0);
                for (int i = 0; i < 3; ++i) k::gdn_recurrence(st, dh, dg, db, dz, dm, 1e-6f, work, y, nullptr, T, nullptr, k::GdnGate::Silu, nullptr, nullptr, nullptr, HV);
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float t = 0;
                cudaEventElapsedTime(&t, e0, e1);
                ms[mode] = t / 3;
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
                cudaFree(st);
            }
            k::gdn_serial_mode(0);
            const bool same = std::memcmp(ys[0].data(), ys[1].data(), ys[0].size() * 4) == 0 && std::memcmp(ss[0].data(), ss[1].data(), ss[0].size() * 4) == 0;
            const auto far = [](const std::vector<float>& a, const std::vector<float>& r, double& worst) {   // relative RMS, and the worst over the largest
                double d2 = 0, r2 = 0, dm = 0, rm = 0;
                for (size_t i = 0; i < r.size(); ++i) {
                    const double d = (double) a[i] - r[i];
                    d2 += d * d; r2 += (double) r[i] * r[i];
                    dm = std::max(dm, std::fabs(d)); rm = std::max(rm, std::fabs((double) r[i]));
                }
                worst = dm / rm;
                return std::sqrt(d2 / r2);
            };
            double wy = 0, ws = 0;
            const double ey = far(ys[2], ys[0], wy), es = far(ss[2], ss[0], ws);
            const bool near = ey < 1e-3 && es < 1e-3 && wy < 3e-3 && ws < 3e-3;   // (a NaN is not)
            fails += !near;
            std::printf("%d value heads, %4d tokens: by blocks %8.1f us, output off by %.1e (worst %.1e), state %.1e (%.1e)%s\n", HV, T, 1e3 * ms[2], ey, wy, es,
                        ws, near ? "" : "  TOO FAR");
            std::printf("%d value heads, %4d tokens: %s ; %8.1f us, with the loads ahead %8.1f\n", HV, T, same ? "bitwise" : "DIFFER", 1e3 * ms[1], 1e3 * ms[0]);
            fails += !same;
        }
        cudaFree(dh); cudaFree(dg); cudaFree(db); cudaFree(dz); cudaFree(dm); cudaFree(y); cudaFree(yn); cudaFree(work);
    }
    std::printf(fails ? "FAIL\n" : "PASS\n");
    return fails ? 1 : 0;
}
