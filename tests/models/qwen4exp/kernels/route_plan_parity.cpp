// tests/models/qwen4exp/kernels/route_plan_parity.cpp - native_router_plan against native_router_multi + resident_plan.
//
//     build/route_plan_parity [--bench]
//
// Random logits for windows of 1..kVerifyMaxT tokens (at most kRoutePlanMax entries) at 256 experts top 8 and 512 top 10, every expert resident in a
// random slot (and one window in five with an expert missing): the ids, the weights, the plan and the error word must
// equal the two-launch path's bit for bit, and (Lapilli) the routed counts each entry's expert once.  --bench: the time of a
// window's plan by its tokens, in one warp, by lookups and by scans (BASALT_PLAN_WAY), with and without the counts.
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/platform/process.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::kernels;

namespace {
void set_env(const char* name, const char* value) { basalt::platform::set_env(name, value); }   // behind src/platform

int bench() {
    constexpr int REPS = 200;
    constexpr size_t BUSY = (size_t) 2 << 30;
    const long long capx = (long long) kVerifyMaxT * 10;
    std::mt19937 rng(7);
    cudaStream_t s;
    cudaStreamCreate(&s);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float *l, *w;
    int32_t *ids, *plan, *res;
    uint32_t *tally, *err;
    uint8_t* busy;
    if (cudaMalloc(&busy, BUSY) != cudaSuccess) return 1;
    cudaMalloc(&l, kVerifyMaxT * 512 * 4);
    cudaMalloc(&w, kVerifyMaxT * 10 * 4);
    cudaMalloc(&ids, kVerifyMaxT * 10 * 4);
    cudaMalloc(&plan, (size_t) (4 * capx + 8 * capx + 64) * 4);
    cudaMalloc(&res, 512 * 4);
    cudaMalloc(&tally, 512 * 4);
    cudaMalloc(&err, 4);
    std::vector<int32_t> slots(512);
    std::iota(slots.begin(), slots.end(), 0);
    cudaMemcpy(res, slots.data(), 512 * 4, cudaMemcpyHostToDevice);
    for (const auto& [ne, k] : {std::pair<int, int>{256, 8}, std::pair<int, int>{512, 10}}) {
        std::printf("%d experts, top %d: us a plan in one warp, by lookups, by scans, then each with the routed counts\n", ne, k);
        for (int nt : {1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 96}) {
            if (nt * k > kRoutePlanMax) break;
            std::vector<float> lg((size_t) nt * ne);
            std::normal_distribution<float> nrm(0.0f, 2.0f);
            for (auto& x : lg) x = nrm(rng);
            cudaMemcpy(l, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice);
            double us[6] = {1e9, 1e9, 1e9, 1e9, 1e9, 1e9};
            for (int pass = 0; pass < 5; ++pass)
                for (int v = 0; v < 6; ++v) {
                    set_env("BASALT_PLAN_WAY", v % 3 == 0 ? "0" : v % 3 == 1 ? "1" : "2");
                    ResidentPlanArgs a;
                    a.res = res; a.n_expert = ne; a.cache_base = (const uint8_t*) (uintptr_t) 0x10000000ull; a.blob = 4096; a.plan = plan;
                    a.capx = capx; a.plan_err = err; a.tally = v >= 3 ? tally : nullptr;
                    cudaMemsetAsync(busy, 0, BUSY, s);   // the launches queue up behind it: no gap between two of them
                    cudaEventRecord(e0, s);
                    for (int i = 0; i < REPS; ++i) native_router_plan(l, ids, w, nt, ne, k, true, a, s);
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0.0f;
                    cudaEventElapsedTime(&ms, e0, e1);
                    us[v] = std::min(us[v], (double) ms * 1000.0 / REPS);
                }
            std::printf("  %3d tokens  %6.2f  %6.2f  %6.2f   %6.2f  %6.2f  %6.2f\n", nt, us[0], us[1], us[2], us[3], us[4], us[5]);
        }
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_plan_parity: no CUDA device, skipped\n");
        return 77;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench") return bench();
    constexpr int MAXT = kVerifyMaxT, MAXE = 512, MAXK = 10;
    const long long capx = (long long) MAXT * MAXK;
    const size_t plan_words = (size_t) (((4 + (capx + 1) + 2 * capx) + 1) & ~1ll) + 4 * capx + 8;
    std::mt19937 rng(20261204);
    cudaStream_t s;
    cudaStreamCreate(&s);
    float *d_l, *d_w0, *d_w1;
    int32_t *d_i0, *d_i1, *d_p0, *d_p1, *d_res;
    uint32_t *d_e0, *d_e1, *d_n;
    cudaMalloc(&d_l, MAXT * MAXE * 4);
    cudaMalloc(&d_w0, MAXT * MAXK * 4);
    cudaMalloc(&d_w1, MAXT * MAXK * 4);
    cudaMalloc(&d_i0, MAXT * MAXK * 4);
    cudaMalloc(&d_i1, MAXT * MAXK * 4);
    cudaMalloc(&d_p0, plan_words * 4);
    cudaMalloc(&d_p1, plan_words * 4);
    cudaMalloc(&d_res, MAXE * 4);
    cudaMalloc(&d_e0, 4);
    cudaMalloc(&d_e1, 4);
    cudaMalloc(&d_n, MAXE * 4);
    const uint8_t* base = (const uint8_t*) (uintptr_t) 0x10000000ull;
    long bad = 0, windows = 0;
    for (int it = 0; it < 2000; ++it) {
        const bool big = it % 2 == 1;
        const int NE = big ? 512 : 256, K = big ? 10 : 8;
        // the router's plan is one block's: a window of n_tok rows carries n_tok * K entries, at most kRoutePlanMax, so the
        // widest window at K = 10 is shorter than at K = 8
        const int nt = 1 + (int) (rng() % std::min(MAXT, kRoutePlanMax / K));
        std::vector<float> lg((size_t) nt * NE);
        std::normal_distribution<float> nrm(0.0f, 2.0f);
        for (auto& x : lg) x = nrm(rng);
        std::vector<int32_t> res(NE);
        std::iota(res.begin(), res.end(), 0);
        std::shuffle(res.begin(), res.end(), rng);
        if (it % 5 == 0) res[rng() % NE] = -1;
        cudaMemcpy(d_l, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_p0, 0x5a, plan_words * 4);
        cudaMemset(d_p1, 0x5a, plan_words * 4);
        cudaMemset(d_e0, 0, 4);
        cudaMemset(d_e1, 0, 4);
        native_router_multi(d_l, d_i0, d_w0, nt, NE, K, s, true);
        resident_plan(d_i0, nt * K, K, d_res, NE, base, nullptr, 4096, d_p0, capx, nullptr, 0, s, d_e0);
        ResidentPlanArgs pa;
        pa.res = d_res; pa.n_expert = NE; pa.cache_base = base; pa.blob = 4096; pa.plan = d_p1; pa.capx = capx;
        pa.plan_err = d_e1;
        pa.tally = d_n;
        cudaMemset(d_n, 0, MAXE * 4);
        set_env("BASALT_PLAN_WAY", it % 6 < 2 ? "0" : it % 6 < 4 ? "1" : "2");   // (Lapilli) the three ways
        set_env("BASALT_ROUTE_V1", it % 16 < 2 ? "1" : "0");                    // and upstream's own kernels
        native_router_plan(d_l, d_i1, d_w1, nt, NE, K, true, pa, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("route_plan_parity: CUDA error\n"); return 1; }
        std::vector<int32_t> i0(nt * K), i1(nt * K), p0(plan_words), p1(plan_words);
        std::vector<float> w0(nt * K), w1(nt * K);
        uint32_t e0 = 0, e1 = 0;
        cudaMemcpy(i0.data(), d_i0, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(i1.data(), d_i1, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w0.data(), d_w0, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w1.data(), d_w1, nt * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(p0.data(), d_p0, plan_words * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(p1.data(), d_p1, plan_words * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&e0, d_e0, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&e1, d_e1, 4, cudaMemcpyDeviceToHost);
        ++windows;
        std::vector<uint32_t> counted(MAXE), want(MAXE, 0u);
        cudaMemcpy(counted.data(), d_n, MAXE * 4, cudaMemcpyDeviceToHost);
        bool whole = true;
        for (int32_t e : i0) whole = whole && res[(size_t) e] >= 0;
        for (int32_t e : i0) want[(size_t) e] += whole ? 1u : 0u;
        bad += (whole && counted != want) || i0 != i1 || std::memcmp(w0.data(), w1.data(), w0.size() * 4) != 0 || p0 != p1 || e0 != e1;
    }
    std::printf("route_plan_parity: %ld windows, %ld mismatches\n", windows, bad);
    return bad == 0 ? 0 : 1;
}
