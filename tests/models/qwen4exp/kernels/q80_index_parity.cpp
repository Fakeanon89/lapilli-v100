// tests/models/qwen4exp/kernels/q80_index_parity.cpp - (Lapilli, V100) the draft head's pick through the index of a Q8_0 head kept in
// bit planes (q80_index.hpp) against the same index over the ggml rows (kernels/head_index.hpp, whose search dense_head_index_parity
// checks against the host's): the same token, its probability that pick's, a second pick the same two values; then their times.  Heads of
// 2,560 and 2,048 columns.
//   q80_index_parity [rows to search]
// Exit 1 on a difference, 77 without a GPU.
#include "basalt/kernels/dense_mmvq.hpp"
#include "basalt/kernels/head_index_build.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/q80_index.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {
template<class T> T* device(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) { std::printf("no room\n"); std::exit(1); }
    return (T*) p;
}
int width(const int H, const int64_t nq) {
    const int kBlocks = H / 32;
    const size_t rb = (size_t) kBlocks * 34;
    const int64_t V = 65536;
    std::printf("-- a head of %lld x %d\n", (long long) V, H);
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.0f, 1.0f);
    const int nc = 1024;
    std::vector<float> centre((size_t) nc * H), row((size_t) H), q;
    for (float& x : centre) x = g(rng);
    std::vector<uint8_t> head((size_t) V * rb);
    std::vector<int64_t> from((size_t) nq);
    for (int64_t& r : from) r = (int64_t) (rng() % (uint64_t) V);
    q.resize((size_t) (nq * H));
    for (int64_t r = 0; r < V; ++r) {
        const float* c = centre.data() + (size_t) (rng() % nc) * H;
        const float len = 0.5f + 0.5f * (float) (rng() % 1000) / 1000.0f;
        for (int j = 0; j < H; ++j) row[(size_t) j] = len * 0.02f * (c[j] + 0.7f * g(rng));
        for (int b = 0; b < kBlocks; ++b) {
            float a = 0.0f;
            for (int j = 0; j < 32; ++j) a = std::max(a, std::fabs(row[(size_t) (b * 32 + j)]));
            const float d = a / 127.0f;
            uint8_t* p = head.data() + (size_t) r * rb + (size_t) b * 34;
            const __half h = __float2half(d);
            std::memcpy(p, &h, 2);
            for (int j = 0; j < 32; ++j)
                ((int8_t*) p)[2 + j] = (int8_t) std::max(-127.0f, std::min(127.0f, std::nearbyint(d > 0 ? row[(size_t) (b * 32 + j)] / d : 0.0f)));
        }
        for (int64_t i = 0; i < nq; ++i)
            if (from[(size_t) i] == r)
                for (int j = 0; j < H; ++j) q[(size_t) (i * H + j)] = 40.0f * row[(size_t) j] + 0.5f * g(rng);
    }
    if (!k::head_index_fits(V, H) || !k::q80p_supported(H, 1)) { std::printf("no index for %lld x %d\n", (long long) V, H); return 1; }
    uint8_t* blocks = device<uint8_t>(head.size());
    uint8_t* planes = device<uint8_t>(head.size());
    cudaMemcpy(blocks, head.data(), head.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(planes, head.data(), head.size(), cudaMemcpyHostToDevice);
    k::q80p_pack(planes, H, V, nullptr);
    uint8_t* mem = device<uint8_t>(k::head_index_bytes(V, H));
    k::HeadIndex ix;
    std::string why;
    if (!k::build_head_index(blocks, V, H, mem, ix, why)) { std::printf("BUILD FAILED: %s\n", why.c_str()); return 1; }
    k::HeadIndex ip = ix;   // the same index over the rows in planes, with its own scratch
    ip.head = planes;
    uint8_t* own = device<uint8_t>((size_t) ix.blocks * 16 + 256);
    cudaMemset(own, 0, (size_t) ix.blocks * 16 + 256);
    ip.part = (float*) own;
    ip.ticket = (uint32_t*) (own + (size_t) ix.blocks * 16);

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    float* x = device<float>((size_t) H);
    uint8_t* xd = device<uint8_t>(k::dense_q8_bytes(H, 1));
    uint8_t* x8 = device<uint8_t>(k::native_q8_1_bytes(H, 1));
    float* out = device<float>(4);
    int* id = device<int>(2);
    float* prob = device<float>(2);
    int differ = 0, hit = 0;
    for (int64_t i = 0; i < nq; ++i) {
        cudaMemcpy(x, q.data() + (size_t) (i * H), (size_t) H * 4, cudaMemcpyHostToDevice);
        k::dense_quantize_q8(x, 1, H, xd, st);
        k::native_quantize_q8_1(x, x8, H, 1, st);
        k::head_index_pick(ix, xd, out, nullptr, st);
        k::q80_index_pick(ip, x8, id, prob, st);
        k::q80_index_pick(ip, x8, id + 1, prob + 1, st);
        cudaStreamSynchronize(st);
        float o[4], pr[2];
        int got[2], want = 0;
        cudaMemcpy(o, out, sizeof o, cudaMemcpyDeviceToHost);
        cudaMemcpy(got, id, sizeof got, cudaMemcpyDeviceToHost);
        cudaMemcpy(pr, prob, sizeof pr, cudaMemcpyDeviceToHost);
        std::memcpy(&want, o + 2, 4);
        const float p = std::exp(o[0]);
        const bool same = got[0] == want && got[1] == want && pr[0] == pr[1] && std::fabs(pr[0] - p) <= 2e-5f * std::max(p, 1e-3f);
        if (!same && ++differ <= 5)
            std::printf("row %lld: planes %d %d (%.6f %.6f), blocks %d (%.6f)\n", (long long) i, got[0], got[1], pr[0], pr[1], want, p);
        hit += want == (int) from[(size_t) i];
    }
    std::printf("%lld rows searched in %d blocks of tiles: %s (the row the query was made from %.1f %% of the time)\n", (long long) nq, ix.blocks,
                differ ? "DIFFERENT" : "the same picks over both layouts", 100.0 * hit / (double) nq);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms = 0, ms2 = 0;
    cudaEventRecord(e0, st);
    for (int i = 0; i < 500; ++i) k::q80_index_pick(ip, x8, id, prob, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventRecord(e0, st);
    for (int i = 0; i < 500; ++i) k::head_index_pick(ix, xd, out, nullptr, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms2, e0, e1);
    std::printf("a pick: %.1f us over the planes, %.1f us over the blocks\n", 2.0 * ms, 2.0 * ms2);
    const cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { std::printf("CUDA error: %s\n", cudaGetErrorString(err)); return 1; }
    std::printf("%s\n", differ ? "FAIL" : "PASS");
    return differ ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) { std::printf("no GPU\n"); return 77; }
    const int64_t asked = argc > 1 ? std::atoll(argv[1]) : 0, nq = asked > 0 ? asked : 256;
    const int a = width(2560, nq), b = width(2048, nq);
    return a != 0 || b != 0 ? 1 : 0;
}
