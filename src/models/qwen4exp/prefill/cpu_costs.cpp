// src/models/qwen4exp/prefill/cpu_costs.cpp - (Lapilli) what an expert in RAM costs this machine's CPU and its link while a prompt is
// read, measured on the model's own experts as the reads use them: some twenty milliseconds, once. A reading slower than the
// best is another program's doing, so the best counts.
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>

namespace basalt::prefill {

namespace {
// GB/s of these experts' copies to the card of the calling thread, one after the other as a read queues them; 0: not measured
double blobs_gbps(const std::vector<const uint8_t*>& blobs, uint64_t bytes) {
    void* at = nullptr;
    cudaStream_t s = nullptr;
    double best = 0;
    if (cudaMalloc(&at, bytes) == cudaSuccess && cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess)
        for (int pass = 0; pass < 2; ++pass) {
            const auto t0 = std::chrono::steady_clock::now();
            bool ok = true;
            for (const uint8_t* b : blobs) ok = ok && cudaMemcpyAsync(at, b, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess;
            ok = cudaStreamSynchronize(s) == cudaSuccess && ok;
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
            if (ok) best = std::max(best, (double) bytes * (double) blobs.size() / ns);
        }
    if (s != nullptr) cudaStreamDestroy(s);
    if (at != nullptr) cudaFree(at);
    (void) cudaGetLastError();
    return best;
}
}  // namespace

CpuCosts Prefill::measure_cpu_costs(kernels::cpu::ExpertPool& pool, core::ExpertSource& src, const core::ModelGeometry& g, double link_gbps) {
    namespace kc = kernels::cpu;
    const kc::ExpertLayout& lay = kc::expert_layout();
    constexpr int kExperts = 16, kTimes = 4, kWarm = 2;
    if (!(link_gbps > 0) || !lay.native || g.n_expert < kExperts) return {};
    const size_t n_embd = (size_t) g.n_embd;
    std::vector<float> x((size_t) kc::MAXT * n_embd), out((size_t) (kExperts * kc::MAXT) * n_embd);
    uint32_t r = 2463534242u;
    for (float& v : x) {   // about what a normed activation is: even would do, the kernels' time does not depend on the values
        r ^= r << 13; r ^= r >> 17; r ^= r << 5;
        v = (float) (int32_t) r * (1.0f / 1073741824.0f);
    }
    double us[2] = {0, 0}, blob = 0, gbps = 0;   // an expert of one row, of MAXT; its bytes; the link with such copies
    int n_us[2] = {0, 0};
    const size_t stride = kc::native_act_stride();
    std::vector<uint8_t> act((size_t) kc::MAXT * stride);
    std::vector<kc::ActQ> actq;
    // a layer a batch, each read once, so that its weights come from RAM; the first ones wake the pool and its cores' clocks
    const int64_t step = std::max<int64_t>(1, g.n_layers / (2 * kTimes + kWarm + 1));
    int turn = -kWarm;
    for (int64_t l = step / 2; l < g.n_layers && n_us[1] < kTimes; l += step) {
        std::vector<const uint8_t*> blobs;
        for (int32_t e = 0; e < g.n_expert && (int) blobs.size() < kExperts; ++e)
            if (src.pinned(l, e))
                if (const uint8_t* const b = src.blob(l, e)) blobs.push_back(b);
        if ((int) blobs.size() < kExperts) continue;
        if (gbps == 0) {
            gbps = blobs_gbps(blobs, (uint64_t) lay.blob_bytes(l));
            if (gbps == 0) gbps = link_gbps;
            continue;   // the copies may have left them in the CPU's cache
        }
        const kc::NativeFmt& f = lay.fmt[(size_t) l];
        const bool q2 = kc::q2_native_kernels(f.gu_type);
        const int rows = turn < 0 || turn % 2 ? kc::MAXT : 1;
        if (q2) actq.resize(kc::MAXT);
        std::vector<kc::ExpertJobMulti> jobs((size_t) kExperts);
        for (int t = 0; t < rows; ++t) {
            if (q2) kc::act_quant_any(x.data() + (size_t) t * n_embd, (int) n_embd, actq[(size_t) t]);
            else kc::native_quant_act(f, x.data() + (size_t) t * n_embd, act.data() + (size_t) t * stride);
        }
        for (int e = 0; e < kExperts; ++e) {
            kc::ExpertJobMulti& j = jobs[(size_t) e];
            j.blob = blobs[(size_t) e];
            j.nt = rows;
            for (int t = 0; t < rows; ++t) {
                if (q2) j.act[t] = &actq[(size_t) t];
                else j.nact[t] = act.data() + (size_t) t * stride;
                j.out[t] = out.data() + (size_t) (e * kc::MAXT + t) * n_embd;
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        pool.run_split_multi_native(f, jobs.data(), kExperts);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (turn >= 0) {
            double& u = us[turn % 2];
            u = n_us[turn % 2]++ == 0 ? 1000.0 * ms / kExperts : std::min(u, 1000.0 * ms / kExperts);
        }
        blob = std::max(blob, (double) lay.blob_bytes(l));
        ++turn;
    }
    return cpu_costs(blob, (double) n_embd * sizeof(float), gbps, us[0], us[1]);
}

}  // namespace basalt::prefill
