// tests/prefill/moe_v70_peer_test.cu - (Lapilli, two V100s) a second card's share of a prompt chunk's experts on Volta's own
// kernels (PeerShare with Layer::v70): the same bits as the main card computing the same rows, whether the share takes the chunk
// in one run or in pieces, and whatever the launches. Flash-Next's shapes and formats. Exit 1 on a difference, 77 without two V100s.
#include "basalt/core/on_device.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_v70.hpp"
#include "basalt/prefill/peer_share.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace mmq = basalt::prefill::mmq;
namespace v70 = basalt::prefill::v70;
using basalt::prefill::PeerShare;

constexpr int N = 2560, FF = 640, K = 10, E = 40, T = 1700;
constexpr ggml_type kGu = GGML_TYPE_Q4_K, kDown = GGML_TYPE_Q5_1;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
template <class V> V* put(const std::vector<V>& v) {
    V* p = nullptr;
    ck(cudaMalloc((void**) &p, v.size() * sizeof(V) + 4096), "cudaMalloc");
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <class V> V* room(size_t n) {
    V* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(V) + 4096), "cudaMalloc");
    return p;
}

int run() {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 0.02f), nx(0.0f, 1.0f);
    const size_t gb = mmq::matrix_bytes(kGu, FF, N), db = mmq::matrix_bytes(kDown, N, FF), blob = 2 * gb + db;
    // the experts' matrices on both cards
    std::vector<uint8_t> w(blob * E);
    for (int e = 0; e < E; ++e) {
        if (e >= 3) { std::memcpy(w.data() + blob * (size_t) e, w.data() + blob * (size_t) (e % 3), blob); continue; }
        std::vector<float> v((size_t) 3 * FF * N);
        for (float& x : v) x = nd(rng);
        ggml_quantize_chunk(kGu, v.data(), w.data() + blob * (size_t) e, 0, 2 * FF, N);
        ggml_quantize_chunk(kDown, v.data() + (size_t) 2 * FF * N, w.data() + blob * (size_t) e + 2 * gb, 0, N, FF);
    }
    std::vector<float> x((size_t) T * N);
    for (float& v : x) v = nx(rng);
    // each token picks K experts, the first ones more often
    std::vector<std::vector<int32_t>> tok(E);
    std::vector<std::vector<float>> wt(E);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    for (int t = 0; t < T; ++t) {
        std::vector<char> has(E, 0);
        for (int k = 0; k < K;) {
            const int e = std::min<int>(E - 1, (int) (E * ud(rng) * ud(rng)));
            if (has[(size_t) e]) continue;
            has[(size_t) e] = 1;
            tok[(size_t) e].push_back(t);
            wt[(size_t) e].push_back(ud(rng));
            ++k;
        }
    }
    cudaSetDevice(1);
    uint8_t* w1 = put(w);
    cudaSetDevice(0);
    uint8_t* w0 = put(w);
    float* dx = put(x);
    // the main card: every row, then the tokens' sums in expert order, and their fp16 rows
    std::vector<int32_t> src, of{0}, ix, ut;
    std::vector<float> rw;
    std::vector<std::vector<int32_t>> of_token(T);
    v70::Group g;
    g.gu_type = kGu; g.d_type = kDown; g.embd = N; g.ff = FF; g.up_at = gb; g.down_at = 2 * gb;
    for (int e = 0; e < E; ++e) {
        const uint8_t* b = w0 + blob * (size_t) e;
        g.add(b, (int32_t) src.size(), (int32_t) tok[(size_t) e].size());
        for (size_t i = 0; i < tok[(size_t) e].size(); ++i) {
            of_token[(size_t) tok[(size_t) e][i]].push_back((int32_t) src.size());
            src.push_back(tok[(size_t) e][i]);
            rw.push_back(wt[(size_t) e][i]);
        }
    }
    for (int t = 0; t < T; ++t) {
        ut.push_back(t);
        ix.insert(ix.end(), of_token[(size_t) t].begin(), of_token[(size_t) t].end());
        of.push_back((int32_t) ix.size());
    }
    const size_t R = src.size();
    uint8_t* q8 = room<uint8_t>(mmq::q8_bytes(T, N));
    uint16_t *x16 = room<uint16_t>((size_t) T * N), *h = room<uint16_t>(R * FF);
    uint8_t* packed = room<uint8_t>(basalt::kernels::b10_row_bytes(N) * (size_t) T);
    float *rows = room<float>(R * N), *acc = room<float>((size_t) T * N), *dst = room<float>((size_t) T * N);
    int32_t *dsrc = put(src), *dut = put(ut), *dof = put(of), *dix = put(ix);
    float* drw = put(rw);
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    mmq::quantize(dx, nullptr, q8, v70::kActType, N, N, T, st);
    v70::activations(q8, T, N, x16, st);
    v70::experts(g, x16, dsrc, h, rows, st);
    cudaMemsetAsync(acc, 0, (size_t) T * N * 4, st);
    basalt::kernels::accumulate_rows_csr(acc, rows, drw, dut, dof, dix, T, N, st);
    basalt::kernels::rows_to_b10(acc, packed, T, N, st);
    void* host = nullptr;
    ck(cudaHostAlloc(&host, basalt::kernels::b10_row_bytes(N) * (size_t) T, cudaHostAllocPortable | cudaHostAllocMapped), "host");
    ck(cudaMemcpyAsync(host, packed, basalt::kernels::b10_row_bytes(N) * (size_t) T, cudaMemcpyDeviceToHost, st), "to the host");
    ck(cudaStreamSynchronize(st), "the main card");
    basalt::kernels::rows_from_b10_mapped(dst, host, T, N, st);
    ck(cudaStreamSynchronize(st), "the main card's sums");
    std::vector<float> want((size_t) T * N), got((size_t) T * N);
    ck(cudaMemcpy(want.data(), dst, want.size() * 4, cudaMemcpyDeviceToHost), "want");

    PeerShare::Layer L;
    L.gu_type = kGu;
    L.d_type = kDown;
    L.v70 = true;
    L.v70_up = gb;
    L.v70_down = 2 * gb;
    std::vector<PeerShare::Expert> ex((size_t) E);
    for (int e = 0; e < E; ++e) {
        ex[(size_t) e].blob = w1 + blob * (size_t) e;
        ex[(size_t) e].on_peer = true;
        ex[(size_t) e].tok = tok[(size_t) e].data();
        ex[(size_t) e].w = wt[(size_t) e].data();
        ex[(size_t) e].n = (int) tok[(size_t) e].size();
    }
    int fails = 0;
    struct Case { int tokens, pieces, experts, launch_rows; };
    for (const Case& c : {Case{T, 1, 64, T}, Case{T, 1, 5, T}, Case{600, 3, 64, 600}, Case{440, 4, 7, 440}}) {
        PeerShare::Dims d;
        d.n_embd = N;
        d.n_ff = FF;
        d.group_bytes = 256;
        d.act_bytes = mmq::q8_bytes(c.tokens, N);
        d.max_tokens = c.tokens;
        d.max_rows = (int64_t) c.tokens * K;
        d.n_expert = E;
        d.launch_experts = c.experts;
        d.launch_rows = c.launch_rows;
        d.stage_bufs = d.bufs = 2;
        d.combine = d.sums10 = d.acc_fused = true;
        d.pieces = c.pieces;
        d.v70 = true;
        PeerShare share;
        std::string err;
        if (!share.open(0, 1, d, err)) throw std::runtime_error(err);
        // the groups: as many rows as a launch holds
        int64_t rows_in = 0;
        int in = 0;
        for (size_t i = 0; i < ex.size(); ++i) {
            ex[i].group = i == 0 || in == c.experts || rows_in + ex[i].n > c.launch_rows;
            if (ex[i].group) { rows_in = 0; in = 0; }
            rows_in += ex[i].n;
            ++in;
        }
        size_t diff = 0;
        for (int rep = 0; rep < 3; ++rep) {
            cudaMemsetAsync(dst, 0xFF, (size_t) T * N * 4, st);
            if (!share.run(L, dx, T, ex, dst, st, err) || !share.join(st, err)) throw std::runtime_error(err);
            ck(cudaStreamSynchronize(st), "the share");
            ck(cudaMemcpy(got.data(), dst, got.size() * 4, cudaMemcpyDeviceToHost), "got");
            for (size_t i = 0; i < got.size(); ++i) diff += std::memcmp(&got[i], &want[i], 4) != 0;
        }
        std::printf("second card, %d tokens %s, up to %d experts a launch: %s (%zu of %zu values differ)\n", T,
                    c.pieces == 1 ? "in one run" : ("in pieces of " + std::to_string(c.tokens)).c_str(), c.experts, diff ? "DIFFERS" : "the main card's bits", diff,
                    3 * got.size());
        fails += diff != 0;
    }
    std::printf("moe_v70_peer_test: %s\n", fails ? "FAILS" : "OK");
    return fails ? 1 : 0;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return 77;
    for (int dev = 0; dev < 2; ++dev) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        if (major != 7 || minor >= 5) return 77;
    }
    try {
        return run();
    } catch (const std::exception& e) {
        std::printf("moe_v70_peer_test: error: %s\n", e.what());
        return 1;
    }
}
