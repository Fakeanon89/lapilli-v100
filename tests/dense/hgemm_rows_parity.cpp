// tests/dense/hgemm_rows_parity.cpp - (Lapilli, V100) the prompt chunks' NVFP4 and Q8_0 products on cuBLAS's FP16 tensor
// cores (src/dense/hgemm.hpp, BASALT_DENSE_HGEMM=1) keep a row's result whatever the other rows of its chunk (the rule "C"):
// the same activation rows, read in a chunk of 4096 rows and again alone or in smaller chunks, at the start, the middle
// and the end of the chunk, give the same bits. At the 27B's shapes (gate/up 17408 x 5120, down 5120 x 17408, a small
// 1024 x 5120, and the 27B's other shapes), with random NVFP4 blocks (any E2M1 code, UE4M3 scales from a safe set), and at
// Qwen3.6-35B-A3B's Q8_0 shapes (n_embd 2048) with random Q8_0 blocks (any int8, FP16 scales from a safe set);
// BASALT_PARITY_SET=a3b runs those alone, =27b the NVFP4 ones. Also times the full chunk of each algorithm it tries.
// The products on the matrices' own blocks (Hgemm::products, prefill/direct_product_v70.hpp) are held to the same bits: every
// tile at 1 to 4096 rows from anywhere in the chunk, then the matrices the model launches together, with their scales, as the
// engine's count picks their way and by each of the two.
// Exit 77 without a GPU, 1 on the first difference.
#include "dense/hgemm.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/direct_product_v70.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int64_t kFull = 4096;

struct Shape {
    int64_t n, k;
    const char* name;
    int type;   // ggml 40 (NVFP4) or 8 (Q8_0)
};

// a matrix's blocks, any codes and scales from a safe set
std::vector<uint8_t> blocks_of(int64_t n, int64_t k, int type, std::mt19937& rng) {
    const uint8_t scales[] = {0x28, 0x30, 0x34, 0x38, 0x3C, 0x40};   // UE4M3 0.125 .. 2
    const uint16_t q8_scales[] = {0x1800, 0x1A66, 0x1C00, 0x1E00, 0x2133, 0x2400};   // FP16 2^-9 .. 2^-6
    const bool q8 = type == 8;
    const int64_t qk = q8 ? 32 : 64, bb = q8 ? 34 : 36, blocks = n * (k / qk);
    std::vector<uint8_t> hw((size_t) (blocks * bb));
    for (int64_t b = 0; b < blocks; ++b) {
        uint8_t* blk = hw.data() + (size_t) (b * bb);
        if (q8) {   // an FP16 scale, then 32 int8 (-127 .. 127)
            const uint16_t d = q8_scales[rng() % 6];
            std::memcpy(blk, &d, 2);
            for (int j = 2; j < 34; ++j) blk[j] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
        } else {
            for (int j = 0; j < 4; ++j) blk[j] = scales[rng() % 6];
            for (int j = 4; j < 36; ++j) blk[j] = (uint8_t) (rng() & 0xFF);
        }
    }
    return hw;
}

// The matrices the model launches together, from the same rows: what Hgemm::products gives by each way against their images'
// products of the whole chunk.
struct Group {
    const char* name;
    int type;
    int64_t k;
    std::vector<int64_t> n;
};
int64_t group_parity(basalt::dense::Hgemm& hg, const Group& g, std::mt19937& rng, cudaStream_t st) {
    using Hgemm = basalt::dense::Hgemm;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx((size_t) (kFull * g.k));
    for (float& v : hx) v = nd(rng);
    float *dx = nullptr, *ds = nullptr;
    ck(cudaMalloc((void**) &dx, hx.size() * 4), "cudaMalloc x");
    ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy x");
    const float hs[4] = {0.0123456f, 3.7f, 0.31f, 1.0f};
    ck(cudaMalloc((void**) &ds, sizeof hs), "cudaMalloc s");
    ck(cudaMemcpy(ds, hs, sizeof hs, cudaMemcpyHostToDevice), "copy s");
    std::vector<Hgemm::Product> p;
    std::vector<std::vector<float>> full;
    hg.forget_scales();
    hg.act(dx, kFull, g.k, st);
    for (size_t i = 0; i < g.n.size(); ++i) {
        const std::vector<uint8_t> hw = blocks_of(g.n[i], g.k, g.type, rng);
        void* w = nullptr;
        float* y = nullptr;
        ck(cudaMalloc(&w, hw.size()), "cudaMalloc w");
        ck(cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy w");
        ck(cudaMalloc((void**) &y, (size_t) (kFull * g.n[i]) * 4), "cudaMalloc y");
        p.push_back({w, g.n[i], y, i % 2 == 0 ? ds + i % 4 : nullptr});   // one in two without its scale, as gate and up
        hg.product(w, g.n[i], g.k, y, g.n[i], kFull, st, g.type, p[i].scale);
        full.emplace_back((size_t) (kFull * g.n[i]));
        ck(cudaStreamSynchronize(st), "sync");
        ck(cudaMemcpy(full[i].data(), y, full[i].size() * 4, cudaMemcpyDeviceToHost), "copy y");
    }
    int64_t off = 0, values = 0;
    std::vector<float> part;
    for (const Hgemm::Way way : {Hgemm::Way::Count, Hgemm::Way::Image, Hgemm::Way::Blocks}) {
        hg.set_way(way);
        // 17 to 49 rows too: there a run's route depends on the matrices in it (Hgemm::faster), so a matrix launched with
        // fewer beside it (a chunk's last layer without q) must keep its bits
        for (const int64_t T : {1, 2, 17, 18, 24, 31, 37, 42, 48, 49, 64, 100, 128, 129, 300, 512, 700, 1000, 1500}) {
            const int64_t at = (int64_t) (rng() % (uint32_t) (kFull - T));
            hg.act(dx + (size_t) (at * g.k), T, g.k, st);
            hg.products(p.data(), (int) p.size(), g.k, T, st, g.type);
            ck(cudaStreamSynchronize(st), "sync");
            for (size_t i = 0; i < p.size(); ++i) {
                part.resize((size_t) (T * g.n[i]));
                ck(cudaMemcpy(part.data(), p[i].y, part.size() * 4, cudaMemcpyDeviceToHost), "copy y");
                const float* ref = full[i].data() + (size_t) (at * g.n[i]);
                for (size_t j = 0; j < part.size(); ++j) off += std::memcmp(&ref[j], &part[j], 4) != 0;
                values += (int64_t) part.size();
            }
        }
    }
    hg.set_way(Hgemm::Way::Count);
    std::printf("%-26s in one launch, by the count, by images, from the blocks: %lld of %lld values otherwise\n", g.name, (long long) off,
                (long long) values);
    std::fflush(stdout);
    for (const Hgemm::Product& q : p) {
        cudaFree(const_cast<void*>(q.w));
        cudaFree(q.y);
    }
    cudaFree(dx);
    cudaFree(ds);
    return off;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    // the 27B's prompt products (Qwen3.8-27B: n_embd 5120, n_ff 17408, 24 heads of 256 with their gates, 4 KV heads, a
    // GDN of 16 key heads and 48 value heads of 128)
    // and Qwen3.6-35B-A3B's Q8_0 matrices (n_embd 2048, a GDN of 16 key heads and 32 value heads of 128, 16 heads of 256
    // with their gates, 2 KV heads, a shared expert of 512)
    const Shape all[] = {{17408, 5120, "gate/up 17408x5120", 40}, {5120, 17408, "down 5120x17408", 40},
                         {10240, 5120, "gdn qkv 10240x5120", 40}, {6144, 5120, "gdn z 6144x5120", 40},
                         {5120, 6144, "out / o 5120x6144", 40}, {12288, 5120, "attn q 12288x5120", 40},
                         {1024, 5120, "attn k/v 1024x5120", 40},
                         {8192, 2048, "a3b gdn qkv 8192x2048", 8}, {4096, 2048, "a3b gdn z 4096x2048", 8},
                         {2048, 4096, "a3b out / o 2048x4096", 8}, {8192, 2048, "a3b attn q 8192x2048", 8},
                         {512, 2048, "a3b attn k/v 512x2048", 8}, {512, 2048, "a3b shared g/u 512x2048", 8},
                         {2048, 512, "a3b shared down 2048x512", 8}};
    const char* set = std::getenv("BASALT_PARITY_SET");
    std::vector<Shape> shapes;
    for (const Shape& s : all)
        if (!set || (std::strcmp(set, "a3b") == 0 ? s.type == 8 : std::strcmp(set, "27b") == 0 ? s.type == 40 : true))
            shapes.push_back(s);
    int64_t max_nk = 0, max_k = 0;
    for (const Shape& s : shapes) {
        max_nk = std::max(max_nk, s.n * s.k);
        max_k = std::max(max_k, s.k);
    }
    basalt::dense::Hgemm hg;
    if (!hg.ready((size_t) (kFull * max_k), (size_t) max_nk)) {
        std::fprintf(stderr, "no room for the FP16 images\n");
        return 1;
    }
    std::mt19937 rng(20261124);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    bool default_same = true;
    // the algorithm the engine takes (Hgemm's default, or BASALT_DENSE_HGEMM_ALGO) decides the result; BASALT_PARITY_ALGO=all
    // sweeps every algorithm (99 = cuBLAS's own pick, then 100 to 115), =N only 100 + N (99: cuBLAS's own pick); unset: the
    // engine's and cuBLAS's own pick
    const int engine_algo = hg.algo();
    const char* ao = std::getenv("BASALT_PARITY_ALGO");
    const bool sweep = ao != nullptr && std::strcmp(ao, "all") == 0;
    const int algo_only = ao && !sweep ? (std::atoi(ao) == 99 ? 99 : 100 + std::atoi(ao)) : -1;
    for (const Shape& sh : shapes) {
        const std::vector<uint8_t> hw = blocks_of(sh.n, sh.k, sh.type, rng);
        std::vector<float> hx((size_t) (kFull * sh.k));
        for (float& v : hx) v = nd(rng);
        void* dw = nullptr;
        float *dx = nullptr, *dy = nullptr, *dys = nullptr;
        // MMQ reads a matrix past its end (zeroed bytes there: read_past_bytes)
        const size_t past = basalt::prefill::mmq::read_past_bytes(sh.type, sh.k);
        ck(cudaMalloc(&dw, hw.size() + past), "cudaMalloc w");
        ck(cudaMemset(dw, 0, hw.size() + past), "memset w");
        ck(cudaMalloc((void**) &dx, hx.size() * 4), "cudaMalloc x");
        ck(cudaMalloc((void**) &dy, (size_t) (kFull * sh.n) * 4), "cudaMalloc y");
        ck(cudaMalloc((void**) &dys, (size_t) (kFull * sh.n) * 4), "cudaMalloc ys");
        ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy w");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy x");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "event");
        ck(cudaEventCreate(&e1), "event");
        std::vector<float> full((size_t) (kFull * sh.n)), part((size_t) (kFull * sh.n));
        const int64_t cases[][2] = {{1, 0}, {7, 0}, {64, 0}, {300, 0}, {1000, 0}, {17, 2000}, {300, 3796}, {1, 4095}, {2048, 2048}};
        // cuBLAS's own pick (99) and each fixed tensor-op algorithm (100 + N): the engine's default is the first
        for (int algo = 99; algo <= 115; ++algo) {
            if (algo_only >= 0 ? algo != algo_only : !sweep && algo != 99 && algo != engine_algo) continue;
            hg.set_algo(algo);
            hg.act(dx, kFull, sh.k, st);
            if (!hg.try_product(dw, sh.n, sh.k, dy, sh.n, kFull, st, sh.type)) {
                cudaGetLastError();
                std::printf("%-26s algo %3d: not supported\n", sh.name, algo);
                continue;
            }
            ck(cudaEventRecord(e0, st), "record");
            hg.act(dx, kFull, sh.k, st);
            hg.try_product(dw, sh.n, sh.k, dy, sh.n, kFull, st, sh.type);
            ck(cudaEventRecord(e1, st), "record");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            ck(cudaMemcpy(full.data(), dy, full.size() * 4, cudaMemcpyDeviceToHost), "copy y");
            int same = 0, total = 0;
            std::string first_diff;
            for (const auto& c : cases) {
                const int64_t M = c[0], at = c[1];
                hg.act(dx + (size_t) (at * sh.k), M, sh.k, st);
                if (!hg.try_product(dw, sh.n, sh.k, dys, sh.n, M, st, sh.type)) {
                    cudaGetLastError();
                    ++total;
                    if (first_diff.empty()) first_diff = "a chunk of " + std::to_string(M) + " rows failed";
                    continue;
                }
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(part.data(), dys, (size_t) (M * sh.n) * 4, cudaMemcpyDeviceToHost), "copy ys");
                const float* ref = full.data() + (size_t) (at * sh.n);
                int64_t bad = -1;
                for (int64_t i = 0; i < M * sh.n; ++i)
                    if (std::memcmp(&ref[i], &part[(size_t) i], 4) != 0) {
                        bad = i;
                        break;
                    }
                ++total;
                if (bad < 0) {
                    ++same;
                } else if (first_diff.empty()) {
                    char buf[200];
                    std::snprintf(buf, sizeof buf, "rows %lld..%lld alone: row %lld col %lld %.9g vs %.9g", (long long) at,
                                  (long long) (at + M - 1), (long long) (at + bad / sh.n), (long long) (bad % sh.n), ref[bad],
                                  part[(size_t) bad]);
                    first_diff = buf;
                }
            }
            if (algo == engine_algo) default_same = default_same && same == total;
            std::printf("%-26s algo %3d: %7.2f ms, %5.1f TFLOPS ; %d/%d chunks the same bits%s%s\n", sh.name, algo, ms,
                        2.0 * (double) kFull * (double) sh.n * (double) sh.k / (ms * 1e-3) / 1e12, same, total,
                        first_diff.empty() ? "" : " ; first: ", first_diff.c_str());
            std::fflush(stdout);
        }
        // the products on the matrix's own blocks, every tile, against the engine's algorithm on its image; then their time
        {
            namespace v70 = basalt::prefill::v70;
            const v70::Blocks form = sh.type == 40 ? v70::Blocks::NVFP4 : v70::Blocks::Q8_0;
            hg.set_algo(engine_algo);
            hg.act(dx, kFull, sh.k, st);
            hg.product(dw, sh.n, sh.k, dy, sh.n, kFull, st, sh.type);
            ck(cudaStreamSynchronize(st), "sync");
            ck(cudaMemcpy(full.data(), dy, full.size() * 4, cudaMemcpyDeviceToHost), "copy y");
            uint16_t* x16 = nullptr;
            ck(cudaMalloc((void**) &x16, hx.size() * 2), "cudaMalloc x16");
            basalt::kernels::f32_to_f16_sat(dx, x16, kFull * sh.k, st);
            for (int tile = 0; tile < v70::direct_tiles(); ++tile) {
                const v70::DirectMatrix m{dw, dys, sh.n, sh.n};
                if (v70::direct_tile_blocks(tile) != form || !v70::direct_takes(tile, x16, &m, 1, sh.k)) continue;
                int64_t other = 0, values = 0;
                for (const int64_t M : {1, 2, 7, 16, 17, 31, 33, 64, 100, 128, 129, 257, 300, 511, 1000, 2048, 4096}) {
                    const int64_t at = M == kFull ? 0 : (int64_t) (rng() % (uint32_t) (kFull - M));
                    ck(cudaMemsetAsync(dys, 0xFF, (size_t) (M * sh.n) * 4, st), "memset");
                    v70::direct_product(tile, x16 + (size_t) (at * sh.k), &m, 1, M, sh.k, st);
                    ck(cudaStreamSynchronize(st), "sync");
                    ck(cudaMemcpy(part.data(), dys, (size_t) (M * sh.n) * 4, cudaMemcpyDeviceToHost), "copy ys");
                    const float* ref = full.data() + (size_t) (at * sh.n);
                    for (int64_t i = 0; i < M * sh.n; ++i) other += std::memcmp(&ref[i], &part[(size_t) i], 4) != 0;
                    values += M * sh.n;
                }
                default_same = default_same && other == 0;
                std::printf("%-26s from its own blocks, %s: %s (%lld of %lld values otherwise)\n", sh.name, v70::direct_tile_name(tile),
                            other == 0 ? "the same bits" : "OTHER BITS", (long long) other, (long long) values);
                std::fflush(stdout);
            }
            cudaFree(x16);
        }
        // the matrix cut into slices of weight rows, and its scale as the product's own: the bits of the whole product, and of
        // one scaled after.  BASALT_PARITY_SLICES=1 times the slice sizes; unset, the engine's alone is checked
        {
            hg.set_algo(engine_algo);
            hg.act(dx, kFull, sh.k, st);
            hg.set_slice_rows(0);
            hg.product(dw, sh.n, sh.k, dy, sh.n, kFull, st, sh.type);
            ck(cudaStreamSynchronize(st), "sync");
            ck(cudaMemcpy(full.data(), dy, full.size() * 4, cudaMemcpyDeviceToHost), "copy y");
            std::vector<int64_t> slices{-1};
            if (const char* e = std::getenv("BASALT_PARITY_SLICES"); e != nullptr && e[0] == '1')
                slices = {0, 1280, 1920, 2560, 3200, 3840, 4480, 5120, 5760, 6400};   // whole rounds of a V100's 80 SMs at 4096 rows
            for (const int64_t sl : slices) {
                hg.set_slice_rows(sl);
                ck(cudaEventRecord(e0, st), "record");
                for (int rep = 0; rep < 3; ++rep) hg.product(dw, sh.n, sh.k, dys, sh.n, kFull, st, sh.type);
                ck(cudaEventRecord(e1, st), "record");
                ck(cudaEventSynchronize(e1), "sync");
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                ms /= 3.0f;
                ck(cudaMemcpy(part.data(), dys, part.size() * 4, cudaMemcpyDeviceToHost), "copy ys");
                const bool same = std::memcmp(full.data(), part.data(), full.size() * 4) == 0;
                default_same = default_same && same;
                std::printf("%-26s slices of at most %5lld rows: %7.2f ms, %5.1f TFLOPS ; %s\n", sh.name, (long long) sl, ms,
                            2.0 * (double) kFull * (double) sh.n * (double) sh.k / (ms * 1e-3) / 1e12, same ? "the same bits" : "OTHER BITS");
            }
            // BASALT_PARITY_SWEEP=1: the engine's slices beside fixed ones, and MMQ, at shorter chunks (the activations with them)
            if (const char* e = std::getenv("BASALT_PARITY_SWEEP"); e != nullptr && e[0] == '1') {
                namespace mmq = basalt::prefill::mmq;
                void* xq = nullptr;
                int32_t *bounds = nullptr, *iota = nullptr;
                ck(cudaMalloc(&xq, mmq::q8_bytes(kFull, sh.k)), "cudaMalloc xq");
                ck(cudaMalloc((void**) &bounds, 2 * sizeof(int32_t)), "cudaMalloc bounds");
                ck(cudaMalloc((void**) &iota, (size_t) kFull * sizeof(int32_t)), "cudaMalloc iota");
                std::vector<int32_t> hi((size_t) kFull);
                for (int64_t i = 0; i < kFull; ++i) hi[(size_t) i] = (int32_t) i;
                ck(cudaMemcpy(iota, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice), "copy iota");
                mmq::Context ctx;
                mmq::load(sh.type, sh.n);
                for (const int64_t M : {32, 48, 64, 96, 128, 160, 192, 224, 256, 288, 320, 384, 448, 512, 640, 768, 1024, 1500, 2048, 3000, 4096}) {
                    const int32_t hb[2] = {0, (int32_t) M};
                    ck(cudaMemcpy(bounds, hb, sizeof hb, cudaMemcpyHostToDevice), "copy bounds");
                    mmq::Product p;
                    p.w = dw;
                    p.type = sh.type;
                    p.w_rows = sh.n;
                    p.w_cols = sh.k;
                    p.expert_bytes = mmq::matrix_bytes(sh.type, sh.n, sh.k);
                    p.n = 1;
                    p.xq = xq;
                    p.bounds = bounds;
                    p.ids = iota;
                    p.total_rows = M;
                    p.max_rows = M;
                    p.dst = dys;
                    p.ld_dst = sh.n;
                    const auto ms_of = [&](auto&& f) {
                        f();
                        ck(cudaEventRecord(e0, st), "record");
                        for (int rep = 0; rep < 5; ++rep) f();
                        ck(cudaEventRecord(e1, st), "record");
                        ck(cudaEventSynchronize(e1), "sync");
                        float ms = 0;
                        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                        return ms / 5.0f;
                    };
                    std::printf("%-26s %4lld rows, ms for slices of (the engine's %lld):", sh.name, (long long) M, (long long) hg.slices(sh.n, M).rows);
                    for (const int64_t sl : {-1, 0, 2560, 5120}) {
                        hg.set_slice_rows(sl);
                        std::printf("  %lld: %.2f", (long long) sl, ms_of([&] { hg.act(dx, M, sh.k, st); hg.product(dw, sh.n, sh.k, dys, sh.n, M, st, sh.type); }));
                    }
                    std::printf("  MMQ: %.2f  (the engine's route: %s)\n",
                                ms_of([&] { mmq::quantize(dx, nullptr, xq, sh.type, sh.k, sh.k, M, st); ctx.run(p, st); }),
                                hg.faster(sh.type, &sh.n, 1, sh.k, M) ? "FP16" : "MMQ");
                }
                cudaFree(xq);
                cudaFree(bounds);
                cudaFree(iota);
            }
            hg.set_slice_rows(-1);
            hg.act(dx, kFull, sh.k, st);
            float *ds = nullptr;
            ck(cudaMalloc((void**) &ds, 4), "cudaMalloc s");
            for (const float sc : {0.0123456f, 3.7f}) {
                ck(cudaMemcpy(ds, &sc, 4, cudaMemcpyHostToDevice), "copy s");
                hg.forget_scales();
                hg.product(dw, sh.n, sh.k, dys, sh.n, kFull, st, sh.type, ds);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(part.data(), dys, part.size() * 4, cudaMemcpyDeviceToHost), "copy ys");
                int64_t other = 0;
                for (size_t i = 0; i < full.size(); ++i) {
                    const float v = full[i] * sc;
                    other += std::memcmp(&v, &part[i], 4) != 0;
                }
                default_same = default_same && other == 0;
                std::printf("%-26s times %g as the product's own scale: %s (%lld of %zu values otherwise)\n", sh.name, sc,
                            other == 0 ? "the same bits" : "OTHER BITS", (long long) other, full.size());
            }
            cudaFree(ds);
        }
        // BASALT_PARITY_MMQ=1: the same question of MMQ, the route the prompt takes without BASALT_DENSE_HGEMM (q8_1 rows, its
        // stream-k work split sized by the chunk): told, not judged
        if (const char* mq = std::getenv("BASALT_PARITY_MMQ"); mq != nullptr && mq[0] == '1') {
            namespace mmq = basalt::prefill::mmq;
            void* xq = nullptr;
            int32_t *bounds = nullptr, *iota = nullptr;
            ck(cudaMalloc(&xq, mmq::q8_bytes(kFull, sh.k)), "cudaMalloc xq");
            ck(cudaMalloc((void**) &bounds, 2 * sizeof(int32_t)), "cudaMalloc bounds");
            ck(cudaMalloc((void**) &iota, (size_t) kFull * sizeof(int32_t)), "cudaMalloc iota");
            std::vector<int32_t> hi((size_t) kFull);
            for (int64_t i = 0; i < kFull; ++i) hi[(size_t) i] = (int32_t) i;
            ck(cudaMemcpy(iota, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice), "copy iota");
            mmq::Context ctx;
            mmq::load(sh.type, sh.n);
            const auto run = [&](int64_t at, int64_t M, float* out) {
                const int32_t hb[2] = {0, (int32_t) M};
                ck(cudaMemcpy(bounds, hb, sizeof hb, cudaMemcpyHostToDevice), "copy bounds");
                mmq::quantize(dx + (size_t) (at * sh.k), nullptr, xq, sh.type, sh.k, sh.k, M, st);
                mmq::Product p;
                p.w = dw;
                p.type = sh.type;
                p.w_rows = sh.n;
                p.w_cols = sh.k;
                p.expert_bytes = mmq::matrix_bytes(sh.type, sh.n, sh.k);
                p.n = 1;
                p.xq = xq;
                p.bounds = bounds;
                p.ids = iota;
                p.total_rows = M;
                p.max_rows = M;
                p.dst = out;
                p.ld_dst = sh.n;
                ctx.run(p, st);
                ck(cudaStreamSynchronize(st), "sync mmq");
            };
            run(0, kFull, dy);
            ck(cudaEventRecord(e0, st), "record");
            run(0, kFull, dy);
            ck(cudaEventRecord(e1, st), "record");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            ck(cudaMemcpy(full.data(), dy, full.size() * 4, cudaMemcpyDeviceToHost), "copy y");
            int same = 0, total = 0;
            std::string first_diff;
            for (const auto& c : cases) {
                const int64_t M = c[0], at = c[1];
                run(at, M, dys);
                ck(cudaMemcpy(part.data(), dys, (size_t) (M * sh.n) * 4, cudaMemcpyDeviceToHost), "copy ys");
                const float* ref = full.data() + (size_t) (at * sh.n);
                int64_t bad = -1;
                for (int64_t i = 0; i < M * sh.n; ++i)
                    if (std::memcmp(&ref[i], &part[(size_t) i], 4) != 0) {
                        bad = i;
                        break;
                    }
                ++total;
                if (bad < 0) {
                    ++same;
                } else if (first_diff.empty()) {
                    char buf[200];
                    std::snprintf(buf, sizeof buf, "rows %lld..%lld alone: row %lld col %lld %.9g vs %.9g", (long long) at,
                                  (long long) (at + M - 1), (long long) (at + bad / sh.n), (long long) (bad % sh.n), ref[bad],
                                  part[(size_t) bad]);
                    first_diff = buf;
                }
            }
            std::printf("%-26s MMQ     : %7.2f ms, %5.1f TFLOPS ; %d/%d chunks the same bits%s%s\n", sh.name, ms,
                        2.0 * (double) kFull * (double) sh.n * (double) sh.k / (ms * 1e-3) / 1e12, same, total,
                        first_diff.empty() ? "" : " ; first: ", first_diff.c_str());
            std::fflush(stdout);
            cudaFree(xq);
            cudaFree(bounds);
            cudaFree(iota);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(dw);
        cudaFree(dx);
        cudaFree(dy);
        cudaFree(dys);
    }
    // the 27B's and the A3B's matrices as a chunk launches them
    const Group groups[] = {{"27b gate + up", 40, 5120, {17408, 17408}}, {"27b qkv + z", 40, 5120, {10240, 6144}},
                            {"27b q + k + v", 40, 5120, {12288, 1024, 1024}}, {"27b k + v", 40, 5120, {1024, 1024}},
                            {"a3b qkv + z", 8, 2048, {8192, 4096}}, {"a3b q + k + v", 8, 2048, {8192, 512, 512}},
                            {"a3b shared gate + up", 8, 2048, {512, 512}}, {"four matrices", 8, 2048, {512, 64, 1024, 192}},
                            // DaisyRose-27B's attention: Q8_0 (turned from F8) at the 27B's shapes
                            {"dr q + k + v", 8, 5120, {12288, 1024, 1024}}, {"dr k + v", 8, 5120, {1024, 1024}}};
    for (const Group& g : groups)
        if (!set || (std::strcmp(set, "a3b") == 0 ? g.type == 8 : std::strcmp(set, "27b") == 0 ? g.type == 40 : true))
            default_same = group_parity(hg, g, rng, st) == 0 && default_same;
    cudaStreamDestroy(st);
    std::printf(default_same ? "RESULT: a row's bits do not depend on its chunk (the engine's algorithm %d)\n"
                             : "RESULT: DIFFERENT bits across chunk sizes with the engine's algorithm %d\n", engine_algo);
    return default_same ? 0 : 1;
}
