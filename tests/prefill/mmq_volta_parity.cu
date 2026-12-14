// tests/prefill/mmq_volta_parity.cu - (Lapilli, V100) the prompt path's routed expert products on the tensor cores
// (mmq_hmma_funcs.cuh, mmq_hmma_gguf_funcs.cuh, mmq_volta_i8_funcs.cuh) against their dp4a versions, BITWISE, for every weight
// format MMQ reads, through the engine's own entry (prefill::mmq::Context::run): 16 routed experts a launch at the
// Flash-Next's shapes (gate/up 1280 x 2560, down 2560 x 640), experts of 0 to 600 rows, every tile width, rows that are not
// a multiple of 128.  The weights are random blocks, the largest codes and scales a block can hold among them (where an
// integer sum comes closest to the 2^24 fp32 keeps exact), and ggml's reference quantizers' where they need no importance
// matrix.  Then both versions' times at the chunk sizes the engine reads.
//     mmq_volta_parity [--no-bench] [FORMAT ...]          exit 1 on a difference, 77 without a GPU
#include "basalt/prefill/moe_mmq.hpp"
#include "mmq_random_blocks.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

void mmq_hmma_set(int mode);   // src/prefill/mmq/mmq_host.cu: 1 the tensor cores, 2 the dp4a path, 0 as the environment says

namespace {
namespace mmq = basalt::prefill::mmq;

constexpr int E = 16;   // experts a launch
int fails = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

using mmq_test::name_of;

// one launch over the experts' rows `n` (one entry an expert); both paths, or their times
void run_case(ggml_type t, int rows, int cols, const std::vector<int>& n, bool extreme, bool timing, std::mt19937& rng, mmq::Context& ctx) {
    const size_t bytes = mmq::matrix_bytes(t, rows, cols), past = mmq::read_past_bytes(t, cols) + 4096;
    std::vector<uint8_t> hw(bytes * E + past, 0);
    if (extreme) {
        mmq_test::random_blocks(t, hw.data(), bytes * E, rng);
    } else {
        std::normal_distribution<float> nd(0.0f, 0.02f);
        std::vector<float> w((size_t) rows * cols);
        for (int e = 0; e < E; ++e) {
            if (e < 2 || !timing) for (float& v : w) v = nd(rng);
            ggml_quantize_chunk(t, w.data(), hw.data() + bytes * (size_t) e, 0, rows, cols);
        }
    }
    std::vector<int32_t> bounds{0};
    int max_rows = 0;
    for (int e = 0; e < E; ++e) { bounds.push_back(bounds.back() + n[(size_t) e]); max_rows = std::max(max_rows, n[(size_t) e]); }
    const int R = bounds.back();
    std::vector<float> x((size_t) R * cols);
    std::normal_distribution<float> nx(0.0f, 1.0f);
    for (int r = 0; r < R; ++r) {
        const float a = rng() % 40 == 0 ? 0.0f : std::ldexp(1.0f, (int) (rng() % 9) - 4);
        for (int c = 0; c < cols; ++c) x[(size_t) r * cols + c] = extreme && (r + c) % 3 != 0 ? a : a * nx(rng);
    }
    void *dw, *xq;
    float *dx, *dst;
    int32_t *db, *ids;
    ck(cudaMalloc(&dw, hw.size()), "weights");
    ck(cudaMalloc(&dx, x.size() * 4), "x");
    ck(cudaMalloc(&xq, mmq::q8_bytes(R, cols)), "q8");
    ck(cudaMalloc(&db, bounds.size() * 4), "bounds");
    ck(cudaMalloc(&ids, (size_t) R * 4), "ids");
    ck(cudaMalloc(&dst, (size_t) R * rows * 4), "dst");
    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice);
    mmq::iota(ids, R, nullptr);
    mmq::quantize(dx, nullptr, xq, t, cols, cols, R, nullptr);
    mmq::Product p;
    p.w = dw; p.type = t; p.w_rows = rows; p.w_cols = cols; p.expert_bytes = bytes; p.n = E; p.xq = xq; p.bounds = db; p.ids = ids;
    p.total_rows = R; p.max_rows = max_rows; p.dst = dst; p.ld_dst = rows;
    std::vector<float> out[2];
    float ms[2] = {};
    for (int v = 0; v < 2; ++v) {
        mmq_hmma_set(v == 0 ? 2 : 1);
        cudaMemset(dst, v == 0 ? 0xEE : 0xDD, (size_t) R * rows * 4);
        ctx.run(p, nullptr);
        ck(cudaDeviceSynchronize(), "product");
        out[v].resize((size_t) R * rows);
        cudaMemcpy(out[v].data(), dst, out[v].size() * 4, cudaMemcpyDeviceToHost);
        if (timing) {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            cudaEventRecord(e0);
            for (int r = 0; r < 20; ++r) ctx.run(p, nullptr);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms[v], e0, e1);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
    }
    mmq_hmma_set(0);
    size_t diff = 0, first = 0, odd = 0;
    for (size_t i = 0; i < out[0].size(); ++i) {
        if (std::memcmp(&out[0][i], &out[1][i], 4) != 0 && diff++ == 0) first = i;
        odd += !std::isfinite(out[0][i]);
    }
    std::printf("%-7s %4d x %4d, %5d rows (%3d at most)%s: %s", name_of(t), rows, cols, R, max_rows, extreme ? ", random blocks" : "", diff ? "DIFFERS" : "bitwise");
    if (diff) std::printf(" (%zu of %zu, first at %zu: %.9g against %.9g)", diff, out[0].size(), first, (double) out[1][first], (double) out[0][first]);
    if (odd) std::printf(" [%zu values not finite]", odd);
    if (timing) {
        const double flop = 2.0 * R * rows * cols * 20;
        std::printf("; dp4a %.0f us (%.1f TFLOP/s), tensor cores %.0f us (%.1f TFLOP/s): x%.2f", 50.0 * ms[0], flop / (ms[0] * 1e-3) / 1e12, 50.0 * ms[1],
                    flop / (ms[1] * 1e-3) / 1e12, ms[0] / ms[1]);
    }
    std::printf("\n");
    std::fflush(stdout);
    if (diff || odd) ++fails;
    for (void* q : {dw, xq, (void*) dx, (void*) dst, (void*) db, (void*) ids}) cudaFree(q);
}

std::vector<int> rows_around(int mean, std::mt19937& rng) {   // routed rows: a few hot experts, many cold ones
    std::vector<int> n(E);
    std::gamma_distribution<double> g(1.2, mean / 1.2);
    for (int& v : n) v = std::max(1, (int) std::lround(g(rng)));
    return n;
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    bool bench = true;
    std::vector<std::string> only;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--no-bench") == 0) bench = false;
        else only.push_back(argv[i]);
    try {
        std::mt19937 rng(15);
        mmq::Context ctx;
        const ggml_type formats[] = {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_NVFP4, GGML_TYPE_MXFP4,
                                     GGML_TYPE_Q2_0, GGML_TYPE_Q5_0, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ1_S,
                                     GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                                     GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS};
        for (const ggml_type f : formats) {
            if (!only.empty() && std::find(only.begin(), only.end(), name_of(f)) == only.end()) continue;
            struct Shape { int rows, cols; };
            std::vector<Shape> shapes;
            if (f != GGML_TYPE_Q5_1 && f != GGML_TYPE_Q8_0) shapes.push_back({1280, 2560});   // gate and up
            if (640 % ggml_blck_size(f) == 0) shapes.push_back({2560, 640});                  // down: its rows end inside a tile
            for (const Shape& s : shapes) {
                for (const bool extreme : {false, true}) {
                    if (!extreme && !mmq_test::quantizable(f)) continue;
                    // every tile width: the launch takes its smallest tile of at least the longest expert's rows
                    for (const int m : {1, 8, 13, 16, 30, 32, 47, 64, 77, 96, 110, 128}) {
                        std::vector<int> n(E);
                        for (int e = 0; e < E; ++e) n[(size_t) e] = e == 3 ? m : (int) (rng() % (unsigned) (m + 1));
                        run_case(f, s.rows, s.cols, n, extreme, false, rng, ctx);
                    }
                    std::vector<int> n(E, 0);   // long experts beside empty ones
                    n[1] = 600; n[2] = 1; n[7] = 333; n[15] = 129;
                    run_case(f, s.rows, s.cols, n, extreme, false, rng, ctx);
                    run_case(f, s.rows - 100, s.cols, rows_around(60, rng), extreme, false, rng, ctx);   // the fallback tiles
                }
                if (bench)
                    for (const int mean : {10, 40, 80, 160, 320}) run_case(f, s.rows, s.cols, rows_around(mean, rng), !mmq_test::quantizable(f), true, rng, ctx);
            }
        }
    } catch (const std::exception& e) {
        std::printf("mmq_volta_parity: error: %s\n", e.what());
        return 1;
    }
    std::printf("mmq_volta_parity: %s\n", fails ? "DIFFERS" : "BITWISE OK");
    return fails ? 1 : 0;
}
