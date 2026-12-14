// tests/prefill/mmq_emulated_parity.cu - (Lapilli, V100) the products of mmq_volta_i8_funcs.cuh against ggml's mma path, whose
// s8 instruction a V100 emulates: BITWISE, the same tiles, for the weight format MMQ_TYPE (one program a format: the emulated
// kernels take minutes to compile, so only -DBASALT_MMQ_EMULATED_TESTS=ON builds them).  Tile widths 8, 16, 32, 64 and 128,
// without and with the stream-k fixup, rows that are not a multiple of 128.  Exit 1 on a difference, 77 without a GPU.
#include "../../src/prefill/mmq/mmq.cuh"
#include "basalt/prefill/moe_mmq.hpp"
#include "mmq_random_blocks.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace mq = basalt::prefill::mmq;
constexpr ggml_type T = MMQ_TYPE;
int fails = 0;

template <int J, bool fallback>
void run_case(std::mt19937& rng, int rows, int cols, int columns) {
    const size_t bytes = mq::matrix_bytes(T, rows, cols);
    std::vector<uint8_t> hw(bytes + mq::read_past_bytes(T, cols) + 4096, 0);
    mmq_test::random_blocks(T, hw.data(), bytes, rng);
    std::vector<float> x((size_t) columns * cols);
    std::normal_distribution<float> nx(0.0f, 1.0f);
    for (size_t i = 0; i < x.size(); ++i) x[i] = i % 5 == 0 ? 1.0f : nx(rng);
    void *dw, *xq;
    float *dx, *dd;
    cudaMalloc(&dw, hw.size());
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&xq, mq::q8_bytes(columns, cols));
    cudaMalloc(&dd, (size_t) columns * rows * 4);
    cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    mq::quantize(dx, nullptr, xq, T, cols, cols, columns, nullptr);
    int dev = 0;
    cudaGetDevice(&dev);
    ggml_backend_cuda_context ctx(dev);
    const int64_t bpr = cols / ggml_blck_size(T);
    const mmq_args a = {(const char*) dw, T, (const int*) xq, nullptr, nullptr, dd, cols, rows, columns, bpr, columns, rows, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, columns, columns};
    std::vector<float> out[3];
    const char* const what[] = {"emulated", "dp4a", "tensor cores"};
    for (int v = 0; v < 3; ++v) {
        cudaMemset(dd, 0xD0 + v, (size_t) columns * rows * 4);
        if (v == 0) launch_mul_mat_q<T, J, fallback, 2>(ctx, a, 0);
        else if (v == 1) launch_mul_mat_q<T, J, fallback, 0>(ctx, a, 0);
        else launch_mul_mat_q<T, J, fallback, mmq_hmma_variant(T, J, 1)>(ctx, a, 0);
        const cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            std::printf("%s J=%d: %s\n", mmq_test::name_of(T), J, cudaGetErrorString(err));
            ++fails;
            return;
        }
        out[v].resize((size_t) columns * rows);
        cudaMemcpy(out[v].data(), dd, out[v].size() * 4, cudaMemcpyDeviceToHost);
        if (v == 0) continue;
        size_t diff = 0, first = 0;
        for (size_t i = 0; i < out[0].size(); ++i)
            if (std::memcmp(&out[0][i], &out[v][i], 4) != 0 && diff++ == 0) first = i;
        std::printf("%-7s J=%3d%s %5d x %4d, %4d columns: %s against the %s path %s", mmq_test::name_of(T), J, fallback ? " (fallback)" : "", rows, cols, columns, what[v], what[0],
                    diff ? "DIFFERS" : "bitwise");
        if (diff) std::printf(" (%zu of %zu, first at %zu: %.9g against %.9g)", diff, out[0].size(), first, (double) out[v][first], (double) out[0][first]);
        std::printf("\n");
        if (diff) ++fails;
    }
    for (void* q : {dw, xq, (void*) dx, (void*) dd}) cudaFree(q);
}

template <int J>
void widths(std::mt19937& rng) {
    run_case<J, false>(rng, 1280, 2560, J);
    run_case<J, false>(rng, 5120, 2560, 3 * J + 5);
    if constexpr (J == 8 || J == 128) run_case<J, true>(rng, 1180, 2560, J);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    std::mt19937 rng(23);
    widths<8>(rng);
    widths<16>(rng);
    widths<32>(rng);
    widths<64>(rng);
    widths<128>(rng);
    std::printf("mmq_emulated_parity %s: %s\n", mmq_test::name_of(T), fails ? "DIFFERS" : "BITWISE OK");
    return fails ? 1 : 0;
}
