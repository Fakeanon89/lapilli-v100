// tests/kernels/silu_parity.cu - kernels::silu_quotient (basalt/kernels/silu.cuh) against the plain expression
// g / (1 + exp(-g)) as a kernel compiles it, on every one of the 2^32 float bit patterns: the two must agree bit for
// bit, NaNs included.  And (Lapilli) kernels::sigmoid_from_min against 1 / (1 + exp(-g)) on every float that is not under kSigmoidMin:
// the numbers bit for bit, a NaN for a NaN.  Exit 77 without a GPU.
#include "basalt/kernels/silu.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

namespace {

struct Bad {
    unsigned in, want, got;
};

__global__ void compare(unsigned long long start, unsigned long long* n_bad, Bad* bad) {
    const unsigned long long i = start + (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >> 32) return;
    const float g = __uint_as_float((unsigned) i);
    const unsigned want = __float_as_uint(g / (1.0f + __expf(-g)));
    const unsigned got = __float_as_uint(basalt::kernels::silu_quotient(g));
    if (want != got) {
        const unsigned long long k = atomicAdd(n_bad, 1ull);
        if (k < 8) bad[k] = {(unsigned) i, want, got};
    }
}

__global__ void compare_sigmoid(unsigned long long start, unsigned long long* n_bad, Bad* bad) {
    const unsigned long long i = start + (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >> 32) return;
    const float g = __uint_as_float((unsigned) i);
    if (g < basalt::kernels::kSigmoidMin) return;
    const float want = 1.0f / (1.0f + __expf(-g)), got = basalt::kernels::sigmoid_from_min(g);
    if (__float_as_uint(want) != __float_as_uint(got) && !(isnan(want) && isnan(got))) {
        const unsigned long long k = atomicAdd(n_bad, 1ull);
        if (k < 8) bad[k] = {(unsigned) i, __float_as_uint(want), __float_as_uint(got)};
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    unsigned long long* n_bad;
    Bad* bad;
    if (cudaMalloc(&n_bad, 8) != cudaSuccess || cudaMalloc(&bad, 8 * sizeof(Bad)) != cudaSuccess) return 77;
    unsigned long long total = 0;
    const unsigned long long step = 1ull << 28;
    for (int f = 0; f < 2; ++f) {
        const char* what = f == 0 ? "silu_quotient vs g / (1 + exp(-g))" : "sigmoid_from_min vs 1 / (1 + exp(-g)), from kSigmoidMin up";
        cudaMemset(n_bad, 0, 8);
        for (unsigned long long s = 0; s < (1ull << 32); s += step) {
            if (f == 0) compare<<<(unsigned) (step / 256), 256>>>(s, n_bad, bad);
            else compare_sigmoid<<<(unsigned) (step / 256), 256>>>(s, n_bad, bad);
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            std::printf("%s: %s\n", what, cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        unsigned long long n = 0;
        Bad h[8];
        cudaMemcpy(&n, n_bad, 8, cudaMemcpyDeviceToHost);
        cudaMemcpy(h, bad, sizeof h, cudaMemcpyDeviceToHost);
        std::printf("%s: %llu of 2^32 inputs differ\n", what, n);
        for (unsigned long long k = 0; k < n && k < 8; ++k) {
            float in;
            std::memcpy(&in, &h[k].in, 4);
            std::printf("  in %08x (%g): plain %08x, branch-free %08x\n", h[k].in, in, h[k].want, h[k].got);
        }
        total += n;
    }
    if (total == 0) std::printf("PASS\n");
    return total == 0 ? 0 : 1;
}
