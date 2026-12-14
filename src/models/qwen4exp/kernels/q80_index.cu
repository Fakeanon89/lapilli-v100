// src/models/qwen4exp/kernels/q80_index.cu - see include/basalt/models/qwen4exp/kernels/q80_index.hpp.
#include "basalt/models/qwen4exp/kernels/q80_index.hpp"
#include "basalt/kernels/head_pick.cuh"
#include "basalt/kernels/q80p.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int kCols = 2560, kCh = kCols / kDenseChunk, kBlocks = kCols / 32;   // a row: 5 chunks, 80 blocks of 32

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36 && kBlocks == q80p::kBlocks);

// the head's rows in bit planes
struct PlaneRows {
    const uint8_t* head;
    using Part = q80p::Quarter;
    template<int CH> __device__ __forceinline__ const uint8_t* at(int id) const { return head + (size_t) id * q80p::kRowBytes; }
    static __device__ __forceinline__ Part load(const uint8_t* row, int b, int p) { return q80p::load_quarter<true>(row, b, p); }
    static __device__ __forceinline__ int2 words(const Part& a, int p) {
        int2 v;
        q80p::codes(a.nib, a.top, a.low, p, v.x, v.y);
        return v;
    }
};
struct TokenAndChance {
    int* id;
    float* prob;
    __device__ __forceinline__ void operator()(float, float be, int bi) const {
        *id = bi;
        *prob = 1.0f / be;
    }
};

__global__ void __launch_bounds__(hpick::kThreads) q80_index_kernel(const uint8_t* __restrict__ head, const uint8_t* __restrict__ centres,
                                                                    const int32_t* __restrict__ ids, const Q81Block* __restrict__ x,
                                                                    int blocks, int hot, float* part, uint32_t* ticket,
                                                                    int* out_id, float* out_prob) {
    __shared__ hpick::Shared<kCh> sh;
    // the q8_1 blocks as dense_mmvq's chunks: 512 values, then their 16 scales
    static_assert(kBlocks * 8 <= hpick::kThreads, "a word of the activations a thread");
    if (const int i = threadIdx.x; i < kBlocks * 8) {
        const int b = i >> 3, j = i & 7;
        uint8_t* c = sh.x + (b >> 4) * hpick::kChunkBytes;
        ((int*) c)[(b & 15) * 8 + j] = __ldg(reinterpret_cast<const int*>(x[b].qs) + j);
        if (j == 0) {
            const unsigned ds = __ldg(reinterpret_cast<const unsigned*>(&x[b].ds));
            ((__half*) (c + kDenseChunk))[b & 15] = __low2half(*reinterpret_cast<const half2*>(&ds));
        }
    }
    __syncthreads();
    hpick::pick_block<kCh>(sh, centres, ids, PlaneRows{head}, blocks, hot, nullptr, nullptr, part, ticket, TokenAndChance{out_id, out_prob});
}

}  // namespace

void q80_index_pick(const HeadIndex& ix, const void* x_q8_1, int* out_id, float* out_prob, void* stream) {
    if (ix.blocks <= 0 || ix.blocks > kHeadMaxBlocks || ix.cols != kCols) {
        basalt::log::error("basalt", "q80_index_pick: %d blocks of %d columns", ix.blocks, ix.cols);
        std::exit(1);
    }
    q80_index_kernel<<<(unsigned) ix.blocks, hpick::kThreads, 0, (cudaStream_t) stream>>>(
        (const uint8_t*) ix.head, (const uint8_t*) ix.centres, ix.ids, (const Q81Block*) x_q8_1, ix.blocks, ix.hot, ix.part, ix.ticket,
        out_id, out_prob);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "q80_index_pick: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
