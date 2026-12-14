#pragma once
// (Lapilli) The card a host function launches on: a V100 (compute capability 7.0 to 7.2) has fp16 tensor cores only (m8n8k4) and
// none of the later cards' asynchronous copies; the launches choose its own kernels by this.
#include <cuda_runtime.h>

#include <atomic>

namespace basalt::volta {

/// Whether the current card is a V100, asked once per card.  A card that does not answer is none (its next call fails anyway).
inline bool card() {
    static std::atomic<int> known[64];   // 0: not asked yet, 1: another card, 2: a V100
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int k = known[dev].load(std::memory_order_acquire);
    if (k == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        k = major == 7 && minor < 5 ? 2 : 1;
        known[dev].store(k, std::memory_order_release);
    }
    return k == 2;
}

}  // namespace basalt::volta
