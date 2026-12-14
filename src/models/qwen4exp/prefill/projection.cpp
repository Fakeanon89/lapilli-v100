#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <string>

namespace basalt::prefill {
using namespace detail;

namespace detail {
// The hc up product and the mix: one kernel from kUpMixMinT tokens up (the gate rows never reach memory), else the
// product into `gated` and gr_mix_r.  The same bits either way.
// BASALT_UP_MIX=0 always takes the cuBLAS product then gr_mix_r, BASALT_UP_MIX=1 always the fused kernel. Unset, a V100
// (sm_70 to sm_74) takes cuBLAS then gr_mix_r, since the fused kernel is emulated there (measured: prompt read 14% faster
// at 3000 tokens, 27% at 16000); other cards keep the fused kernel.
// The variable is read once, the compute capability once per card.
static bool up_mix_fused_allowed() {
    static const int force = [] {
        const char* e = std::getenv("BASALT_UP_MIX");
        return e == nullptr ? -1 : (e[0] == '0' ? 0 : 1);
    }();
    if (force >= 0) return force == 1;
    static std::atomic<int> cc[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return true;
    }
    int c = cc[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return true;
        }
        c = 10 * major + minor;
        cc[dev].store(c, std::memory_order_release);
    }
    return !(c >= 70 && c < 75);
}
static bool up_mix_fused(int64_t T) { return T >= kUpMixMinT && up_mix_fused_allowed(); }
// the largest weights that meet those rows: the half's up product, the router and the indexer's queries
bool mix_as_f16(Gemm& gm, int64_t T) {
    return !up_mix_fused(T) && gm.takes_f16_rows(std::max({D * LR, NE * N, IDXQ * N}));
}
void up_mix(Gemm& gm, const uint16_t* w_up, const uint16_t* lo16, float* gated, const float* R, const float* rs,
            const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream, bool f16) {
    gm.rows_at(mixed16, f16);
    if (f16 && T >= kUpMixMinT) {   // (Lapilli) the V100's own kernel for both
        const uint16_t* w = gm.f16_rows(w_up, D, LR);
        if (w != nullptr && gr_up_mix_v70(lo16, w, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream, true)) return;
    }
    const uint16_t* w = !f16 && up_mix_fused(T) ? gm.bf16_rows(w_up, D, LR) : nullptr;
    if (w != nullptr && gr_up_mix(lo16, w, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h)) return;
    gm.bf16_w(lo16, w_up, gated, T, D, LR, 0, f16);
    gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, nullptr, f16);
}

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (the model pack must carry them)"; return false; }
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy);
    return true;
}
bool native_pair(Gemm& gm, const core::WeightRef* w0, const core::WeightRef* w1, const uint16_t* X, float* Y0, float* Y1, int64_t T, const std::string& name0,
                 const std::string& name1, std::string& err) {
    if (!w0->native_data || !w1->native_data || w0->native_type != w1->native_type || w0->ne0 != w1->ne0 || w0->ne1 != w1->ne1)
        return native_proj(gm, w0, X, Y0, T, name0, err) && native_proj(gm, w1, X, Y1, T, name1, err);
    gm.native_pair(X, w0->native_type, {w0->native_data, w1->native_data}, {Y0, Y1}, T, w0->ne1, w0->ne0);
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy, bool x_f16) {
    if (X == nullptr) { err = "prefill: " + name + " has no input rows (null operand)"; return false; }
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    gm.bf16_w(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, x_f16);
    return true;
}

}

}  // namespace basalt::prefill
