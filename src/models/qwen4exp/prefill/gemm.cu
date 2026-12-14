// src/models/qwen4exp/prefill/gemm.cu - see include/basalt/models/qwen4exp/prefill/gemm.hpp.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/f16_bits.hpp"   // f16_from_f32
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/prefill/direct_product_v70.hpp"
#include "basalt/prefill/narrow_product_v70.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>


#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"


namespace basalt::prefill {
namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        basalt::log::error("basalt", "prefill gemm: %s: cuBLAS status %d", what, (int) s);
        std::exit(1);
    }
}

// A setup call whose failure the engine survives (the handle keeps its defaults), but says so.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) basalt::log::warn("basalt", "prefill gemm: %s: cuBLAS status %d (continuing)", what, (int) s);
}


// BF16 bits to FP16 (f16_bits.hpp, f16_from_bf16).  (Lapilli) Eight values a thread, in one read and one write where both arrays start on
// 16 bytes (`whole`): one at a time, a router's matrix took as long as a third of the product it was converted for.
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int64_t n, bool whole) {
    for (int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 8; i < n; i += (int64_t) gridDim.x * blockDim.x * 8) {
        if (whole && i + 8 <= n) {
            const uint4 b = *reinterpret_cast<const uint4*>(in + i);
            *reinterpret_cast<uint4*>(out + i) = make_uint4(basalt::kernels::f16_from_bf16_two(b.x), basalt::kernels::f16_from_bf16_two(b.y),
                                                            basalt::kernels::f16_from_bf16_two(b.z), basalt::kernels::f16_from_bf16_two(b.w));
        } else {
#pragma unroll 1
            for (int64_t j = i; j < i + 8 && j < n; ++j) out[j] = (uint16_t) basalt::kernels::f16_from_bf16_two(in[j]);
        }
    }
}
void bf16_to_f16(const uint16_t* in, void* out, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t b = (n + 2047) / 2048;
    const bool whole = ((reinterpret_cast<uintptr_t>(in) | reinterpret_cast<uintptr_t>(out)) & 15) == 0;
    bf16_to_f16_kernel<<<(unsigned) (b < 4096 ? b : 4096), 256, 0, (cudaStream_t) stream>>>(in, (uint16_t*) out, n, whole);
}
// a Volta card (sm_70 to sm_74, no BF16 tensor cores); read once per device
bool volta_here() {
    static std::atomic<int> cc[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaGetLastError();
        return false;
    }
    int c = cc[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        c = 10 * major + minor;
        cc[dev].store(c, std::memory_order_release);
    }
    return c >= 70 && c < 75;
}
// a Volta card and BASALT_BF16_F16 is not 0
bool bf16_as_f16_here() {
    static const bool off = [] {
        const char* e = std::getenv("BASALT_BF16_F16");
        return e != nullptr && e[0] == '0';
    }();
    return !off && volta_here();
}
constexpr int64_t kF16RowElems = (int64_t) 1 << 23;   // X's FP16 image: 8 Mi elements (16 MiB) per block of rows

// One handle made ahead of time per device, taken by the first Gemm that starts there.
cublasHandle_t g_prepared[16] = {};

// A token's output must not depend on how many rows share its launch (#132).  cuBLAS picks the kernel, its tiles and
// its K split from the whole problem shape, T included, so the same token row got different bits from a 37-row chunk
// than from a 512-row one.  One algorithm is therefore chosen per weight shape (types, N, K, ldy) at the width a full
// window is read with, with split-K 1 so the K reduction stays one pass, and every width of that shape runs it through
// cublasLt.  A shape whose algorithm is not valid at every probed width takes cublasGemmEx at every width instead:
// never one width the pinned algorithm and another the heuristic.  A width the probe did not cover can still reject the
// algorithm at run time; that width alone falls back to cublasGemmEx and says so once per shape, because its bits can
// then differ from a pinned width's.  The plan is shared by every stage's Gemm, so a peer prompt stage that
// --diag-main-card-bits asks to match the main card runs it too, at every width.
constexpr int64_t PIN_T = 512;
const int64_t PIN_PROBE[] = {1, 7, 37, 64, 128, 300, 511, PIN_T, 700, 1024, 2048, 4096};

// (Lapilli) The pinned algorithm fixes a token's bits; it need not be the only kernel that gives them.  Chosen for 512 rows,
// its tile is slow at other widths, and a V100 reads a prompt in chunks of 1 to 32768 rows: at 64 rows the output projection
// (2048 x 4096) takes 97 us pinned against 63 us for a smaller tile, at 16384 rows 4.1 ms against 3.2 ms for a larger one.
// So each width class (the next power of two) may run another algorithm, chosen once, at the class's first launch, among the
// algorithms cuBLAS ranks first around the class (width_choice): one that gives the pinned one's bits (compared word for word
// on the card, on the first launch's own rows: same_bits) and takes at most 97 % of the pinned one's time at both ends of the
// class (timed there: class_pick), the fastest of them over the class.  On a Volta card every split-K 1 tensor-core kernel
// sums K in the same order: the tile changes, the bits do not.  An algorithm whose bits differ, that is not faster, or that a
// width rejects, leaves the pinned one there.
//
// (Lapilli, V100) A launch of up to kDirectRows rows by a matrix in Q8_0 blocks takes a product of ours on a Volta card, which reads the
// blocks itself and spares their conversion to an fp16 image (direct_product_v70.hpp, Gemm::direct_tile): the same bits asked of it.
//
// (Lapilli, V100) Some shapes have no split-K 1 algorithm at all: matrices of few rows (a router, the keys and values, a shared expert's
// gate and up, a hyper-connection's low-rank one), for which cuBLAS cuts K by the width, and a token's bits followed its chunk.  On a Volta
// card they take a kernel of ours, whatever the matrix is stored as: it always cuts K and adds it up the same way
// (narrow_product_v70.hpp).  By default in launches of up to kNarrowRows rows, where it takes half of cuBLAS's time; past them cuBLAS's
// wider tiles are faster, and a token's bits follow its chunk's width there as before.
//
// Gates, read once (--exp): prefill_narrow=2 runs that kernel at every width, so that a token's bits never follow its chunk's (a long
// prompt reads about 1.5 % slower); prefill_q8_direct=0 and prefill_narrow=0 leave the two kernels out; prefill_width_algo=0 runs the pinned
// algorithm at every width, as upstream; prefill_pin=0 runs cublasGemmEx at every width, as before #132 (a token's bits then depend on its
// chunk's width).
bool pin_on() {
    static const bool on = basalt::core::exp_flag("prefill_pin", 1) != 0;
    return on;
}
bool width_algo_on() {
    static const bool on = basalt::core::exp_flag("prefill_width_algo", 1) != 0;
    return on;
}
constexpr int64_t kNarrowRows = 1024;   // the reads of a half at 1,024 rows: 181 us by ours, 226 by cuBLAS; at 2,048: 378 and 340
int64_t narrow_widest() {               // the rows of the widest launch ours takes; 0: none
    static const int64_t rows = [] {
        const double v = pin_on() ? basalt::core::exp_flag("prefill_narrow", 1) : 0;
        return v == 0 ? (int64_t) 0 : v >= 2 ? INT64_MAX : kNarrowRows;
    }();
    return rows;
}
bool q8_direct_on() {
    static const bool on = pin_on() && width_algo_on() && basalt::core::exp_flag("prefill_q8_direct", 1) != 0;
    return on;
}
constexpr int64_t kCompareRows = 256;   // the rows both algorithms run to compare their bits
constexpr int64_t kNarrowImageRows = 2048;   // from there on a matrix of few rows is converted first: the narrow product of fp16 rows costs less a
                                             // row (the keys and values' two: 452 us and 443 at 4,096 rows), with the same bits
constexpr int64_t kDirectRows = 512;     // a GDN layer's three matrices, conversions included, at 512 rows: 1,300 us by the image, 1,050 by the
                                         // blocks; at 1,024: 1,880 and 1,910
constexpr float kFasterBy = 0.97f;       // a class's algorithm runs only at 3 % or more under the pinned one's time

struct Pinned {
    bool tried = false;
    bool ok = false;                  // an algorithm valid at every probed width, split-K 1
    size_t need_ws = 0;               // the workspace that algorithm asks for
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // W: K x N
    cublasLtMatmulAlgo_t algo{};
    bool warned = false;              // a width rejected the pinned algorithm and took cublasGemmEx: said once
    bool told = false;                // what runs the shape when it has none: said once
    std::map<int64_t, std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t>> bc;   // T -> (X, Y)
    // (Lapilli) the algorithms cuBLAS ranked first around a width class (note_first), compared once with the pinned one; and
    // for each class the one it runs (an index into `alts`, -1: the pinned algorithm)
    struct Alt {
        cublasLtMatmulAlgo_t algo{};
        size_t need_ws = 0;
        bool same = false;            // the pinned algorithm's bits, word for word
    };
    std::vector<Alt> alts;
    std::map<int64_t, int> by_class;
    // (Lapilli, V100) whether each tile of direct_product gives the pinned algorithm's bits for the shape, compared at its first launch
    enum Bits : int8_t { Unknown, Same, Other };
    std::vector<Bits> direct;
};

std::mutex g_pin_mu;
std::map<std::tuple<int, int64_t, int64_t, int64_t>, Pinned> g_pinned;
cublasLtHandle_t g_pin_lt = nullptr;   // made on the main card (CUDA 0): the heuristic runs there

Pinned& pinned(int type, int64_t N, int64_t K, int64_t ldy, size_t ws) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    Pinned& p = g_pinned[std::make_tuple(type, N, K, ldy)];
    if (p.tried) return p;
    p.tried = true;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(0);                       // the heuristic of the card that must define the bits
    if (g_pin_lt == nullptr && cublasLtCreate(&g_pin_lt) != CUBLAS_STATUS_SUCCESS) g_pin_lt = nullptr;
    const cudaDataType_t dt = (cudaDataType_t) type;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok = g_pin_lt != nullptr &&
              cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&p.a, dt, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    ok = ok && cublasLtMatrixLayoutCreate(&b, dt, (uint64_t) K, (uint64_t) PIN_T, K) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) PIN_T, ldy) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) ==
             CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t rs[16]{};
    int got = 0;
    bool found = false;
    if (ok) ok = cublasLtMatmulAlgoGetHeuristic(g_pin_lt, p.op, p.a, b, c, c, pref, 16, rs, &got) == CUBLAS_STATUS_SUCCESS;
    for (int i = 0; ok && i < got && !found; i++) {    // the best that keeps the K reduction in one pass
        int sp = 0;
        size_t ret = 0;
        if (rs[i].state == CUBLAS_STATUS_SUCCESS && rs[i].workspaceSize <= ws &&
            cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sp, sizeof sp, &ret) ==
                CUBLAS_STATUS_SUCCESS &&
            sp == 1) {
            p.algo = rs[i].algo;
            p.need_ws = rs[i].workspaceSize;
            found = true;
        }
    }
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
    if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    ok = ok && found;                       // no split-K 1 candidate: every width takes cublasGemmEx
    for (int64_t t : PIN_PROBE) {           // the same algorithm has to be valid at every width
        if (!ok) break;
        cublasLtMatrixLayout_t bt = nullptr, ct = nullptr;
        if (cublasLtMatrixLayoutCreate(&bt, dt, (uint64_t) K, (uint64_t) t, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&ct, CUDA_R_32F, (uint64_t) N, (uint64_t) t, ldy) != CUBLAS_STATUS_SUCCESS) {
            ok = false;
        } else {
            cublasLtMatmulHeuristicResult_t chk{};
            ok = cublasLtMatmulAlgoCheck(g_pin_lt, p.op, p.a, bt, ct, ct, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS;
        }
        if (bt != nullptr) cublasLtMatrixLayoutDestroy(bt);
        if (ct != nullptr) cublasLtMatrixLayoutDestroy(ct);
    }
    p.ok = ok;
    cudaSetDevice(cur);
    (void) cudaGetLastError();
    return p;
}

// (X, Y) layouts of one width of a shape, made once.
std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t> pinned_layouts(Pinned& p, int type, int64_t N, int64_t K, int64_t T,
                                                                        int64_t ldy) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (const auto it = p.bc.find(T); it != p.bc.end()) return it->second;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    if (cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) T, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) T, ldy) != CUBLAS_STATUS_SUCCESS) {
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
        return {nullptr, nullptr};
    }
    return p.bc.emplace(T, std::make_pair(b, c)).first->second;
}

// What runs a shape that has no one algorithm, said at its first product.
void tell_unpinned(Pinned& p, int64_t N, int64_t K, bool ours) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (p.told) return;
    p.told = true;
    if (ours && narrow_widest() == INT64_MAX)
        basalt::log::info("basalt", "prefill gemm: no one algorithm of cuBLAS's for a %lld x %lld product at every window width: the V100's own "
                                    "kernel runs every width (a token's bits do not follow its chunk's)",
                          (long long) N, (long long) K);
    else if (ours)
        basalt::log::info("basalt", "prefill gemm: no one algorithm of cuBLAS's for a %lld x %lld product at every window width: the V100's own "
                                    "kernel up to %lld rows, cublasGemmEx past them (--exp prefill_narrow=2: the V100's at every width)",
                          (long long) N, (long long) K, (long long) narrow_widest());
    else
        basalt::log::warn("basalt", "prefill gemm: no one algorithm for a %lld x %lld product at every window width: "
                                    "cublasGemmEx runs every width (a chunk's bits may depend on its width)",
                           (long long) N, (long long) K);
}

// The pinned algorithm was valid at every probed width but not at this one: cublasGemmEx runs the chunk, so its bits can
// differ from a pinned width's.  Warn once per shape instead of leaving the mixed case silent.
void warn_width_fallback(Pinned& p, int64_t T, int64_t N, int64_t K) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (p.warned) return;
    p.warned = true;
    basalt::log::warn("basalt", "prefill gemm: the pinned algorithm is not valid at a %lld-row chunk of a %lld x %lld "
                                "product: that width takes cublasGemmEx, so its bits may differ from a pinned width's",
                     (long long) T, (long long) N, (long long) K);
}

// (Lapilli) A launch's width class: the next power of two, up to 65536 rows (a class c holds the launches of c/2 + 1 to c rows).
int64_t width_class(int64_t T) {
    int64_t c = 1;
    while (c < T && c < 65536) c <<= 1;
    return c;
}

__global__ void words_differ_kernel(const uint32_t* __restrict__ a, const uint32_t* __restrict__ b, int64_t n, int* flag) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        if (a[i] != b[i]) {
            atomicOr(flag, 1);
            return;
        }
}

bool capturing(cudaStream_t st) {   // or no telling
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) return false;
    (void) cudaGetLastError();
    return true;
}

// (Lapilli) Does `other` write the pinned algorithm's bits?  Both compute this launch's first rows (its X; W: the image) into the workspace,
// past the `need` bytes either may ask of it, and the two outputs are compared word for word on the card; the answer comes back in one
// wait on the stream.  Any doubt (a stream being captured, outputs the workspace cannot hold, a status, a CUDA error) answers no.
// other(y, rows): launches those rows into y [rows, N].
bool same_rows(cublasLtHandle_t lt, cudaStream_t st, uint8_t* ws, size_t ws_bytes, size_t need, const Pinned& p, int type, const void* X,
               const void* W, int64_t T, int64_t N, int64_t K, const std::function<bool(float*, int64_t)>& other) {
    if (capturing(st)) return false;
    const int64_t R = std::min<int64_t>(T, kCompareRows);
    const size_t off = (need + 255) & ~(size_t) 255;
    const size_t y_bytes = (size_t) R * (size_t) N * sizeof(float);
    if (ws == nullptr || off + 2 * y_bytes + sizeof(int) > ws_bytes) return false;
    float* y0 = (float*) (ws + off);
    float* y1 = y0 + (size_t) R * (size_t) N;
    int* flag = (int*) (y1 + (size_t) R * (size_t) N);
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    const float alpha = 1.0f, beta = 0.0f;
    cublasLtMatmulHeuristicResult_t chk{};
    bool ok = cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) R, K) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) R, N) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulAlgoCheck(lt, p.op, p.a, b, c, c, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmul(lt, p.op, &alpha, W, p.a, X, b, &beta, y0, c, y0, c, &p.algo, ws, need, st) ==
                  CUBLAS_STATUS_SUCCESS &&
              other(y1, R) && cudaMemsetAsync(flag, 0, sizeof(int), st) == cudaSuccess;
    int differ = 1;
    if (ok) {
        const int64_t n = R * N;
        const int64_t blocks = std::min<int64_t>((n + 255) / 256, 1024);
        words_differ_kernel<<<(unsigned) blocks, 256, 0, st>>>((const uint32_t*) y0, (const uint32_t*) y1, n, flag);
        ok = cudaGetLastError() == cudaSuccess &&
             cudaMemcpyAsync(&differ, flag, sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
             cudaStreamSynchronize(st) == cudaSuccess;
    }
    if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    if (!ok) (void) cudaGetLastError();
    return ok && differ == 0;
}

// (Lapilli) Does `alt` give the pinned algorithm's bits?
bool same_bits(cublasLtHandle_t lt, cudaStream_t st, uint8_t* ws, size_t ws_bytes, const Pinned& p, const Pinned::Alt& alt,
               int type, const void* X, const void* W, int64_t T, int64_t N, int64_t K) {
    const size_t need = std::max(p.need_ws, alt.need_ws);
    return same_rows(lt, st, ws, ws_bytes, need, p, type, X, W, T, N, K, [&](float* y, int64_t R) {
        cublasLtMatrixLayout_t b = nullptr, c = nullptr;
        const float alpha = 1.0f, beta = 0.0f;
        cublasLtMatmulHeuristicResult_t chk{};
        const bool ok = cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) R, K) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) R, N) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatmulAlgoCheck(lt, p.op, p.a, b, c, c, &alt.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatmul(lt, p.op, &alpha, W, p.a, X, b, &beta, y, c, y, c, &alt.algo, ws, need, st) == CUBLAS_STATUS_SUCCESS;
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
        return ok;
    });
}

// (Lapilli) Keeps the stream busy for `cycles` while the host queues timed launches, so the first event marks the first
// launch's start, not the host's time to queue it.
__global__ void hold_kernel(long long cycles) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {
    }
}
constexpr long long kHoldCyclesPerLaunch = 40000;   // about 26 us at a V100's clock: more than the host takes to queue a
                                                    // launch and its event
constexpr float kOneRoundMs = 0.5f;   // a launch this long is timed once: from one engine to the next, the least of three
                                      // such launches varies by 1 to 2 %, under kFasterBy's 3 % (shorter ones vary more)

// (Lapilli) The time of each algorithm of `algos` over R rows of X into Y (Y's rows ldy apart), in ms[i].  A round launches
// each once, in turn, all queued behind one hold_kernel and each between two events, and waits once, at its end: the card
// stays busy while the round is queued, and the host does not wait for each launch.  A second and a third round follow
// when a launch of the first took under kOneRoundMs (a short launch varies more), the least of an algorithm's times kept.
// Each algorithm has run before, in same_bits: no launch here is slowed by its kernel's loading.  `need` bytes of the
// workspace are the algorithms'.  False on any doubt (a status, a CUDA error).
bool time_set(cublasLtHandle_t lt, cudaStream_t st, uint8_t* ws, size_t need, const Pinned& p,
              const std::vector<const cublasLtMatmulAlgo_t*>& algos, int type, const void* X, const void* W, float* Y,
              int64_t R, int64_t N, int64_t K, int64_t ldy, std::vector<float>& ms) {
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    const float alpha = 1.0f, beta = 0.0f;
    cublasLtMatmulHeuristicResult_t chk{};
    const size_t n = algos.size();
    std::vector<cudaEvent_t> ev(n + 1, nullptr);   // ev[i] and ev[i + 1] frame algos[i]'s launch
    ms.assign(n, 0.0f);
    bool ok = cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) R, K) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) R, ldy) == CUBLAS_STATUS_SUCCESS;
    for (size_t i = 0; ok && i <= n; ++i) ok = cudaEventCreate(&ev[i]) == cudaSuccess;
    for (size_t i = 0; ok && i < n; ++i)
        ok = cublasLtMatmulAlgoCheck(lt, p.op, p.a, b, c, c, algos[i], &chk) == CUBLAS_STATUS_SUCCESS &&
             chk.workspaceSize <= need;
    bool again = true;   // a launch of the last round was short
    for (int r = 0; ok && again && r < 3; ++r) {
        hold_kernel<<<1, 1, 0, st>>>(kHoldCyclesPerLaunch * (long long) n);
        ok = cudaGetLastError() == cudaSuccess && cudaEventRecord(ev[0], st) == cudaSuccess;
        for (size_t i = 0; ok && i < n; ++i)
            ok = cublasLtMatmul(lt, p.op, &alpha, W, p.a, X, b, &beta, Y, c, Y, c, algos[i], ws, need, st) ==
                     CUBLAS_STATUS_SUCCESS &&
                 cudaEventRecord(ev[i + 1], st) == cudaSuccess;
        ok = ok && cudaEventSynchronize(ev[n]) == cudaSuccess;
        again = false;
        for (size_t i = 0; ok && i < n; ++i) {
            float t = 0.0f;
            ok = cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess;
            if (!ok) break;
            ms[i] = r == 0 ? t : std::min(ms[i], t);
            if (t < kOneRoundMs) again = true;
        }
    }
    for (cudaEvent_t e : ev)
        if (e != nullptr) cudaEventDestroy(e);
    if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    if (!ok) (void) cudaGetLastError();
    return ok;
}

// (Lapilli) Which of the candidates `cand` (indices into p.alts, each with the pinned algorithm's bits) runs the width class
// `cls`, this launch's T rows among its widths: one that takes at most kFasterBy of the pinned one's time at both ends of the
// class, the least time over the two ends if several do (a launch's time grows about linearly with its rows, so that sum
// ranks them by their mean time over the class); -1: the pinned one.  The narrowest end (cls/2 + 1 rows) runs on this
// launch's own rows (its X, into its own output Y, which the launch writes again right after: the caller keeps beta at 0),
// the pinned algorithm and every candidate in turn; a candidate not faster there is not timed further.  The widest end (cls
// rows) runs on the launch's own rows too when it has them all, else on rows carved from the workspace past what the
// algorithms ask of it (their values do not change a tensor-core launch's time) when they fit there, else at the launch's
// own width (when that is the narrowest end, its times stand for both).  ends: the rows timed at each end; ms[e][i]: the
// time at end e of the pinned algorithm (i = 0) and of cand[i - 1] (0: not timed there).  Any doubt (a stream being
// captured, a status, a CUDA error) answers -1.
int class_pick(cublasLtHandle_t lt, cudaStream_t st, uint8_t* ws, size_t ws_bytes, const Pinned& p, const std::vector<int>& cand,
               int type, const void* X, const void* W, float* Y, int64_t cls, int64_t T, int64_t N, int64_t K, int64_t ldy,
               std::vector<float> ms[2], int64_t ends[2]) {
    ms[0].assign(cand.size() + 1, 0.0f);
    ms[1].assign(cand.size() + 1, 0.0f);
    ends[0] = std::min<int64_t>(cls / 2 + 1, T);
    ends[1] = T;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cand.empty() || cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return -1;
    }
    size_t need = p.need_ws;
    for (int j : cand) need = std::max(need, p.alts[(size_t) j].need_ws);
    const void* xw = X;
    float* yw = Y;
    int64_t ldw = ldy;
    if (T < cls) {   // the widest end in the workspace, when it fits there
        const size_t off = (need + 255) & ~(size_t) 255;
        const size_t xb = ((size_t) cls * (size_t) K * 2 + 255) & ~(size_t) 255;
        const size_t yb = (size_t) cls * (size_t) N * sizeof(float);
        if (ws != nullptr && off + xb + yb <= ws_bytes) {
            xw = ws + off;
            yw = (float*) (ws + off + xb);
            ldw = N;
            ends[1] = cls;
        }
    }
    std::vector<const cublasLtMatmulAlgo_t*> algos{&p.algo};
    for (int j : cand) algos.push_back(&p.alts[(size_t) j].algo);
    std::vector<float> t;
    if (!time_set(lt, st, ws, need, p, algos, type, X, W, Y, ends[0], N, K, ldy, t)) return -1;
    ms[0] = t;
    std::vector<size_t> kept;   // the candidates faster at the narrowest end (indices into cand)
    std::vector<const cublasLtMatmulAlgo_t*> wide{&p.algo};
    for (size_t i = 0; i < cand.size(); ++i)
        if (t[i + 1] <= t[0] * kFasterBy) {
            kept.push_back(i);
            wide.push_back(algos[i + 1]);
        }
    if (kept.empty()) return -1;
    if (ends[1] == ends[0]) {   // one width: the narrowest end's times
        t.assign(wide.size(), 0.0f);
        t[0] = ms[0][0];
        for (size_t k = 0; k < kept.size(); ++k) t[k + 1] = ms[0][kept[k] + 1];
    } else if (!time_set(lt, st, ws, need, p, wide, type, xw, W, yw, ends[1], N, K, ldw, t)) {
        return -1;
    }
    ms[1][0] = t[0];
    int pick = -1;
    float best = 0.0f;
    for (size_t k = 0; k < kept.size(); ++k) {
        const size_t i = kept[k];
        ms[1][i + 1] = t[k + 1];
        const float sum = ms[0][i + 1] + t[k + 1];
        if (t[k + 1] <= t[0] * kFasterBy && (pick < 0 || sum < best)) {
            pick = cand[i];
            best = sum;
        }
    }
    return pick;
}

// (Lapilli) The first split-K 1 algorithm cuBLAS ranks for `rows` rows of the shape (on the card that defines the bits, its
// workspace within ws_bytes): its index in p.alts, where it is added once with whether it gives the pinned one's bits
// (same_bits, on this launch's first rows; said once if not); -1: none, or the pinned one.
int note_first(Pinned& p, cublasLtHandle_t lt, cudaStream_t st, uint8_t* ws, size_t ws_bytes, int type, const void* X,
               const void* W, int64_t T, int64_t rows, int64_t N, int64_t K, int64_t ldy) {
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(0);
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t rs[16]{};
    int got = 0;
    const bool ok =
        g_pin_lt != nullptr &&
        cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) rows, K) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) rows, ldy) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof ws_bytes) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulAlgoGetHeuristic(g_pin_lt, p.op, p.a, b, c, c, pref, 16, rs, &got) == CUBLAS_STATUS_SUCCESS;
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
    if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    cudaSetDevice(cur);
    int first = -1;
    for (int i = 0; ok && i < got && first < 0; i++) {
        int sp = 0;
        size_t ret = 0;
        if (rs[i].state == CUBLAS_STATUS_SUCCESS && rs[i].workspaceSize <= ws_bytes &&
            cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sp, sizeof sp, &ret) ==
                CUBLAS_STATUS_SUCCESS &&
            sp == 1)
            first = i;
    }
    (void) cudaGetLastError();
    if (first < 0 || std::memcmp(&rs[first].algo, &p.algo, sizeof p.algo) == 0) return -1;   // none, or the pinned one leads
    for (size_t j = 0; j < p.alts.size(); ++j)
        if (std::memcmp(&p.alts[j].algo, &rs[first].algo, sizeof rs[first].algo) == 0) return (int) j;
    Pinned::Alt a;
    a.algo = rs[first].algo;
    a.need_ws = rs[first].workspaceSize;
    a.same = same_bits(lt, st, ws, ws_bytes, p, a, type, X, W, T, N, K);
    if (!a.same)
        basalt::log::info("basalt", "prefill gemm: the algorithm cuBLAS ranks first for %lld rows of a %lld x %lld product does "
                                    "not give the pinned algorithm's bits, or could not be compared with it: it never runs",
                          (long long) rows, (long long) N, (long long) K);
    p.alts.push_back(a);
    return (int) p.alts.size() - 1;
}

// (Lapilli) An algorithm's cuBLASLt id and tile, for the log.
std::string algo_name(const cublasLtMatmulAlgo_t& a) {
    int id = -1, tile = -1;
    size_t ret = 0;
    (void) cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof id, &ret);
    (void) cublasLtMatmulAlgoConfigGetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof tile, &ret);
    char b[48];
    std::snprintf(b, sizeof b, "algorithm %d tile %d", id, tile);
    return b;
}

// (Lapilli) The algorithm a launch of T rows runs instead of the pinned one, decided at its width class's first launch.  The
// candidates: the algorithms cuBLAS ranks first (split-K 1) around the class, for its narrowest and its widest launches and
// for the widest launches of the classes on either side (a width's ranking is not always the best there: at 32768 rows the
// hyper-connections' 8192 x 256 product takes 2.3 ms with the algorithm cuBLAS ranks first at 16384 rows, 2.7 ms with its
// own first), those that give the pinned one's bits (note_first); class_pick keeps the fastest of those faster at both ends
// of the class.  true: `out` runs the launch.  A stream being captured decides nothing (the pinned algorithm runs, the class
// stays open).
bool width_choice(Pinned& p, cublasLtHandle_t lt, cudaStream_t st, uint8_t* ws, size_t ws_bytes, int type, const void* X,
                  const void* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, cublasLtMatmulAlgo_t& out) {
    const int64_t cls = width_class(T);
    std::lock_guard<std::mutex> lk(g_pin_mu);
    auto it = p.by_class.find(cls);
    if (it == p.by_class.end()) {
        if (capturing(st)) return false;
        std::vector<int> cand;   // indices into p.alts, the pinned bits each, once each
        for (const int64_t w : {cls / 2, cls / 2 + 1, cls, 2 * cls}) {
            const int j = w >= 1 ? note_first(p, lt, st, ws, ws_bytes, type, X, W, T, w, N, K, ldy) : -1;
            if (j >= 0 && p.alts[(size_t) j].same && std::find(cand.begin(), cand.end(), j) == cand.end()) cand.push_back(j);
        }
        std::vector<float> ms[2];
        int64_t ends[2] = {0, 0};
        const int pick = class_pick(lt, st, ws, ws_bytes, p, cand, type, X, W, Y, cls, T, N, K, ldy, ms, ends);
        if (!cand.empty() && ms[0][0] <= 0.0f) {
            basalt::log::info("basalt", "prefill gemm: %lld x %lld product, launches of %lld to %lld rows: the pinned algorithm "
                                        "(the timing failed; %d with its bits)",
                              (long long) N, (long long) K, (long long) (cls / 2 + 1), (long long) cls, (int) cand.size());
        } else if (!cand.empty()) {
            size_t show = 0;   // into cand: the chosen one, else the fastest at the narrowest end
            for (size_t i = 0; i < cand.size(); ++i)
                if (pick >= 0 ? cand[i] == pick : ms[0][i + 1] < ms[0][show + 1]) show = i;
            const std::string name = algo_name(p.alts[(size_t) cand[show]].algo);
            char wide[96] = "";
            if (ends[1] != ends[0] && ms[1][show + 1] > 0.0f)
                std::snprintf(wide, sizeof wide, ", over %lld rows %.1f us against %.1f us", (long long) ends[1],
                              (double) ms[1][show + 1] * 1000.0, (double) ms[1][0] * 1000.0);
            else if (ends[1] != ends[0] && ms[0][show + 1] <= ms[0][0] * kFasterBy)
                std::snprintf(wide, sizeof wide, ", not timed over %lld rows", (long long) ends[1]);
            if (pick >= 0)
                basalt::log::info("basalt", "prefill gemm: %lld x %lld product, launches of %lld to %lld rows: cuBLAS's %s (over "
                                            "%lld rows %.1f us against %.1f us pinned%s; %d with the pinned bits timed)",
                                  (long long) N, (long long) K, (long long) (cls / 2 + 1), (long long) cls, name.c_str(),
                                  (long long) ends[0], (double) ms[0][show + 1] * 1000.0, (double) ms[0][0] * 1000.0, wide,
                                  (int) cand.size());
            else
                basalt::log::info("basalt", "prefill gemm: %lld x %lld product, launches of %lld to %lld rows: the pinned "
                                            "algorithm (the fastest other, cuBLAS's %s, over %lld rows %.1f us against %.1f us "
                                            "pinned%s; %d with the pinned bits timed)",
                                  (long long) N, (long long) K, (long long) (cls / 2 + 1), (long long) cls, name.c_str(),
                                  (long long) ends[0], (double) ms[0][show + 1] * 1000.0, (double) ms[0][0] * 1000.0, wide,
                                  (int) cand.size());
        }
        (void) cudaGetLastError();
        it = p.by_class.emplace(cls, pick).first;
    }
    if (it->second < 0) return false;
    out = p.alts[(size_t) it->second].algo;
    return true;
}

}  // namespace

bool Gemm::prepare_handle(std::string& err) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || g_prepared[dev] != nullptr) return true;
    if (const cublasStatus_t s = cublasCreate(&g_prepared[dev]); s != CUBLAS_STATUS_SUCCESS) {
        g_prepared[dev] = nullptr;
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    return true;
}

Gemm::~Gemm() {
    const core::OnDevice od(device_);
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (lt_) cublasLtDestroy((cublasLtHandle_t) lt_);
    if (wh_) cudaFree(wh_);   // the FP16 images (Volta)
    if (xh_) cudaFree(xh_);
    if (counts_) cudaFree(counts_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (workspace_) cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    int dev = 0;
    cudaGetDevice(&dev);
    device_ = dev;
    if (dev >= 0 && dev < 16 && g_prepared[dev] != nullptr) {
        h = g_prepared[dev];
        g_prepared[dev] = nullptr;
    } else if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    // the main card's pinned algorithm runs through this handle; a peer takes it under --diag-main-card-bits
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
    f16_rows_.clear();   // other buffers may start where those rows lay
    kept_.start(false);
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    // every failure names the call and the real status, so "no VRAM" can be told from a broken install
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) device_ = dev;
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later).
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    ws_bytes_ = ws;
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}

// the two FP16 images, made at their first use and grown when a product needs more; false: keep BF16
bool Gemm::f16_images(int64_t w_elems, int64_t x_elems) {
    if (f16_failed_) return false;
    if (w_elems > wh_elems_) {
        if (wh_) cudaFree(wh_);
        wh_ = nullptr;
        wh_elems_ = 0;
        if (cudaMalloc(&wh_, (size_t) w_elems * 2) != cudaSuccess) { cudaGetLastError(); wh_ = nullptr; f16_failed_ = true; }
        else wh_elems_ = w_elems;
    }
    if (!f16_failed_ && x_elems > xh_elems_) {
        if (xh_) cudaFree(xh_);
        xh_ = nullptr;
        xh_elems_ = 0;
        if (cudaMalloc(&xh_, (size_t) x_elems * 2) != cudaSuccess) { cudaGetLastError(); xh_ = nullptr; f16_failed_ = true; }
        else xh_elems_ = x_elems;
    }
    if (f16_failed_) basalt::log::warn("basalt", "prefill gemm: no room for the FP16 images (Volta): the BF16 products stay on SIMT");
    return !f16_failed_;
}

// Where the image of a product's weights goes: the scratch, where it may still be (`ready`; if not, the caller converts W there next),
// or, when that is too small for it or holds W itself, memory of its own.
uint16_t* Gemm::w_image(const uint16_t* W, int64_t elems, bool& ready) {
    ready = false;
    const bool inside = W >= scratch_ && W < scratch_ + scratch_elems_;
    if (scratch_ != nullptr && elems <= scratch_elems_ && !inside) {
        const KeptWeights::Place p = kept_.of(W, elems, scratch_elems_);
        ready = p.ready;
        return scratch_ + p.at;
    }
    return f16_images(elems, 0) ? (uint16_t*) wh_ : nullptr;
}

bool Gemm::takes_f16_rows(int64_t w_elems) {
    if (!bf16_as_f16_here()) return false;
    return (scratch_ != nullptr && w_elems <= scratch_elems_) || f16_images(w_elems, 0);
}

void Gemm::keep_weights(bool keep) { kept_.start(keep); }

void Gemm::rows_at(const uint16_t* X, bool f16) {
    if (f16_rows_.set(X, f16)) return;
    basalt::log::error("basalt", "prefill gemm: too many buffers of FP16 rows");
    std::exit(1);
}

// (Lapilli, V100) Whether a launch of T rows of a shape takes the card's own kernel, on every such card (narrow_product_v70.hpp): the
// shapes of its sizes (`takes`) that cuBLAS has no one algorithm for, up to narrow_widest() rows.
bool Gemm::narrow(int64_t T, int64_t N, int64_t K, int64_t ldy, bool takes) const {
    if (!takes || narrow_widest() == 0 || !volta_here()) return false;
    Pinned& p = pinned(CUDA_R_16F, N, K, ldy, ws_bytes_);
    if (p.ok) return false;
    tell_unpinned(p, N, K, true);
    return T <= narrow_widest();
}

// The product on the FP16 images, W's at `wh`: X's rows are images too, or become some block by block. Rows that came as images
// (rows_at) take the same blocks: a shape with no pinned algorithm gets cuBLAS's choice for the launch's width, and its bits with
// it, unless the card has its own kernel for it. False when the blocks' images have no room: nothing was launched.
bool Gemm::image_product(const uint16_t* X, Rows rows, const uint16_t* wh, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                         float beta) {
    const bool one = rows == Rows::Whole || (rows == Rows::Image && beta == 0.0f && narrow(T, N, K, ldy, v70::narrow_takes(N, K, ldy)));
    const int64_t rb = one ? T : std::max<int64_t>(1, std::min<int64_t>(T, kF16RowElems / K));
    if (rows == Rows::Bf16 && !f16_images(0, rb * K)) return false;
    for (int64_t r0 = 0; r0 < T; r0 += rb) {
        const int64_t tb = std::min<int64_t>(rb, T - r0);
        const uint16_t* x = X + (size_t) r0 * (size_t) K;
        if (rows == Rows::Bf16) {
            bf16_to_f16(x, xh_, tb * K, stream_);
            x = (const uint16_t*) xh_;
        }
        f16(x, wh, Y + (size_t) r0 * (size_t) ldy, tb, N, K, ldy, beta);
    }
    return true;
}

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta, bool x_f16) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    const Rows rows = rows_of(X, x_f16);
    // Volta: the tensor cores, through FP16 images of W and of X's rows. X's room first: a place w_image gives is written at once.
    if (K > 0 && bf16_as_f16_here() && (rows != Rows::Bf16 || f16_images(0, std::min<int64_t>(T * K, kF16RowElems)))) {
        bool ready = false;
        if (uint16_t* const wh = w_image(W, N * K, ready); wh != nullptr) {
            if (!ready) bf16_to_f16(W, wh, N * K, stream_);
            if (image_product(X, rows, wh, Y, T, N, K, ldy, beta)) return;
        }
    }
    if (rows != Rows::Bf16) {   // the caller asked takes_f16_rows for these weights first
        basalt::log::error("basalt", "prefill gemm: FP16 rows for a product that has no FP16 image of its weights");
        std::exit(1);
    }
    product(CUDA_R_16BF, X, W, Y, T, N, K, ldy, beta, "cublasGemmEx");
}

void Gemm::product(int type, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                   float beta, const char* what) {
    const float alpha = 1.0f;
    if (lt_ != nullptr && pin_on() && (device_ == 0 || basalt::core::diagnostics().main_card_bits)) {
        // The shape's one algorithm, whatever this launch's width (#132).  A peer stage keeps its own cuBLAS choice
        // unless the diagnostic asks it to read with the main card's bits, as before.
        Pinned& p = pinned(type, N, K, ldy, ws_bytes_);
        if (p.ok && p.need_ws <= ws_bytes_) {
            const auto bc = pinned_layouts(p, type, N, K, T, ldy);
            cublasLtMatmulHeuristicResult_t chk{};
            // (Lapilli) the width class's algorithm when it has the pinned one's bits and is faster there; a width that
            // rejects it, or a status, leaves the launch to the pinned algorithm
            cublasLtMatmulAlgo_t alt{};
            if (bc.first != nullptr && beta == 0.0f && width_algo_on() &&
                width_choice(p, (cublasLtHandle_t) lt_, (cudaStream_t) stream_, (uint8_t*) workspace_, ws_bytes_, type, X, W,
                             Y, T, N, K, ldy, alt) &&
                cublasLtMatmulAlgoCheck((cublasLtHandle_t) lt_, p.op, p.a, bc.first, bc.second, bc.second, &alt, &chk) ==
                    CUBLAS_STATUS_SUCCESS &&
                chk.workspaceSize <= ws_bytes_ &&
                cublasLtMatmul((cublasLtHandle_t) lt_, p.op, &alpha, W, p.a, X, bc.first, &beta, Y, bc.second, Y, bc.second,
                               &alt, workspace_, ws_bytes_, (cudaStream_t) stream_) == CUBLAS_STATUS_SUCCESS)
                return;
            if (bc.first != nullptr &&
                cublasLtMatmulAlgoCheck((cublasLtHandle_t) lt_, p.op, p.a, bc.first, bc.second, bc.second, &p.algo, &chk) ==
                    CUBLAS_STATUS_SUCCESS) {
                ck(cublasLtMatmul((cublasLtHandle_t) lt_, p.op, &alpha, W, p.a, X, bc.first, &beta, Y, bc.second, Y, bc.second,
                                  &p.algo, workspace_, ws_bytes_, (cudaStream_t) stream_),
                   "cublasLtMatmul");
                return;
            }
            warn_width_fallback(p, T, N, K);
        }
        if (!p.ok) tell_unpinned(p, N, K, false);
    }
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    (cudaDataType_t) type, (int) K, X, (cudaDataType_t) type, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       what);
}

bool Gemm::hc_reads(const uint16_t* X, const uint16_t* down, float* lo, int64_t N, const uint16_t* inject, float* inj, int64_t T, int64_t K,
                    bool x_f16) {
    if (T <= 0 || rows_of(X, x_f16) == Rows::Bf16 || !bf16_as_f16_here() || workspace_ == nullptr) return false;
    const auto on = [](const void* p, uintptr_t bytes) { return reinterpret_cast<uintptr_t>(p) % bytes == 0; };
    if (!narrow(T, N, K, N, v70::narrow_streams_takes(N, K, ws_bytes_) && on(X, 16) && on(lo, 8) && on(workspace_, 16))) return false;
    basalt::kernels::Hc8View v, w;
    const bool copy = basalt::kernels::hc8_view(down, v) && v.owned;
    if (copy && (v.rows != N || v.cols != K || !on(v.q, 16))) return false;
    if (inject != nullptr && (!on(inject, 8) || !on(inj, 8) || (basalt::kernels::hc8_view(inject, w) && w.owned))) return false;
    if (counts_ == nullptr) {   // zero now, and left so by every launch
        void* c = nullptr;
        if (cudaMalloc(&c, v70::kNarrowCounts * sizeof(unsigned)) != cudaSuccess || cudaMemset(c, 0, v70::kNarrowCounts * sizeof(unsigned)) != cudaSuccess) {
            (void) cudaGetLastError();
            if (c != nullptr) cudaFree(c);
            return false;
        }
        counts_ = (unsigned*) c;
    }
    const uint16_t* rows = nullptr;
    if (!copy) {   // the bf16 matrix itself: cards that share the layers keep it
        bool ready = false;
        uint16_t* const image = w_image(down, N * K, ready);
        if (image == nullptr) return false;
        if (!ready) bf16_to_f16(down, image, N * K, stream_);
        rows = image;
    }
    const v70::NarrowCopy c{v.q, v.s, v.srow};
    v70::narrow_streams(X, copy ? &c : nullptr, rows, lo, inject, inj, T, N, K, workspace_, ws_bytes_, counts_, stream_);
    return true;
}

void Gemm::bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, bool x_f16) {
    if ((ldy <= 0 || ldy == N) && hc_reads(X, W, Y, N, nullptr, nullptr, T, K, x_f16)) return;
    basalt::kernels::Hc8View v;
    if (basalt::kernels::hc8_view(W, v) && v.owned) {
        if (v.rows != N || v.cols != K) {
            basalt::log::error("basalt", "prefill gemm: an 8-bit copy is %d x %d, the product wants %lld x %lld", v.rows,
                         v.cols, (long long) N, (long long) K);
            std::exit(1);
        }
        if (ldy <= 0) ldy = N;
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0 || scratch_ == nullptr) {
            basalt::log::error("basalt", "prefill gemm: no scratch for an 8-bit matrix (K=%lld)", (long long) K);
            std::exit(1);
        }
        // (Lapilli, V100) the copy's FP16 image in one pass, rather than its BF16 rows and then theirs
        const Rows as = rows_of(X, x_f16);
        const bool image = bf16_as_f16_here() && (as != Rows::Bf16 || f16_images(0, std::min<int64_t>(T * K, kF16RowElems)));
        uint16_t* const w = scratch_ + kept_.passing(rows * K, scratch_elems_);
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min<int64_t>(rows, N - r0);
            if (image) {
                basalt::kernels::hc8_dequant_f16(v, r0, n, w, stream_);
                if (image_product(X, as, w, Y + r0, T, n, K, ldy, 0.0f)) continue;
            }
            basalt::kernels::hc8_dequant_bf16(v, r0, n, w, stream_);
            bf16(X, w, Y + r0, T, n, K, ldy, 0.0f, x_f16);
        }
        return;
    }
    bf16(X, W, Y, T, N, K, ldy, 0.0f, x_f16);
}

const uint16_t* Gemm::bf16_rows(const uint16_t* W, int64_t N, int64_t K) {
    basalt::kernels::Hc8View v;
    if (!basalt::kernels::hc8_view(W, v) || !v.owned) return W;
    if (v.rows != N || v.cols != K || scratch_ == nullptr || N * K > scratch_elems_) return nullptr;
    uint16_t* const w = scratch_ + kept_.passing(N * K, scratch_elems_);
    basalt::kernels::hc8_dequant_bf16(v, 0, N, w, stream_);
    return w;
}

const uint16_t* Gemm::f16_rows(const uint16_t* W, int64_t N, int64_t K) {
    if (!bf16_as_f16_here() || scratch_ == nullptr || N * K > scratch_elems_) return nullptr;
    basalt::kernels::Hc8View v;
    const bool copy = basalt::kernels::hc8_view(W, v) && v.owned;
    if (copy && (v.rows != N || v.cols != K)) return nullptr;
    uint16_t* const w = scratch_ + kept_.passing(N * K, scratch_elems_);
    if (copy) basalt::kernels::hc8_dequant_f16(v, 0, N, w, stream_);
    else bf16_to_f16(W, w, N * K, stream_);
    return w;
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (beta == 0.0f && narrow(T, N, K, ldy, v70::narrow_takes(N, K, ldy) && v70::narrow_takes(v70::NarrowForm::F16, X, W, Y))) {
        const void* const w = W;
        v70::narrow_product(v70::NarrowForm::F16, X, &w, &Y, 1, T, N, K, ldy, stream_);
        return;
    }
    product(CUDA_R_16F, X, W, Y, T, N, K, ldy, beta, "cublasGemmEx f16");
}

// (Lapilli, V100) The tile of direct_product that runs this launch, on the Q8_0 blocks themselves; -1: the image's product does.  Up to
// kDirectRows rows the blocks' product takes less time than the conversion and the image's together; past them cuBLAS's wider tiles make up
// for the conversion.  A matrix whose image is there already, a second lane's, is multiplied by that.  A tile runs a shape once it has given
// the pinned algorithm's bits there, over the first rows of its first launch: on a second card too, they are the main card's.
int Gemm::direct_tile(const uint16_t* X, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    if (T <= 0 || T > kDirectRows || lt_ == nullptr || !q8_direct_on() || !volta_here() || kept_.holds(W_blocks, N * K)) return -1;
    const v70::DirectMatrix m{W_blocks, Y, N, ldy};
    const int tile = v70::direct_tile(v70::Blocks::Q8_0, &m, 1, T);
    if (!v70::direct_takes(tile, X, &m, 1, K)) return -1;
    Pinned& p = pinned(CUDA_R_16F, N, K, ldy, ws_bytes_);
    if (!p.ok || p.need_ws > ws_bytes_) return -1;
    {
        std::lock_guard<std::mutex> lk(g_pin_mu);
        p.direct.resize((size_t) v70::direct_tiles(), Pinned::Unknown);
        if (p.direct[(size_t) tile] != Pinned::Unknown) return p.direct[(size_t) tile] == Pinned::Same ? tile : -1;
    }
    const cudaStream_t st = (cudaStream_t) stream_;
    if (scratch_ == nullptr || N * K > scratch_elems_ || capturing(st)) return -1;   // no image to compare with: undecided
    const KeptWeights::Place at = kept_.of(W_blocks, N * K, scratch_elems_);
    uint16_t* const image = scratch_ + at.at;
    if (!at.ready) basalt::kernels::dequant_f16(8, W_blocks, 0, N, K, image, stream_);
    const bool same = same_rows((cublasLtHandle_t) lt_, st, (uint8_t*) workspace_, ws_bytes_, p.need_ws, p, CUDA_R_16F, X, image, T, N, K, [&](float* y, int64_t rows) {
        const v70::DirectMatrix some{W_blocks, y, N, N};
        v70::direct_product(tile, X, &some, 1, rows, K, stream_);
        return true;
    });
    basalt::log::info("basalt", "prefill gemm: %lld x %lld product, launches of up to %lld rows: %s (%s a block, compared over %lld rows)", (long long) N,
                      (long long) K, (long long) kDirectRows,
                      same ? "the Q8_0 blocks themselves, with the pinned algorithm's bits"
                           : "the fp16 image: the product on the Q8_0 blocks does not give its bits, or could not be compared",
                      v70::direct_tile_name(tile), (long long) std::min<int64_t>(T, kCompareRows));
    std::lock_guard<std::mutex> lk(g_pin_mu);
    p.direct[(size_t) tile] = same ? Pinned::Same : Pinned::Other;
    return same ? tile : -1;
}

void Gemm::native_pair(const uint16_t* X, int ggml_type, const void* const (&W)[2], float* const (&Y)[2], int64_t T, int64_t N, int64_t K) {
    bool takes = ggml_type == 8 && v70::narrow_takes(N, K, N) && 2 * N <= v70::kNarrowRows;
    for (int m = 0; m < 2; ++m) takes = takes && v70::narrow_takes(v70::NarrowForm::Q8_0, X, W[m], Y[m]);
    if (T > 0 && T < kNarrowImageRows && narrow(T, N, K, N, takes)) {
        v70::narrow_product(v70::NarrowForm::Q8_0, X, W, Y, 2, T, N, K, N, stream_);
        return;
    }
    for (int m = 0; m < 2; ++m) native(X, ggml_type, W[m], Y[m], T, N, K);
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta) {
    if (ldy <= 0) ldy = N;
    if (ggml_type == 8 && beta == 0.0f && T > 0 && (T < kNarrowImageRows || scratch_ == nullptr || N * K > scratch_elems_) &&
        narrow(T, N, K, ldy, v70::narrow_takes(N, K, ldy) && v70::narrow_takes(v70::NarrowForm::Q8_0, X, W_blocks, Y))) {
        v70::narrow_product(v70::NarrowForm::Q8_0, X, &W_blocks, &Y, 1, T, N, K, ldy, stream_);
        return;
    }
    if (ggml_type == 8 && beta == 0.0f)
        if (const int tile = direct_tile(X, W_blocks, Y, T, N, K, ldy); tile >= 0) {
            const v70::DirectMatrix m{W_blocks, Y, N, ldy};
            v70::direct_product(tile, X, &m, 1, T, K, stream_);
            return;
        }
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { basalt::log::error("basalt", "prefill gemm: scratch too small for K=%lld", (long long) K); std::exit(1); }
        (void) kept_.passing(scratch_elems_, scratch_elems_);   // the slices take all of it
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            basalt::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        return;
    }
    const KeptWeights::Place p = kept_.of(W_blocks, N * K, scratch_elems_);
    uint16_t* const w = scratch_ + p.at;
    if (!p.ready) basalt::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, w, stream_);
    f16(X, w, Y, T, N, K, ldy, beta);
}

}  // namespace basalt::prefill
