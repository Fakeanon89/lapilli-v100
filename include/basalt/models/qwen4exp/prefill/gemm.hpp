// include/basalt/models/qwen4exp/prefill/gemm.hpp - the batched projections of prompt processing.
//
// Every projection of a chunk of T tokens is Y[T, N] = X[T, K] . W[N, K]^T with W row-major (the GGUF / pack layout)
// and FP32 outputs.  Weights are BF16 on the device - either already (the pack's BF16 tensors) or dequantized from
// their native GGUF blocks into a reusable scratch (`dequant_bf16`) right before the product - and activations are
// rounded to BF16, which is also what llama.cpp's batched CUDA path does.  Tensor-core GEMM through cuBLAS.  On the main
// card each product runs one cublasLt algorithm chosen per weight shape (not per row count) with split-K 1, so a token's
// bits do not depend on how many rows share its launch (#132).  A card other than the main one (a prompt stage, a
// split's later stage) runs the same algorithm under --diag-main-card-bits: a thin product's split of K follows the
// card's SMs, and the stage must then read a prompt with the main card's bits.
#pragma once

#include "basalt/models/qwen4exp/prefill/kept_weights.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::prefill {

class Gemm {
public:
    Gemm() = default;
    ~Gemm();
    Gemm(const Gemm&) = delete;
    Gemm& operator=(const Gemm&) = delete;

    /// Creates the current device's cuBLAS handle ahead of the first `init_external` there, which then takes it. A
    /// server calls this before sizing the expert cache so the handle's device memory is already out of the free
    /// figure the cache is sized from.
    static bool prepare_handle(std::string& err);

    /// `scratch_elems`: BF16 elements of the dequantization scratch (the largest weight dequantized at once).
    bool init(void* stream, int64_t scratch_elems, std::string& err);
    /// The same with caller-owned device buffers (the prompt path borrowing expert-cache slots).
    bool init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                       std::string& err);

    /// Y[T, N] (fp32, row stride ldy) = X[T, K] (bf16, row-major) . W[N, K]^T (bf16, row-major).  `beta` = 1 adds.
    /// (Lapilli) `x_f16`: X already holds the FP16 image of its BF16 rows (f16_from_bf16), see takes_f16_rows and rows_at.
    void bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
              float beta = 0.0f, bool x_f16 = false);
    /// (Lapilli, V100) This card computes the BF16 products on FP16 images, and the image of weights of `w_elems` has its
    /// room: rows written as FP16 images in the first place spare a copy before every product that reads them.
    bool takes_f16_rows(int64_t w_elems);
    /// (Lapilli) The rows just written at `X` are FP16 images, or BF16 again: the products that read them from there follow, so
    /// only the kernel that wrote them has to know. Forgotten when the caller's buffers move (rebind).
    void rows_at(const uint16_t* X, bool f16);
    /// (Lapilli) The weights converted from here on are a new set (KeptWeights::start): with `keep`, a product that asks again for
    /// one of them reads the values the first one made.  Off until asked for, and again when the buffers move (rebind).
    void keep_weights(bool keep);

    /// `bf16`, or, when W is an 8-bit copy standing for a BF16 matrix that is not
    /// in VRAM (hc_fused.hpp), the same product with W's row slices dequantized to BF16 in the scratch.
    void bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
                bool x_f16 = false);

    /// (Lapilli, V100) A hyper-connection's two reads of the rows X [T, K] (FP16 images), in one launch: lo [T, N] by its low-rank matrix
    /// (BF16, or the 8-bit copy that stands for it), as bf16_w gives it, and, with `inject` (BF16 [4, K]), inj [T, 4].  False: another
    /// card, or other sizes; nothing was launched, and bf16_w computes the one, bf16 the other.
    bool hc_reads(const uint16_t* X, const uint16_t* down, float* lo, int64_t N, const uint16_t* inject, float* inj, int64_t T, int64_t K,
                  bool x_f16 = false);

    /// W [N, K] as BF16 rows for a kernel of the caller's own, the values `bf16_w` multiplies by: W itself, or its 8-bit
    /// copy dequantized into the scratch (valid until the next product that uses the scratch).  nullptr: the
    /// scratch cannot hold the N rows at once.
    const uint16_t* bf16_rows(const uint16_t* W, int64_t N, int64_t K);
    /// (Lapilli, V100) The same rows as FP16 images, always in the scratch, for a kernel that multiplies by those (gr_up_mix_v70).
    /// nullptr on another card, or when the scratch is too small.
    const uint16_t* f16_rows(const uint16_t* W, int64_t N, int64_t K);

    /// Y = X . W^T with both in FP16 (bits).
    void f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
             float beta = 0.0f);

    /// W given as native GGUF blocks of `ggml_type`, dequantized to FP16 in the scratch, X in FP16.  (Lapilli, V100) Q8_0 blocks are
    /// read by the product itself, with the same bits, at the widths where that takes less time (direct_product_v70.hpp).
    void native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                int64_t ldy = 0, float beta = 0.0f);

    /// `native` by two matrices of one type and size, which read the same rows: in one launch where that can be.
    void native_pair(const uint16_t* X, int ggml_type, const void* const (&W_blocks)[2], float* const (&Y)[2], int64_t T, int64_t N, int64_t K);

    /// Caller-owned buffers only: the scratch and workspace moved (the prompt path laid its buffers out again).
    void rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes);

    uint16_t* scratch() const { return scratch_; }
    int64_t scratch_elems() const { return scratch_elems_; }
    void* stream() const { return stream_; }

private:
    /// Y = op(W)^T . X in cuBLAS's column-major view, W and X of `type` (CUDA_R_16BF or CUDA_R_16F).
    void product(int type, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                 float beta, const char* what);

    void* handle_ = nullptr;
    void* lt_ = nullptr;          ///< off the main card: the cublasLt handle the main card's algorithms run through
    size_t ws_bytes_ = 0;
    void* stream_ = nullptr;
    uint16_t* scratch_ = nullptr;
    int64_t scratch_elems_ = 0;
    void* workspace_ = nullptr;
    bool external_ = false;
    // the FP16 images of a BF16 product's W (whole) and X (row blocks) on a Volta card. W's goes to the scratch when it holds it;
    // these are made only for a product that has no such room, or rows that came as BF16.
    void* wh_ = nullptr;
    void* xh_ = nullptr;
    int64_t wh_elems_ = 0, xh_elems_ = 0;
    bool f16_failed_ = false;
    bool narrow(int64_t T, int64_t N, int64_t K, int64_t ldy, bool takes) const;
    unsigned* counts_ = nullptr;   // hc_reads: the streams done of each tile of a launch
    int direct_tile(const uint16_t* X, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy);
    bool f16_images(int64_t w_elems, int64_t x_elems);
    uint16_t* w_image(const uint16_t* W, int64_t elems, bool& ready);
    enum class Rows { Bf16, Image, Whole };   // X as BF16; as images, in the launches BF16 rows take; as images, in one launch
    bool image_product(const uint16_t* X, Rows rows, const uint16_t* wh, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, float beta);
    Rows rows_of(const uint16_t* X, bool x_f16) const { return x_f16 ? Rows::Whole : f16_rows_.has(X) ? Rows::Image : Rows::Bf16; }
    F16Rows f16_rows_;   // rows_at
    KeptWeights kept_;   // keep_weights: what the scratch holds
    int device_ = -1;
};



}  // namespace basalt::prefill
