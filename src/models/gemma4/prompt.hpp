// src/models/gemma4/prompt.hpp - the prompt path of Gemma 4: a read of more rows than a decode window runs in chunks of up
// to kChunk rows, each one forward over chunk-wide row buffers. The projections and the MLP are W8A8 products on the FP8
// tensor cores (prefill/fp8_gemm.hpp), an NVFP4 MLP W4A4 on the FP4 tensor cores (prefill/fp4_dense.hpp), the router's scores one fp32 product over the chunk, the experts W4A4 (two FP4
// terms) on the FP4 block-scaled tensor cores grouped by expert and read in place (prefill/moe_fp4.hpp) with the GELU
// gate between the two products, the attention flash style over the caches (attn_prompt); the rest are the decode
// forward's kernels over all the rows. A full layer whose keys are its values has its keys rotated once a chunk into an fp16
// buffer the attention reads in place. A chunk leaves the caches as decode windows of the same tokens would: a window
// layer's ring holds the window and a chunk, so the chunk's keys go straight to their cells. A picture's rows take the place
// of the token embeddings and are read as one chunk whose window layers attend both ways among its rows.
// (Lapilli, V100) On a card without FP8 / FP4 tensor cores (fp8_cores()) the F8 matrices are Q8 (wgemm::Format::Q8Cols) and their
// products run on the FP16 tensor cores (prefill/q8_gemm.hpp), as the experts' do for a chunk of some rows (v70_experts_f16;
// the decode path's grouped kernels over the same blobs for fewer: v70_experts).
#pragma once

#include "basalt/kernels/moe_hgemm.hpp"   // (Lapilli, V100) v70_experts_f16's tiles
#include <memory>
#include "basalt/models/gemma4/kernels.hpp"
#include "models/gemma4/lora.hpp"   // (Lapilli) adapters

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::gemma4 {

class Gemma4Model;
struct Mat;            // (Lapilli, V100) v70_product's matrix (model.hpp)
struct LayerWeights;   // (Lapilli, V100) v70_experts' layer (model.hpp)
struct Geometry;

/// The prompt path's buffers, shared by the model's sessions (one read at a time), and its chunk forward.
class PromptPath {
public:
    ~PromptPath();
    bool init(const Gemma4Model& m, std::string& err);
    /// [vision] The buffers go back to the driver while a request's pictures are read (no chunk runs then: ENC comes between
    /// calls, each of which syncs its stream), and come back before the next chunk; `unpark` fails when the card no longer
    /// has their room.
    void park();
    bool unpark(std::string& err);
    /// Before a call's chunks (or picture), with experts: the experts' tables as the tier places them, the ones off the
    /// card in a staging that each layer's RAM experts are copied into while the layer before the one before it runs; `end`
    /// gives the staging back.
    bool begin(cudaStream_t st, std::string& err);
    void end();
    /// The device bytes init takes for a model of geometry `g`, MLP width `n_ff_pad` (NVFP4 or FP8), `context` positions and
    /// caches of `kv`; `mxfp8`: some layer's experts are MXFP8 (their buffers are carved too).
    static uint64_t bytes(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8);
    /// One chunk: `rows` (at most kChunk) tokens at positions pos0.. through every layer, their keys and values written to
    /// `caches` ([layer]); no head. Queued on `st`; `tokens` are host memory, staged before the call returns. `paced`: decode
    /// windows run beside it (PrefillRequest::beside): its layers go out a slice at a time against the step budget
    /// (model/beside.hpp), at most two slices in flight.
    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false);
    /// The stream a chunk read beside decode windows runs on (the greatest priority: the windows take what it leaves).
    cudaStream_t beside_stream() const { return beside_; }
    /// (Lapilli) The adapters the next chunks and pictures run with: the reading session's mix (kernels/lora.hpp; who[0] of -1,
    /// none: the chunk as before). False with `err` when the card has no room for their scratch.
    bool set_lora(const Gemma4Lora& lora, const basalt::kernels::lora::Mix& mix, std::string& err);
    /// One picture: its `rows` (at most kChunk) embedding rows (host [rows][n_embd]) at positions pos0.., as chunk() reads
    /// tokens but the rows as they are and the window layers' attention both ways among them.
    void picture(const float* emb, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st);

private:
    // positions pos0.. (and the tokens, when given) to the card
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    // the layers over the chunk's rows in x_, the positions staged
    void layers(int rows, int64_t pos0, bool span, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false);
    struct Carve;
    void layout(Carve& c, const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8);
    // layer l's RAM experts into staging buffer l % 2, once the layer that read it last is done
    void issue(int l);

    const Gemma4Model* m_ = nullptr;
    void* base_ = nullptr;
    // (Lapilli) the read's adapters: which of them (0: none), its mix staged a row each with the tokens, and their scratch
    const Gemma4Lora* lora_ = nullptr;
    uint8_t lora_mask_ = 0;
    basalt::kernels::lora::Mix lora_mix_{};
    LoraScratch lora_s_;
    int32_t* io_h_ = nullptr;          // pinned: tokens [kChunk], positions [kChunk]
    cudaEvent_t staged_ = nullptr;     // the last chunk's staging read
    int32_t* io_ = nullptr;            // device: the same
    float *x_ = nullptr, *tmp_ = nullptr, *mlp_ = nullptr, *xn_ = nullptr;   // [C][E]
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *qp_ = nullptr, *att_ = nullptr;
    float *g_ = nullptr, *u_ = nullptr;                                       // [C][n_ff_pad]
    void* act_ = nullptr;                                                     // FP8 activations
    // (Lapilli, V100) the F8 matrices as Q8 (Gemma4Model::q8_cols): the chunk's rows as int8 (prefill::q8::quantize), read by
    // the products of up to three matrices
    bool v70_ = false;
    void* v70_xq_ = nullptr;
    void v70_products(const Mat* const* w, float* const* y, int n, int64_t K, int rows, cudaStream_t st);
    // (Lapilli, V100) the experts without FP4 tensor cores: the decode path's grouped kernels (native_expert_grouped, the
    // GELU gate) over tabs_, kernels::kPlanMaxPairs pairs a call (moe_plan's bound): the chunk's normed rows as q8_1, a
    // call's groups (blob, first entry, count) and the kernels' scratch; carved only on such a card (null elsewhere)
    void* v70_xq8_ = nullptr;
    unsigned long long* v70_ptr_ = nullptr;
    int32_t *v70_start_ = nullptr, *v70_ng_ = nullptr;
    void* v70_scr_ = nullptr;
    void v70_experts(const LayerWeights& w, int l, int rows, cudaStream_t st);
    // (Lapilli, V100) and on the FP16 tensor cores (kernels/moe_hgemm.hpp): a chunk's tiles
    size_t v70_xq_bytes_ = 0;
    basalt::kernels::moe_hgemm::Tile* v70_tiles_ = nullptr;
    bool v70_experts_f16(const LayerWeights& w, int l, int rows, cudaStream_t st);
    void* a4m_ = nullptr;                                                     // an NVFP4 MLP's FP4 activations
    float* gsm_ = nullptr;                                                    // and their token scales [C]
    float *rlog_ = nullptr, *rw_ = nullptr;
    int32_t *ids_ = nullptr, *bounds_ = nullptr, *tok_ = nullptr, *dst_ = nullptr, *exp_ = nullptr;
    int32_t *tile_off_ = nullptr, *blk_off_ = nullptr;
    void* sort_scr_ = nullptr;
    void *a4x_ = nullptr, *a4h_ = nullptr;
    float *gsx_ = nullptr, *gsh_ = nullptr;
    void *mxx_ = nullptr, *mxh_ = nullptr;                                    // MXFP8 activation planes: tokens, H
    uint16_t* h16_ = nullptr;                                                 // H as fp16 [C k][n_ff_exp rounded up to 128]
    int32_t* mx_blk_ = nullptr;
    float* h_ = nullptr;                                                      // the experts' H [C k][n_ff_exp]
    float* ex_ = nullptr;                                                     // the experts' outputs [C k][E]
    void *k16_ = nullptr, *v16_ = nullptr;   // a full layer's keys (and an E4M3 cache's values) as fp16, [context][n_kv][hd]
    unsigned long long* tabs_ = nullptr;    // [layer][n_expert] each expert's blob for the products: its card slot or its staging
    // the staging of the experts off the card (begin .. end): two buffers of the most a layer has, a copy stream, and per
    // layer its RAM experts (staging index, host blob, bytes)
    struct Staged {
        int k;
        const uint8_t* host;
        uint64_t bytes;
    };
    std::vector<std::vector<Staged>> ram_;
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;                        // experts a buffer holds
    bool began_ = false;                     // begin ran (end gives the copies beside the homes back)
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {};
    cudaEvent_t pace_[2] = {};           // a paced chunk's last two slices
    cudaStream_t beside_ = nullptr;
};

}  // namespace basalt::models::gemma4
