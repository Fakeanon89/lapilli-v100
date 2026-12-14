// src/prefill/peer_share.cpp - multi-GPU: a second card's share of a prompt chunk's routed experts.
//
// Per layer the main card quantizes the activations into mapped host memory. A layer's experts are staged in groups of
// at most launch_experts, a new one also where the caller starts one (group i in staging buffer i % stage_bufs), each group's
// rows run in launches of at most launch_rows rows (launch j in buffer set j % bufs), and four streams carry them:
//   stage    (second card): a group's blobs into its staging buffer (copies device-to-device or over its own link, or
//                           the caller's staging); the first groups of a layer whose experts are known early start before
//                           its routing (`prepare`);
//   products (second card): gather the launch's rows out of mapped host memory, gate/up, the caller's step, down (or the
//                           caller's products);
//   out      (second card): copy the result rows into mapped host memory;
//   rows     (main card):   a kernel on a high-priority stream reads them into the caller's block. Neither the activations
//                           nor the rows queue behind the expert copies on a copy engine.
// Events order the reuse of each buffer, so no host thread waits; the host's per-layer tables alternate between two sets,
// which the caller's next-but-one layer may rewrite only after `join` (each layer starts after the main card's stream
// reached it).
#include "basalt/prefill/peer_share.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_v70.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

namespace basalt::prefill {
namespace {

// The main card quantizes a layer's activations this many rows at a time into its own memory and its copy engine moves
// them to the host: a kernel writing to mapped host memory would hold the main card's SMs for the whole transfer.
constexpr int64_t kQuantRows = 2048;
// (Lapilli) blocks of the kernel that reads the sums out of mapped host memory while the main card's other kernels run: enough to
// fill a x16 link, some 16 KB on their way, and no more. Every request past that waits in the card's memory system, and all the
// other kernels' behind it: beside 1,600 blocks a product took twice its time, a pass over memory four times.
constexpr int kReadBlocks = 16;
// (Lapilli) The activations cross two links on their way to the second card, the sums two on their way back: in up to this many
// parts, of kPartTokens tokens at least, the second link carries one while the first brings the next. Whole, each link waited for the
// other to be done. BASALT_PEER_PARTS sets the most (1: whole).
constexpr int kMaxParts = 8, kPartTokens = 64;
int link_parts(int n_tokens) {
    static const int most = [] {
        const char* e = std::getenv("BASALT_PEER_PARTS");
        return e != nullptr ? std::clamp(std::atoi(e), 1, kMaxParts) : kMaxParts;
    }();
    return std::clamp(n_tokens / kPartTokens, 1, most);
}

// the type a layer's activations cross for
int act_type(const PeerShare::Layer& L) { return L.v70 ? v70::kActType : L.gu_type; }

// the sums of `n` tokens as they cross: FP32, FP16 rows with a power of two each, or 10 bits a value
bool packed(const PeerShare::Dims& d) { return d.sums16 || d.sums10; }
size_t sums_bytes(const PeerShare::Dims& d, int n) {
    return (size_t) n * (d.sums10 ? kernels::b10_row_bytes(d.n_embd) : (size_t) d.n_embd * (d.sums16 ? 2 : 4) + (d.sums16 ? 4 : 0));
}
void pack_sums(const PeerShare::Dims& d, const float* acc, void* out, int n, void* s) {
    if (d.sums10) kernels::rows_to_b10(acc, out, n, d.n_embd, s);
    else kernels::rows_to_f16_scaled(acc, (uint16_t*) out, (float*) ((uint8_t*) out + (size_t) n * (size_t) d.n_embd * 2), n, d.n_embd, s);
}
void unpack_sums(const PeerShare::Dims& d, float* dst, const void* src, int n, void* s, int max_blocks) {
    if (d.sums10) kernels::rows_from_b10_mapped(dst, src, n, d.n_embd, s, max_blocks);
    else
        kernels::rows_from_f16_scaled_mapped(dst, src, (const float*) ((const uint8_t*) src + (size_t) n * (size_t) d.n_embd * 2), n, d.n_embd,
                                             s, max_blocks);
}

int64_t max_launches(const PeerShare::Dims& d) {
    // a launch closes at its rows, at its experts, or splits an expert: at most one launch more per expert
    return (d.max_rows + d.launch_rows - 1) / d.launch_rows + d.n_expert + 1;
}

// A long run's pieces, as their first tokens and the end: equal ones of at most `most` tokens, but for the first and the last,
// which are halves: the first sums leave sooner, and fewer are read after the last ones came.
std::vector<int> piece_cuts(int n_tokens, int most) {
    const int whole = (n_tokens + most - 1) / most, len = (n_tokens + whole - 1) / whole;
    std::vector<int> cut{0};
    for (int t = whole > 1 ? (len + 1) / 2 : len; t < n_tokens; t += len) cut.push_back(t);
    cut.push_back(n_tokens);
    return cut;
}

// The groups of `experts`: [first, end) runs of at most `per` experts, a new one also at an expert that starts one.
std::vector<std::pair<size_t, size_t>> cut_groups(const std::vector<PeerShare::Expert>& experts, int per) {
    std::vector<std::pair<size_t, size_t>> g;
    for (size_t i = 0; i < experts.size(); ++i)
        if (g.empty() || experts[i].group || i - g.back().first == (size_t) per) g.push_back({i, i + 1});
        else g.back().second = i + 1;
    return g;
}

}  // namespace

struct PeerShare::Impl {
    int main = -1, peer = -1;
    Dims d;
    std::vector<void*> dev_peer, host;
    // main card
    cudaStream_t s_main = nullptr, s_rows = nullptr;
    cudaEvent_t ev_x = nullptr, ev_xq = nullptr, ev_end = nullptr, ev_rows[kMaxBufs] = {};
    cudaEvent_t ev_x_part[kMaxParts] = {};      // a part of the activations is on the host
    // second card
    cudaStream_t s_stage = nullptr, s_prod = nullptr, s_out = nullptr;
    cudaEvent_t ev_xin = nullptr, ev_staged[kMaxBufs] = {}, ev_free[kMaxBufs] = {}, ev_done[kMaxBufs] = {}, ev_out[kMaxBufs] = {};
    cudaEvent_t ev_sums_part[kMaxParts] = {};   // a part of the sums is on the host
    uint8_t* stage[kMaxBufs] = {};
    void* xq[kMaxBufs] = {};
    void* hq = nullptr;
    float *gu = nullptr, *h = nullptr, *out[kMaxBufs] = {};
    void* act_dev = nullptr;                // second card: a copy of the layer's activations
    uint16_t* x16 = nullptr;                // (Lapilli, V100) and their fp16 values, for Layer::v70
    // the per-token sums' accumulator and the rows' weights (second card), its mapped copy and the weight tables (host),
    // and their order: sums done (second card), sums copied out (second card), sums read by the main card
    float *acc = nullptr, *w_dev = nullptr, *hacc = nullptr, *w_h[2] = {};
    cudaEvent_t ev_acc = nullptr, ev_acc_out = nullptr, ev_hacc_free = nullptr;
    void* acc16 = nullptr;   // the sums as they cross (sums_bytes, second card)
    // per launch, the tokens it touches and their rows in expert order (CSR), on the card and in two host sets
    int32_t *csr_dev = nullptr, *csr_h[2] = {};
    std::vector<int32_t> csr_cnt, csr_pos;   // the worker's scratch, one entry a token
    // the activations send_activations sent for the next run
    bool sent = false;
    int sent_tokens = 0, sent_type = -1;
    const float* sent_x = nullptr;
    int32_t *ident = nullptr, *tok_dev = nullptr, *bounds_dev = nullptr;
    std::unique_ptr<mmq::Context> ctx;
    // pinned, portable; the activations mapped too
    void* hxq = nullptr;
    void* dxq = nullptr;                    // main card: kQuantRows rows of q8_1 on their way to hxq
    float* hrows[kMaxBufs] = {};
    int32_t *tok_h[2] = {}, *bounds_h[2] = {};
    int set = 0;
    // (Lapilli) a long run's pieces (Dims::pieces) take these sets in turn. Set 0 is the buffers above, set 1 its own; the
    // events are theirs alone. On the second card: the tables, the activations and the sums as FP16 rows; on the host: the
    // activations and the sums
    struct PieceSet {
        void *hxq = nullptr, *act = nullptr, *acc16 = nullptr;
        float *hacc = nullptr, *w = nullptr;
        int32_t *tok = nullptr, *bounds = nullptr, *csr = nullptr;
        cudaEvent_t x_out = nullptr;      // main card: the activations are on the host
        cudaEvent_t x_in = nullptr;       // second card: the tables and the activations have arrived
        cudaEvent_t free = nullptr;       // second card: the products and the sums have read them
        cudaEvent_t sums = nullptr, sums_out = nullptr;   // second card: the sums are FP16 rows, are on the host
        cudaEvent_t sums_read = nullptr;  // main card: they are in the caller's rows
    } piece_set[2];
    uint64_t piece = 0;
    cudaStream_t s_in = nullptr;          // second card: what a piece reads, on its way while the one before is computed
    int32_t* piece_h[2] = {};             // the pieces' tables on the host, one a layer in turn
    // (Lapilli) A run in pieces and a whole one use set 0's buffers, each behind events of its own: the first of one kind waits
    // here until the last of the other is over.  A chunk's two halves alternate the two at every layer when only one of them is
    // longer than a piece; otherwise the runs of a chunk are all of one kind.  Over: its last rows read, and what was sent ahead for a layer
    // that then had no rows here (send_activations), which no run follows.
    bool in_pieces = false;
    bool settle(bool pieces, std::string& why) {
        if (pieces == in_pieces) return true;
        in_pieces = pieces;
        drain();   // its end is recorded
        cudaError_t e = cudaEventSynchronize(ev_end);
        if (e == cudaSuccess) e = cudaEventSynchronize(ev_xin);
        for (const PieceSet& q : piece_set)
            if (e == cudaSuccess && q.x_in != nullptr) e = cudaEventSynchronize(q.x_in);
        if (e != cudaSuccess) why = std::string("peer share: ") + cudaGetErrorString(e);
        return e == cudaSuccess;
    }
    uint64_t launch = 0, group = 0;
    cudaError_t err = cudaSuccess;          // the worker's last error, read after `drain`
    // groups of the next run staged by `prepare`: how many, the first one's number, its blobs
    int prepared = 0;
    uint64_t prepared_at = 0;
    std::vector<const uint8_t*> prepared_blobs;

    // The second card's calls are issued by a thread of its own: when its queues are full a call waits, and the main card's
    // thread must not.
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::function<void()>> jobs;
    bool busy = false, quit = false;

    void post(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs.push_back(std::move(f));
        }
        cv.notify_all();
    }
    void drain() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return jobs.empty() && !busy; });
    }
    void work() {
        cudaSetDevice(peer);
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || !jobs.empty(); });
                if (jobs.empty()) return;
                f = std::move(jobs.front());
                jobs.pop_front();
                busy = true;
            }
            f();
            {
                std::lock_guard<std::mutex> lk(mu);
                busy = false;
            }
            cv.notify_all();
        }
    }

    void note_err(cudaError_t e) {
        if (e != cudaSuccess && err == cudaSuccess) err = e;
    }
    void flush_stream(cudaStream_t s) {
        const cudaError_t q = cudaStreamQuery(s);
        if (q != cudaSuccess && q != cudaErrorNotReady) note_err(q);
    }

    // The bytes of one block column of n rows in q8_1: column kb's row r lies at block kb * n + r.
    size_t column_bytes(int n) const {
        const size_t kb = (size_t) mmq::q8_blocks(d.n_embd);
        return (mmq::q8_bytes(1, d.n_embd) - mmq::q8_bytes(0, d.n_embd)) / kb * (size_t) n;
    }
    // A layer's activations x [n][n_embd] in q8_1 into mapped host memory, on s_main, ev_xq behind them. (Lapilli) Rows that fit dxq
    // have the same layout there: they leave some columns at a time, each part with its event. Returns how many parts (1: whole).
    int x_out(const float* x, int n, int type, cudaError_t& e) {
        const auto take = [&](cudaError_t r) { if (e == cudaSuccess) e = r; };
        const size_t kb = (size_t) mmq::q8_blocks(d.n_embd), col = column_bytes(n), bb = col / (size_t) n;
        const int parts = n <= kQuantRows ? link_parts(n) : 1;
        for (int64_t r0 = 0; r0 < n; r0 += kQuantRows) {
            const int64_t nr = std::min<int64_t>(kQuantRows, n - r0);
            mmq::quantize(x + (size_t) r0 * (size_t) d.n_embd, nullptr, dxq, type, d.n_embd, d.n_embd, nr, s_main);
            take(cudaGetLastError());
            if (parts > 1) break;
            take(cudaMemcpy2DAsync((uint8_t*) hxq + (size_t) r0 * bb, col, dxq, (size_t) nr * bb, (size_t) nr * bb, kb,
                                   cudaMemcpyDeviceToHost, s_main));
        }
        for (int k = 0; parts > 1 && k < parts; ++k) {
            const size_t a = kb * (size_t) k / (size_t) parts * col, z = kb * (size_t) (k + 1) / (size_t) parts * col;
            take(cudaMemcpyAsync((uint8_t*) hxq + a, (const uint8_t*) dxq + a, z - a, cudaMemcpyDeviceToHost, s_main));
            take(cudaEventRecord(ev_x_part[k], s_main));
        }
        take(cudaEventRecord(ev_xq, s_main));
        const cudaError_t q = cudaStreamQuery(s_main);
        if (q != cudaErrorNotReady) take(q);
        return parts;
    }
    // Those n rows from the host into act_dev, each part once it is there. Issued by the second card's thread.
    void x_in(int n, int parts, cudaStream_t s) {
        const size_t kb = (size_t) mmq::q8_blocks(d.n_embd), col = column_bytes(n);
        for (int k = 0; k < parts; ++k) {
            const size_t a = kb * (size_t) k / (size_t) parts * col, z = kb * (size_t) (k + 1) / (size_t) parts * col;
            note_err(cudaStreamWaitEvent(s, parts > 1 ? ev_x_part[k] : ev_xq, 0));
            note_err(cudaMemcpyAsync((uint8_t*) act_dev + a, (const uint8_t*) hxq + a, z - a, cudaMemcpyHostToDevice, s));
        }
    }

    // (Lapilli) Rows [t0, t0 + n) of x in q8_1 to piece set q: from the main card to the host, then to the second card, each
    // once the rows its buffer held are read. Issued by the second card's thread.
    void send_piece(PieceSet& q, const float* x, int t0, int n, int type) {
        const size_t kb = (size_t) mmq::q8_blocks(d.n_embd);
        const size_t bb = (mmq::q8_bytes(1, d.n_embd) - mmq::q8_bytes(0, d.n_embd)) / kb;   // one block
        {
            const core::OnDevice od(main);
            note_err(cudaStreamWaitEvent(s_main, q.x_in, 0));
            for (int64_t r0 = 0; r0 < n; r0 += kQuantRows) {
                const int64_t nr = std::min<int64_t>(kQuantRows, n - r0);
                mmq::quantize(x + (size_t) (t0 + r0) * (size_t) d.n_embd, nullptr, dxq, type, d.n_embd, d.n_embd, nr, s_main);
                note_err(cudaMemcpy2DAsync((uint8_t*) q.hxq + (size_t) r0 * bb, (size_t) n * bb, dxq, (size_t) nr * bb,
                                           (size_t) nr * bb, kb, cudaMemcpyDeviceToHost, s_main));
            }
            note_err(cudaEventRecord(q.x_out, s_main));
            flush_stream(s_main);
        }
        const core::OnDevice od(peer);
        note_err(cudaStreamWaitEvent(s_in, q.free, 0));
        note_err(cudaStreamWaitEvent(s_in, q.x_out, 0));
        note_err(cudaMemcpyAsync(q.act, q.hxq, (size_t) n * bb * kb, cudaMemcpyHostToDevice, s_in));
        note_err(cudaEventRecord(q.x_in, s_in));
        flush_stream(s_in);
    }

    // Queues the copies of `blobs` into the staging buffer of group number `gi`, once the last group there is done.
    void stage_group(const Layer& L, const std::vector<std::pair<const uint8_t*, bool>>& blobs, uint64_t gi) {
        const int b = (int) (gi % (uint64_t) d.stage_bufs);
        const core::OnDevice od(peer);
        if (L.v70) {   // read in place
            note_err(cudaEventRecord(ev_staged[b], s_stage));
            return;
        }
        note_err(cudaStreamWaitEvent(s_stage, ev_free[b], 0));
        if (L.stage) {
            L.stage(blobs, stage[b], s_stage);
            note_err(cudaGetLastError());
        } else {
            for (size_t i = 0; i < blobs.size(); ++i)
                note_err(cudaMemcpyAsync(stage[b] + L.stride * i, blobs[i].first, L.blob_bytes,
                                         blobs[i].second ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, s_stage));
        }
        note_err(cudaEventRecord(ev_staged[b], s_stage));
        flush_stream(s_stage);
    }

    // The MMQ products of one launch, its rows gathered out of the layer's q8_1 activations.
    void products(const Layer& L, const Launch& l, int b, cudaStream_t ps) {
        if (L.v70) {
            v70::Group g;
            g.gu_type = L.gu_type;
            g.up_type = L.up_type;
            g.d_type = L.d_type;
            g.embd = (int) d.n_embd;
            g.ff = (int) d.n_ff;
            g.up_at = L.v70_up;
            g.down_at = L.v70_down;
            g.tail_at = L.v70_factors;
            for (int q = 0; q < l.n; ++q) g.add(l.blobs[q].first, l.bounds_host[q], l.bounds_host[q + 1] - l.bounds_host[q]);
            cudaStreamWaitEvent(ps, ev_out[b], 0);   // the last rows out of this buffer have left
            v70::experts(g, x16, l.tok, (uint16_t*) h, l.out, ps);
            return;
        }
        mmq::gather_q8(l.act, l.n_tokens, l.tok, xq[b], l.rows, d.n_embd, ps);
        mmq::Product p;
        p.w = l.stage + L.gu_stride * (size_t) l.q0;
        p.type = L.gu_type;
        p.w_rows = 2 * d.n_ff;
        p.w_cols = d.n_embd;
        p.expert_bytes = L.gu_stride;
        p.n = l.n;
        p.xq = xq[b];
        p.bounds = l.bounds;
        p.ids = ident;
        p.total_rows = l.rows;
        p.max_rows = l.max_rows;
        p.dst = gu;
        p.ld_dst = p.w_rows;
        if (L.up_type >= 0 && L.up_type != L.gu_type) {   // gate rows, then up rows of their own type
            p.w_rows = d.n_ff;
            ctx->run(p, ps);
            p.w = (const uint8_t*) p.w + L.up_at;
            p.type = L.up_type;
            p.dst = gu + d.n_ff;
        }
        ctx->run(p, ps);
        L.act(gu, h, l, ps);
        mmq::quantize(h, nullptr, hq, L.d_type, d.n_ff, d.n_ff, l.rows, ps);
        cudaStreamWaitEvent(ps, ev_out[b], 0);   // the last rows out of this buffer have left
        mmq::Product q = p;
        q.w = l.stage + L.down_off + L.d_stride * (size_t) l.q0;
        q.type = L.d_type;
        q.w_rows = d.n_embd;
        q.w_cols = d.n_ff;
        q.expert_bytes = L.d_stride;
        q.xq = hq;
        q.dst = l.out;
        q.ld_dst = d.n_embd;
        ctx->run(q, ps);
    }

    ~Impl() {
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                quit = true;
            }
            cv.notify_all();
            worker.join();
        }
        if (main >= 0) {
            const core::OnDevice od(main);
            for (cudaStream_t s : {s_main, s_rows})
                if (s) (void) cudaStreamQuery(s);
        }
        if (peer >= 0) {
            const core::OnDevice od(peer);
            for (cudaStream_t s : {s_stage, s_prod, s_out, s_in})
                if (s) (void) cudaStreamQuery(s);
            for (cudaStream_t s : {s_stage, s_prod, s_out, s_in})
                if (s) cudaStreamSynchronize(s);
        }
        if (main >= 0) {
            const core::OnDevice od(main);
            for (cudaStream_t s : {s_main, s_rows})
                if (s) cudaStreamSynchronize(s);
        }
        if (peer >= 0) {
            const core::OnDevice od(peer);
            for (cudaStream_t s : {s_stage, s_prod, s_out, s_in})
                if (s) cudaStreamDestroy(s);
            for (PieceSet& q : piece_set)
                for (cudaEvent_t e : {q.x_in, q.free, q.sums, q.sums_out})
                    if (e) cudaEventDestroy(e);
            if (ev_xin) cudaEventDestroy(ev_xin);
            for (cudaEvent_t e : {ev_acc, ev_acc_out})
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : ev_sums_part)
                if (e) cudaEventDestroy(e);
            for (int b = 0; b < kMaxBufs; ++b)
                for (cudaEvent_t e : {ev_staged[b], ev_free[b], ev_done[b], ev_out[b]})
                    if (e) cudaEventDestroy(e);
            ctx.reset();
            for (void* p : dev_peer) cudaFree(p);
        }
        if (main >= 0) {
            const core::OnDevice od(main);
            for (cudaStream_t s : {s_main, s_rows})
                if (s) cudaStreamDestroy(s);
            for (cudaEvent_t e : {ev_x, ev_xq, ev_end, ev_hacc_free})
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : ev_rows)
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : ev_x_part)
                if (e) cudaEventDestroy(e);
            for (PieceSet& q : piece_set)
                for (cudaEvent_t e : {q.x_out, q.sums_read})
                    if (e) cudaEventDestroy(e);
            if (dxq) cudaFree(dxq);
        }
        for (void* p : host) cudaFreeHost(p);
    }
};

PeerShare::PeerShare() = default;
PeerShare::~PeerShare() = default;

// The launches' buffer sets: with `combine` a launch's rows are summed behind its products on the same stream, so one set
// serves every launch (and no row crosses to the host).
static int row_sets(const PeerShare::Dims& d) { return d.combine ? 1 : d.bufs; }
// One piece's tables: the rows' tokens and weights, the launches' bounds, the rows by token (CSR), 4 bytes each.
static size_t piece_table(const PeerShare::Dims& d) {
    return (size_t) d.max_rows * 2 + (size_t) max_launches(d) * (size_t) (d.launch_experts + 1) + (size_t) (3 * d.max_rows + 16);
}

// The buffers in one place, so that the sizes `open` takes and the ones the plans count are the same.
template <class Peer, class Host>
static void layout(const PeerShare::Dims& d, Peer&& peer, Host&& host) {
    const int64_t R = d.launch_rows, G = max_launches(d);
    host(d.act_bytes);                                               // hxq
    for (int b = 0; b < d.stage_bufs; ++b) peer(d.group_bytes);     // stage
    for (int b = 0; b < row_sets(d); ++b) {
        peer(d.v70 ? 256 : mmq::q8_bytes(R, d.n_embd));              // xq
        peer((size_t) R * (size_t) d.n_embd * 4);                    // out
        if (!d.combine) host((size_t) R * (size_t) d.n_embd * 4);    // hrows
    }
    peer(d.v70 ? 256 : (size_t) R * (size_t) d.n_ff * 2 * 4);        // gu
    peer((size_t) R * (size_t) d.n_ff * 4);                          // h
    peer(d.v70 ? 256 : mmq::q8_bytes(R, d.n_ff));                    // hq
    peer((size_t) R * 4);                                            // ident
    peer(d.act_bytes);                                               // act_dev
    peer((size_t) d.max_tokens * (size_t) d.n_embd * 2);             // x16
    if (d.combine) {
        peer((size_t) d.max_tokens * (size_t) d.n_embd * 4);         // acc
        peer((size_t) d.max_rows * 4);                               // w_dev
        if (packed(d)) peer(sums_bytes(d, d.max_tokens));            // acc16
        peer((size_t) (3 * d.max_rows + 16) * 4);   // csr_dev (whether acc_fused or not)
    }
    peer((size_t) d.max_rows * 4);                                   // tok
    peer((size_t) G * (size_t) (d.launch_experts + 1) * 4);          // bounds
    for (int s = 0; s < 2; ++s) {
        host((size_t) d.max_rows * 4);                               // tok
        host((size_t) G * (size_t) (d.launch_experts + 1) * 4);      // bounds
    }
    if (d.combine) {
        host((size_t) d.max_tokens * (size_t) d.n_embd * 4);         // hacc
        for (int s = 0; s < 2; ++s) host((size_t) d.max_rows * 4);   // w_h
        for (int s = 0; s < 2; ++s) host((size_t) (3 * d.max_rows + 16) * 4);   // csr_h (whether acc_fused or not)
    }
    if (d.pieces > 1) {   // (Lapilli) piece_set[1], and the pieces' tables
        peer(d.act_bytes);                                                        // act
        peer(sums_bytes(d, d.max_tokens));                                        // acc16
        peer(piece_table(d) * 4);                                                 // w, tok, bounds, csr
        host(d.act_bytes);                                                        // hxq
        host(sums_bytes(d, d.max_tokens));                                        // hacc
        for (int s = 0; s < 2; ++s) host(piece_table(d) * 4 * (size_t) (d.pieces + 1));   // piece_h (piece_cuts)
    }
}

uint64_t PeerShare::peer_bytes(const Dims& d) {
    uint64_t sum = 0;
    layout(d, [&](size_t b) { sum += (b + 255) / 256 * 256; }, [](size_t) {});
    return sum;
}

uint64_t PeerShare::host_bytes(const Dims& d) {
    uint64_t sum = 0;
    layout(d, [](size_t) {}, [&](size_t b) { sum += b; });
    return sum;
}

bool PeerShare::open(int main_device, int peer_device, const Dims& d, std::string& err) {
    if (d.bufs < 2 || d.bufs > kMaxBufs || d.stage_bufs < 1 || d.stage_bufs > kMaxBufs) {
        err = "peer share: 2 or 3 launch buffers, 1 to 3 staging buffers";
        return false;
    }
    if (d.pieces > 1 && !(packed(d) && d.acc_fused)) {
        err = "peer share: pieces need the sums in FP16 or in 10 bits, a launch's rows summed in one kernel";
        return false;
    }
    auto m = std::make_unique<Impl>();
    m->d = d;
    if (d.combine) {
        m->csr_cnt.assign((size_t) d.max_tokens, 0);
        m->csr_pos.assign((size_t) d.max_tokens, 0);
    }
    bool ok = true;
    std::vector<void*> pv, hv;
    {
        m->peer = peer_device;
        const core::OnDevice od(peer_device);
        layout(d, [&](size_t b) {
            void* p = nullptr;
            if (ok && cudaMalloc(&p, b) == cudaSuccess) pv.push_back(p), m->dev_peer.push_back(p);
            else ok = false;
        }, [](size_t) {});
        ok = ok && cudaStreamCreateWithFlags(&m->s_stage, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&m->s_prod, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&m->s_out, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&m->ev_xin, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&m->ev_acc, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&m->ev_acc_out, cudaEventDisableTiming) == cudaSuccess;
        for (cudaEvent_t& e : m->ev_sums_part) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        for (int b = 0; ok && b < kMaxBufs; ++b)
            for (cudaEvent_t* e : {&m->ev_staged[b], &m->ev_free[b], &m->ev_done[b], &m->ev_out[b]})
                ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
        if (d.pieces > 1) {
            ok = ok && cudaStreamCreateWithFlags(&m->s_in, cudaStreamNonBlocking) == cudaSuccess;
            for (Impl::PieceSet& q : m->piece_set)
                for (cudaEvent_t* e : {&q.x_in, &q.free, &q.sums, &q.sums_out})
                    ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
        }
        if (ok) {
            size_t i = 0;
            for (int b = 0; b < d.stage_bufs; ++b) m->stage[b] = (uint8_t*) pv[i++];
            for (int b = 0; b < d.bufs; ++b) {
                if (b >= row_sets(d)) {   // every launch in set 0
                    m->xq[b] = m->xq[0];
                    m->out[b] = m->out[0];
                    continue;
                }
                m->xq[b] = pv[i++];
                m->out[b] = (float*) pv[i++];
            }
            m->gu = (float*) pv[i++];
            m->h = (float*) pv[i++];
            m->hq = pv[i++];
            m->ident = (int32_t*) pv[i++];
            m->act_dev = pv[i++];
            m->x16 = (uint16_t*) pv[i++];
            if (d.combine) {
                m->acc = (float*) pv[i++];
                m->w_dev = (float*) pv[i++];
                if (packed(d)) m->acc16 = pv[i++];
                m->csr_dev = (int32_t*) pv[i++];
            }
            m->tok_dev = (int32_t*) pv[i++];
            m->bounds_dev = (int32_t*) pv[i++];
            if (d.pieces > 1) {
                Impl::PieceSet &a = m->piece_set[0], &b = m->piece_set[1];
                a.act = m->act_dev; a.acc16 = m->acc16; a.w = m->w_dev; a.csr = m->csr_dev; a.tok = m->tok_dev; a.bounds = m->bounds_dev;
                b.act = pv[i++];
                b.acc16 = pv[i++];
                b.w = (float*) pv[i++];
                b.tok = (int32_t*) b.w + d.max_rows;
                b.bounds = b.tok + d.max_rows;
                b.csr = b.bounds + max_launches(d) * (d.launch_experts + 1);
            }
            m->ctx = std::make_unique<mmq::Context>();
            mmq::iota(m->ident, d.launch_rows, m->s_prod);
            ok = cudaStreamSynchronize(m->s_prod) == cudaSuccess;
        }
    }
    {
        m->main = main_device;
        const core::OnDevice od(main_device);
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        ok = ok && cudaStreamCreateWithFlags(&m->s_main, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithPriority(&m->s_rows, cudaStreamNonBlocking, hi) == cudaSuccess &&
             cudaEventCreateWithFlags(&m->ev_x, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&m->ev_xq, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&m->ev_end, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&m->ev_hacc_free, cudaEventDisableTiming) == cudaSuccess;
        for (int b = 0; ok && b < kMaxBufs; ++b) ok = cudaEventCreateWithFlags(&m->ev_rows[b], cudaEventDisableTiming) == cudaSuccess;
        for (cudaEvent_t& e : m->ev_x_part) ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        if (d.pieces > 1)
            for (Impl::PieceSet& q : m->piece_set)
                for (cudaEvent_t* e : {&q.x_out, &q.sums_read})
                    ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
        ok = ok && cudaMalloc(&m->dxq, mmq::q8_bytes(kQuantRows, d.n_embd)) == cudaSuccess;
        layout(d, [](size_t) {}, [&](size_t b) {
            void* p = nullptr;
            if (ok && cudaHostAlloc(&p, b, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess)
                hv.push_back(p), m->host.push_back(p);
            else ok = false;
        });
        if (ok) {
            size_t i = 0;
            m->hxq = hv[i++];
            for (int b = 0; b < row_sets(d) && !d.combine; ++b) m->hrows[b] = (float*) hv[i++];
            for (int s = 0; s < 2; ++s) {
                m->tok_h[s] = (int32_t*) hv[i++];
                m->bounds_h[s] = (int32_t*) hv[i++];
            }
            if (d.combine) {
                m->hacc = (float*) hv[i++];
                for (int s = 0; s < 2; ++s) m->w_h[s] = (float*) hv[i++];
                for (int s = 0; s < 2; ++s) m->csr_h[s] = (int32_t*) hv[i++];
            }
            if (d.pieces > 1) {
                m->piece_set[0].hxq = m->hxq;
                m->piece_set[0].hacc = m->hacc;
                m->piece_set[1].hxq = hv[i++];
                m->piece_set[1].hacc = (float*) hv[i++];
                for (int s = 0; s < 2; ++s) m->piece_h[s] = (int32_t*) hv[i++];
            }
        }
    }
    if (!ok) {
        (void) cudaGetLastError();
        err = "out of memory for the second card's prompt share";
        return false;
    }
    Impl* w = m.get();
    m->worker = std::thread([w] { w->work(); });
    m_ = std::move(m);
    return true;
}

void PeerShare::prepare(const Layer& L, const std::vector<Expert>& experts) {
    Impl& m = *m_;
    m.prepared = 0;
    m.prepared_at = m.group;
    m.prepared_blobs.clear();
    const std::vector<std::pair<size_t, size_t>> cut = cut_groups(experts, m.d.launch_experts);
    for (size_t k = 0; k < cut.size() && m.prepared < m.d.stage_bufs; ++k, ++m.prepared) {
        const auto [i0, i1] = cut[k];
        std::vector<std::pair<const uint8_t*, bool>> blobs;
        for (size_t i = i0; i < i1; ++i) {
            blobs.emplace_back(experts[i].blob, experts[i].on_peer);
            m.prepared_blobs.push_back(experts[i].blob);
        }
        const uint64_t gi = m.group++;
        Impl* w = &m;
        m.post([w, L, blobs = std::move(blobs), gi] { w->stage_group(L, blobs, gi); });
    }
}

bool PeerShare::run(const Layer& L, const float* x, int n_tokens, const std::vector<Expert>& experts, float* dst,
                    void* main_stream, std::string& err) {
    Impl& m = *m_;
    const Dims& d = m.d;
    const int prepared = m.prepared;
    m.prepared = 0;
    if (n_tokens > d.max_tokens && n_tokens <= longest_run() && prepared == 0)
        return run_pieces(L, x, n_tokens, experts, dst, main_stream, err);
    if (!m.settle(false, err)) return false;
    if ((!L.stage && !L.v70 && (L.blob_bytes > L.stride || L.stride * (size_t) d.launch_experts > d.group_bytes)) ||
        n_tokens > d.max_tokens) {
        err = "peer share: a layer does not fit the share's buffers";
        return false;
    }
    for (size_t i = 0; i < m.prepared_blobs.size() && prepared > 0; ++i)
        if (i >= experts.size() || experts[i].blob != m.prepared_blobs[i]) {
            err = "peer share: the experts differ from the prepared ones";
            return false;
        }
    if (d.combine)   // each row needs its weight
        for (const Expert& e : experts)
            if (e.n > 0 && e.w == nullptr) {
                err = "peer share: the sums need each row's weight";
                return false;
            }
    // the groups and their launches: this layer's table set, rows launch by launch in expert order
    const int s = m.set;
    m.set ^= 1;
    int32_t* tok = m.tok_h[s];
    int32_t* bounds = m.bounds_h[s];
    float* wt = d.combine ? m.w_h[s] : nullptr;
    int32_t* csr = d.acc_fused ? m.csr_h[s] : nullptr;
    struct Cut {
        int64_t r0 = 0, rows = 0, max_rows = 0;
        int b0 = 0, q0 = 0, n = 0;                    // its bounds in the table; its first expert in the group and how many
    };
    struct Group {
        size_t i0 = 0, i1 = 0;
        std::vector<Cut> launches;
    };
    std::vector<Group> groups;
    int64_t r = 0, nb = 0;
    const int64_t max_b = max_launches(d) * (d.launch_experts + 1);
    for (const auto& [i0, i1] : cut_groups(experts, d.launch_experts)) {
        Group g;
        g.i0 = i0;
        g.i1 = i1;
        // the group's rows, cut into launches of at most launch_rows rows
        Cut l;
        int k0 = 0;
        for (size_t i = g.i0; i < g.i1;) {
            const Expert& e = experts[i];
            if (l.n == 0) {
                if (nb + d.launch_experts + 1 > max_b) {
                    err = "peer share: too many launches";
                    return false;
                }
                l.r0 = r;
                l.b0 = (int) nb;
                l.q0 = (int) (i - g.i0);
                bounds[nb++] = 0;
            }
            const int take = (int) std::min<int64_t>(e.n - k0, d.launch_rows - l.rows);
            if (r + take > d.max_rows) {
                err = "peer share: more rows than the chunk has";
                return false;
            }
            std::copy_n(e.tok + k0, take, tok + r);
            if (wt) std::copy_n(e.w + k0, take, wt + r);
            r += take;
            l.rows += take;
            l.max_rows = std::max<int64_t>(l.max_rows, take);
            ++l.n;
            bounds[nb++] = (int32_t) l.rows;
            k0 += take;
            if (k0 == e.n) {
                ++i;
                k0 = 0;
            }
            if (l.rows == d.launch_rows || i == g.i1) {   // the launch is full, or the group ends
                if (l.rows > 0) g.launches.push_back(l);
                else nb = l.b0;
                l = Cut{};
            }
        }
        groups.push_back(std::move(g));
    }
    // the activations already sent by send_activations (the same bytes), if they are these.  (Lapilli) A lane sends none ahead (no
    // main_stream): those a layer without experts here left unread are not its own, even in the same buffer
    const bool sent = main_stream != nullptr && m.sent && m.sent_x == x && m.sent_tokens == n_tokens && m.sent_type == act_type(L);
    m.sent = false;
    int x_parts = 1;
    if (r > 0) {   // the layer's activations into mapped host memory, once the second card has read the last layer's
        const core::OnDevice od(m.main);
        cudaError_t me = cudaSuccess;
        auto take = [&](cudaError_t e) { if (e != cudaSuccess && me == cudaSuccess) me = e; };
        if (main_stream != nullptr) {
            take(cudaEventRecord(m.ev_x, (cudaStream_t) main_stream));
            take(cudaStreamWaitEvent(m.s_main, m.ev_x, 0));
            take(cudaStreamWaitEvent(m.s_rows, m.ev_x, 0));
        }
        if (!sent) {   // unless send_activations sent them
            take(cudaStreamWaitEvent(m.s_main, m.ev_xin, 0));
            x_parts = m.x_out(x, n_tokens, act_type(L), me);
        }
        const cudaError_t q = cudaStreamQuery(m.s_main);
        if (q != cudaSuccess && q != cudaErrorNotReady) take(q);
        if (me != cudaSuccess) {
            err = std::string("peer share: ") + cudaGetErrorString(me);
            return false;
        }
    }
    // the group numbers: the prepared ones, then new ones
    std::vector<uint64_t> nums;
    std::vector<std::vector<std::pair<const uint8_t*, bool>>> blobs(groups.size());
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        nums.push_back((int) gi < prepared ? m.prepared_at + gi : m.group++);
        if ((int) gi >= prepared)
            for (size_t i = groups[gi].i0; i < groups[gi].i1; ++i) blobs[gi].emplace_back(experts[i].blob, experts[i].on_peer);
    }
    Impl* w = &m;
    // (Lapilli) the activations' copy to the second card in one piece; BASALT_PEER_ACT_COPY=0 keeps upstream's row-by-row
    // reads from mapped host memory
    static const bool act_copy_on = [] {
        const char* e = std::getenv("BASALT_PEER_ACT_COPY");
        return !(e != nullptr && e[0] == '0');
    }();
    const bool act_copy = act_copy_on || L.v70;
    const int blocks = main_stream != nullptr ? 0 : kReadBlocks;   // (a chunk alone: the main card has little else to do by then)
    m.post([w, L, n_tokens, dst, r, nb, tok, bounds, wt, csr, prepared, act_copy, sent, blocks, x_parts, groups = std::move(groups), nums = std::move(nums),
            blobs = std::move(blobs)] {
        Impl& m = *w;
        const Dims& d = m.d;
        const cudaStream_t mr = m.s_rows, ps = m.s_prod, so = m.s_out;
        if (r > 0) {
            const core::OnDevice od(m.peer);
            m.note_err(cudaMemcpyAsync(m.tok_dev, tok, (size_t) r * 4, cudaMemcpyHostToDevice, ps));
            m.note_err(cudaMemcpyAsync(m.bounds_dev, bounds, (size_t) nb * 4, cudaMemcpyHostToDevice, ps));
            if (d.combine) {   // the weights, and the accumulator zeroed once the previous sums are copied out
                m.note_err(cudaMemcpyAsync(m.w_dev, wt, (size_t) r * 4, cudaMemcpyHostToDevice, ps));
                m.note_err(cudaStreamWaitEvent(ps, m.ev_acc_out, 0));
                m.note_err(cudaMemsetAsync(m.acc, 0, (size_t) n_tokens * (size_t) d.n_embd * 4, ps));
            }
            if (act_copy && !sent) m.x_in(n_tokens, x_parts, ps);   // the layer's activations, then gathered on the card (unless already sent)
            else m.note_err(cudaStreamWaitEvent(ps, m.ev_xq, 0));
            if (L.v70) v70::activations(m.act_dev, n_tokens, d.n_embd, m.x16, ps);
        }
        // each launch's tokens and their rows in expert order (CSR), copied once for the layer
        std::vector<std::pair<int32_t, int32_t>> csr_of;   // per launch, in issue order: its first token entry and how many
        if (csr != nullptr && r > 0) {
            const int64_t cap = d.max_rows;
            int32_t* ut = csr;
            int32_t* of = csr + cap;
            int32_t* ix = csr + 2 * cap + 1;
            int32_t nu = 0, nk = 0;
            for (const Group& g : groups)
                for (const Cut& l : g.launches) {
                    const int32_t u0 = nu;
                    for (int64_t rr = 0; rr < l.rows; ++rr) {
                        const int32_t t = tok[l.r0 + rr];
                        if (m.csr_cnt[(size_t) t]++ == 0) ut[nu++] = t;
                    }
                    for (int32_t u = u0; u < nu; ++u) {
                        const int32_t t = ut[u];
                        of[u] = nk;
                        m.csr_pos[(size_t) t] = nk;
                        nk += m.csr_cnt[(size_t) t];
                    }
                    for (int64_t rr = 0; rr < l.rows; ++rr) ix[m.csr_pos[(size_t) tok[l.r0 + rr]]++] = (int32_t) rr;
                    for (int32_t u = u0; u < nu; ++u) m.csr_cnt[(size_t) ut[u]] = 0;
                    csr_of.emplace_back(u0, nu - u0);
                }
            of[nu] = nk;
            const core::OnDevice od(m.peer);
            m.note_err(cudaMemcpyAsync(m.csr_dev, ut, (size_t) nu * 4, cudaMemcpyHostToDevice, ps));
            m.note_err(cudaMemcpyAsync(m.csr_dev + cap, of, (size_t) (nu + 1) * 4, cudaMemcpyHostToDevice, ps));
            m.note_err(cudaMemcpyAsync(m.csr_dev + 2 * cap + 1, ix, (size_t) nk * 4, cudaMemcpyHostToDevice, ps));
        }
        size_t launch_k = 0;   // the launch being issued (csr_of)
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const Group& g = groups[gi];
            if ((int) gi >= prepared) m.stage_group(L, blobs[gi], nums[gi]);
            const int sb = (int) (nums[gi] % (uint64_t) d.stage_bufs);
            const core::OnDevice od(m.peer);
            if (!g.launches.empty()) m.note_err(cudaStreamWaitEvent(ps, m.ev_staged[sb], 0));
            for (const Cut& l : g.launches) {
                const int b = (int) (m.launch++ % (uint64_t) d.bufs);
                Launch lv;
                lv.stage = m.stage[sb];
                lv.q0 = l.q0;
                lv.n = l.n;
                lv.tok = m.tok_dev + l.r0;
                lv.bounds = m.bounds_dev + l.b0;
                lv.bounds_host = bounds + l.b0;   // (Lapilli) the sums read them (Dims::combine)
                lv.rows = l.rows;
                lv.max_rows = l.max_rows;
                lv.act = act_copy ? m.act_dev : m.hxq;
                lv.blobs = blobs[gi].data() + l.q0;
                lv.n_tokens = n_tokens;
                lv.out = m.out[b];
                m.products(L, lv, b, ps);
                m.note_err(cudaGetLastError());
                m.note_err(cudaEventRecord(m.ev_done[b], ps));
                if (d.combine) {   // each expert's rows into the sums, in order, on this stream
                    if (csr != nullptr) {   // one kernel, each token's rows in expert order
                        const std::pair<int32_t, int32_t> cu = csr_of[launch_k];
                        kernels::accumulate_rows_csr(m.acc, m.out[b], m.w_dev + l.r0, m.csr_dev + cu.first,
                                                     m.csr_dev + d.max_rows + cu.first, m.csr_dev + 2 * d.max_rows + 1,
                                                     cu.second, d.n_embd, ps);
                    } else {
                        for (int q = 0; q < l.n; ++q) {
                            const int32_t a = lv.bounds_host[q], z = lv.bounds_host[q + 1];
                            kernels::accumulate_rows(m.acc, m.out[b] + (size_t) a * (size_t) d.n_embd, m.w_dev + l.r0 + a,
                                                     m.tok_dev + l.r0 + a, (int64_t) (z - a), d.n_embd, ps);
                        }
                    }
                    m.note_err(cudaGetLastError());
                    m.flush_stream(ps);
                    ++launch_k;
                    continue;
                }
                m.flush_stream(ps);
                // the rows out, once the main card has copied the last ones from there
                const size_t bytes = (size_t) l.rows * (size_t) d.n_embd * 4;
                m.note_err(cudaStreamWaitEvent(so, m.ev_done[b], 0));
                m.note_err(cudaStreamWaitEvent(so, m.ev_rows[b], 0));
                m.note_err(cudaMemcpyAsync(m.hrows[b], m.out[b], bytes, cudaMemcpyDeviceToHost, so));
                m.note_err(cudaEventRecord(m.ev_out[b], so));
                m.flush_stream(so);
                const core::OnDevice om(m.main);
                m.note_err(cudaStreamWaitEvent(mr, m.ev_out[b], 0));
                kernels::copy_from_mapped(dst + (size_t) l.r0 * (size_t) d.n_embd, m.hrows[b], (int64_t) (bytes / 4), mr);
                m.note_err(cudaGetLastError());
                m.note_err(cudaEventRecord(m.ev_rows[b], mr));
                m.flush_stream(mr);
            }
            // the staging buffer is free once the group's products are done (or at once, without rows)
            if (g.launches.empty()) {
                m.note_err(cudaEventRecord(m.ev_free[sb], m.s_stage));
                m.flush_stream(m.s_stage);
            } else {
                m.note_err(cudaEventRecord(m.ev_free[sb], ps));
                m.flush_stream(ps);
            }
        }
        if (d.combine && r > 0) {   // the sums, once a layer, into dst on the main card
            const core::OnDevice op(m.peer);
            if (packed(d)) pack_sums(d, m.acc, m.acc16, n_tokens, ps);   // fewer bytes on the link
            cudaEventRecord(m.ev_acc, ps);
            m.note_err(cudaStreamWaitEvent(so, m.ev_acc, 0));
            m.note_err(cudaStreamWaitEvent(so, m.ev_hacc_free, 0));   // the main card has read the previous sums
            // (Lapilli) whole rows of 10 bits a value: in parts (link_parts), one read while the next ones cross
            const int parts = d.sums10 ? link_parts(n_tokens) : 1;
            for (int k = 0; k < parts; ++k) {
                const int a = (int) ((int64_t) n_tokens * k / parts), n = (int) ((int64_t) n_tokens * (k + 1) / parts) - a;
                const size_t at = k > 0 ? sums_bytes(d, a) : 0;
                {
                    const core::OnDevice oq(m.peer);
                    m.note_err(cudaMemcpyAsync((uint8_t*) m.hacc + at, (const uint8_t*) (packed(d) ? m.acc16 : (const void*) m.acc) + at,
                                               sums_bytes(d, n), cudaMemcpyDeviceToHost, so));
                    m.note_err(cudaEventRecord(m.ev_sums_part[k], so));
                    if (k + 1 == parts) m.note_err(cudaEventRecord(m.ev_acc_out, so));
                }
                const core::OnDevice om(m.main);
                m.note_err(cudaStreamWaitEvent(mr, m.ev_sums_part[k], 0));
                float* const to = dst + (size_t) a * (size_t) d.n_embd;
                if (packed(d)) unpack_sums(d, to, (const uint8_t*) m.hacc + at, n, mr, blocks);
                else kernels::copy_from_mapped(to, m.hacc, (int64_t) n * d.n_embd, mr);
            }
            const core::OnDevice om(m.main);
            m.note_err(cudaEventRecord(m.ev_hacc_free, mr));
        }
        {   // the activations' host buffer is free once the layer's gathers are done
            const core::OnDevice op(m.peer);
            m.note_err(cudaEventRecord(m.ev_xin, ps));
            m.flush_stream(ps);
            m.note_err(cudaGetLastError());
        }
        const core::OnDevice od(m.main);
        m.note_err(cudaEventRecord(m.ev_end, mr));
        m.flush_stream(mr);
        m.note_err(cudaGetLastError());
    });
    return true;
}

// see peer_share.hpp
bool PeerShare::send_activations(int gu_type, const float* x, int n_tokens, void* main_stream) {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_PEER_EARLY_ACT");
        const char* c = std::getenv("BASALT_PEER_ACT_COPY");
        return !(e != nullptr && e[0] == '0') && !(c != nullptr && c[0] == '0');
    }();
    if (m_ == nullptr || !on) return false;
    Impl& m = *m_;
    const Dims& d = m.d;
    if (n_tokens <= 0 || n_tokens > longest_run()) return false;
    if (std::string why; !m.settle(n_tokens > d.max_tokens, why)) return false;   // (Lapilli) the buffers are the other kind's until then
    if (n_tokens > d.max_tokens) {   // (Lapilli) a long run: its first two pieces, one a set
        {
            const core::OnDevice od(m.main);
            m.note_err(cudaEventRecord(m.ev_x, (cudaStream_t) main_stream));
            m.note_err(cudaStreamWaitEvent(m.s_main, m.ev_x, 0));
        }
        m.sent = true;
        m.sent_x = x;
        m.sent_tokens = n_tokens;
        m.sent_type = gu_type;
        Impl* w = &m;
        m.post([w, x, n_tokens, gu_type] {
            const std::vector<int> cut = piece_cuts(n_tokens, w->d.max_tokens);
            for (int p = 0; p < 2 && p + 1 < (int) cut.size(); ++p)
                w->send_piece(w->piece_set[(w->piece + (uint64_t) p) & 1], x, cut[(size_t) p], cut[(size_t) p + 1] - cut[(size_t) p], gu_type);
        });
        return true;
    }
    int parts = 1;
    cudaError_t e = cudaSuccess;
    {
        const core::OnDevice od(m.main);
        cudaEventRecord(m.ev_x, (cudaStream_t) main_stream);
        cudaStreamWaitEvent(m.s_main, m.ev_x, 0);
        cudaStreamWaitEvent(m.s_main, m.ev_xin, 0);   // the second card has copied the last layer's
        parts = m.x_out(x, n_tokens, gu_type, e);
    }
    m.sent = true;
    m.sent_x = x;
    m.sent_tokens = n_tokens;
    m.sent_type = gu_type;
    Impl* w = &m;
    m.post([w, n_tokens, parts, e] {   // on the second card as soon as they are on the host; its products read act_dev
        Impl& m = *w;
        m.note_err(e);
        const core::OnDevice od(m.peer);
        m.x_in(n_tokens, parts, m.s_prod);
        m.note_err(cudaEventRecord(m.ev_xin, m.s_prod));   // the host copy is free again
        m.flush_stream(m.s_prod);
    });
    return true;
}

// (Lapilli) see Dims::pieces. Everything is issued by the second card's thread, the main card's copies and kernels of the share
// included, so each event is waited for only once it was recorded; the caller's thread goes on with the main card's own experts.
// The experts' tables are read until `join`.
bool PeerShare::run_pieces(const Layer& L, const float* x, int n_tokens, const std::vector<Expert>& experts, float* dst,
                           void* main_stream, std::string& err) {
    Impl& m = *m_;
    const Dims& d = m.d;
    if (!L.stage && !L.v70 && (L.blob_bytes > L.stride || L.stride * (size_t) d.launch_experts > d.group_bytes)) {
        err = "peer share: a layer does not fit the share's buffers";
        return false;
    }
    for (const Expert& e : experts)
        if (e.n > 0 && (e.w == nullptr || e.n > n_tokens)) {
            err = "peer share: the sums need each row's weight, and a token picks an expert once";
            return false;
        }
    if (!m.settle(true, err)) return false;
    // the first pieces' activations already sent by send_activations, if they are these (as in run)
    const bool sent = main_stream != nullptr && m.sent && m.sent_x == x && m.sent_tokens == n_tokens && m.sent_type == act_type(L);
    m.sent = false;
    if (main_stream != nullptr) {
        const core::OnDevice od(m.main);
        const cudaError_t e0 = cudaEventRecord(m.ev_x, (cudaStream_t) main_stream);
        const cudaError_t e1 = cudaStreamWaitEvent(m.s_main, m.ev_x, 0), e2 = cudaStreamWaitEvent(m.s_rows, m.ev_x, 0);
        for (const cudaError_t e : {e0, e1, e2})
            if (e != cudaSuccess) {
                err = std::string("peer share: ") + cudaGetErrorString(e);
                return false;
            }
    }
    int32_t* const tables = m.piece_h[m.set];
    m.set ^= 1;
    Impl* w = &m;
    m.post([w, L, x, sent, cut = piece_cuts(n_tokens, d.max_tokens), dst, tables, experts] {
        Impl& m = *w;
        const Dims& d = m.d;
        const cudaStream_t ps = m.s_prod, in = m.s_in, so = m.s_out, mr = m.s_rows;
        struct Group {
            std::vector<std::pair<const uint8_t*, bool>> blobs;
            int64_t r0 = 0, b0 = 0, rows = 0, max_rows = 0;
            int32_t u0 = 0, nu = 0;   // the tokens it touches (CSR)
        };
        std::vector<int> at(experts.size(), 0);   // each expert's first row of the pieces to come
        for (int p = 0; p + 1 < (int) cut.size(); ++p) {
            const int t0 = cut[(size_t) p], n = cut[(size_t) p + 1] - t0;
            Impl::PieceSet& q = m.piece_set[m.piece++ & 1];
            if (!sent || p >= 2) m.send_piece(q, x, t0, n, act_type(L));
            // the piece's rows, launch by launch in expert order: the tokens counted from the piece's first one
            float* const wt = (float*) (tables + (size_t) p * piece_table(d));
            int32_t* const tok = (int32_t*) wt + d.max_rows;
            int32_t* const bounds = tok + d.max_rows;
            int32_t* const ut = bounds + max_launches(d) * (d.launch_experts + 1);
            int32_t* const of = ut + d.max_rows;
            int32_t* const ix = ut + 2 * d.max_rows + 1;
            std::vector<Group> groups;
            int64_t r = 0, nb = 0;
            int32_t nu = 0, nk = 0;
            for (size_t i = 0; i < experts.size(); ++i) {
                const Expert& e = experts[i];
                const int a = at[i];
                int z = a;
                while (z < e.n && e.tok[z] < t0 + n) ++z;
                at[i] = z;
                if (z == a) continue;
                if (groups.empty() || (int) groups.back().blobs.size() == d.launch_experts || groups.back().rows + (z - a) > d.launch_rows) {
                    Group g;
                    g.r0 = r;
                    g.b0 = nb;
                    bounds[nb++] = 0;
                    groups.push_back(std::move(g));
                }
                Group& g = groups.back();
                for (int k = a; k < z; ++k) tok[r + k - a] = e.tok[k] - t0;
                std::copy_n(e.w + a, z - a, wt + r);
                r += z - a;
                g.rows += z - a;
                g.max_rows = std::max<int64_t>(g.max_rows, z - a);
                g.blobs.emplace_back(e.blob, e.on_peer);
                bounds[nb++] = (int32_t) g.rows;
            }
            for (Group& g : groups) {   // each launch's tokens and their rows in expert order
                g.u0 = nu;
                for (int64_t rr = 0; rr < g.rows; ++rr) {
                    const int32_t t = tok[g.r0 + rr];
                    if (m.csr_cnt[(size_t) t]++ == 0) ut[nu++] = t;
                }
                g.nu = nu - g.u0;
                for (int32_t u = g.u0; u < nu; ++u) {
                    const int32_t t = ut[u];
                    of[u] = nk;
                    m.csr_pos[(size_t) t] = nk;
                    nk += m.csr_cnt[(size_t) t];
                }
                for (int64_t rr = 0; rr < g.rows; ++rr) ix[m.csr_pos[(size_t) tok[g.r0 + rr]]++] = (int32_t) rr;
                for (int32_t u = g.u0; u < nu; ++u) m.csr_cnt[(size_t) ut[u]] = 0;
            }
            of[nu] = nk;
            {
                const core::OnDevice od(m.peer);
                // the tables, behind the activations (send_piece, which waited for the products that read this set)
                const auto up = [&](void* to, const void* from, size_t bytes) {
                    if (bytes > 0) m.note_err(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, in));
                };
                up(q.w, wt, (size_t) r * 4);
                up(q.tok, tok, (size_t) r * 4);
                up(q.bounds, bounds, (size_t) nb * 4);
                up(q.csr, ut, (size_t) nu * 4);
                up(q.csr + d.max_rows, of, (size_t) (nu + 1) * 4);
                up(q.csr + 2 * d.max_rows + 1, ix, (size_t) nk * 4);
                m.note_err(cudaEventRecord(q.x_in, in));
                m.flush_stream(in);
                // the products, each launch's rows into the sums
                m.note_err(cudaMemsetAsync(m.acc, 0, (size_t) n * (size_t) d.n_embd * 4, ps));
                m.note_err(cudaStreamWaitEvent(ps, q.x_in, 0));
                if (L.v70 && r > 0) v70::activations(q.act, n, d.n_embd, m.x16, ps);
                for (const Group& g : groups) {
                    const uint64_t gi = m.group++;
                    m.stage_group(L, g.blobs, gi);
                    const int sb = (int) (gi % (uint64_t) d.stage_bufs);
                    m.note_err(cudaStreamWaitEvent(ps, m.ev_staged[sb], 0));
                    Launch lv;
                    lv.stage = m.stage[sb];
                    lv.n = (int) g.blobs.size();
                    lv.tok = q.tok + g.r0;
                    lv.bounds = q.bounds + g.b0;
                    lv.bounds_host = bounds + g.b0;
                    lv.rows = g.rows;
                    lv.max_rows = g.max_rows;
                    lv.act = q.act;
                    lv.blobs = g.blobs.data();
                    lv.n_tokens = n;
                    lv.out = m.out[0];
                    m.products(L, lv, 0, ps);
                    m.note_err(cudaGetLastError());
                    m.note_err(cudaEventRecord(m.ev_free[sb], ps));
                    kernels::accumulate_rows_csr(m.acc, m.out[0], q.w + g.r0, q.csr + g.u0, q.csr + d.max_rows + g.u0,
                                                 q.csr + 2 * d.max_rows + 1, g.nu, d.n_embd, ps);
                    m.note_err(cudaGetLastError());
                    m.flush_stream(ps);
                }
                m.note_err(cudaEventRecord(q.free, ps));
                // the piece's sums to the host, once the ones this buffer held have left it
                m.note_err(cudaStreamWaitEvent(ps, q.sums_out, 0));
                pack_sums(d, m.acc, q.acc16, n, ps);
                m.note_err(cudaGetLastError());
                m.note_err(cudaEventRecord(q.sums, ps));
                m.flush_stream(ps);
                m.note_err(cudaStreamWaitEvent(so, q.sums, 0));
                m.note_err(cudaStreamWaitEvent(so, q.sums_read, 0));
                m.note_err(cudaMemcpyAsync(q.hacc, q.acc16, sums_bytes(d, n), cudaMemcpyDeviceToHost, so));
                m.note_err(cudaEventRecord(q.sums_out, so));
                m.flush_stream(so);
            }
            const core::OnDevice od(m.main);
            m.note_err(cudaStreamWaitEvent(mr, q.sums_out, 0));
            unpack_sums(d, dst + (size_t) t0 * (size_t) d.n_embd, q.hacc, n, mr, kReadBlocks);
            m.note_err(cudaGetLastError());
            m.note_err(cudaEventRecord(q.sums_read, mr));
            m.flush_stream(mr);
        }
        const core::OnDevice od(m.main);
        m.note_err(cudaEventRecord(m.ev_end, mr));
        m.flush_stream(mr);
        m.note_err(cudaGetLastError());
    });
    return true;
}

bool PeerShare::combines() const { return m_ != nullptr && m_->d.combine; }
int PeerShare::longest_run() const { return m_ == nullptr ? 0 : m_->d.max_tokens * std::max(1, m_->d.pieces); }

void PeerShare::wait_activations(void* stream) const {
    if (m_ == nullptr) return;
    const core::OnDevice od(m_->main);
    cudaStreamWaitEvent((cudaStream_t) stream, m_->ev_xq, 0);
}

bool PeerShare::join(void* stream, std::string& err) {
    m_->drain();
    if (m_->err != cudaSuccess) {
        const cudaError_t e = m_->err;
        m_->err = cudaSuccess;
        err = std::string("peer share: ") + cudaGetErrorString(e);
        return false;
    }
    const core::OnDevice od(m_->main);
    const cudaError_t we = cudaStreamWaitEvent((cudaStream_t) stream, m_->ev_end, 0);
    if (we != cudaSuccess) {
        err = std::string("peer share: ") + cudaGetErrorString(we);
        return false;
    }
    return true;
}

}  // namespace basalt::prefill
