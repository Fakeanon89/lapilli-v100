// src/models/qwen4exp/serve/prompt_read.cpp - how Flash-Next lends the prompt path its buffers: slots of the expert cache, or
// memory of its own, and gives them back.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "prompt_read.hpp"
#include "slot_read.hpp"
#include "basalt/prefill/chunk_plan.hpp"

#include <cstdlib>   // (Lapilli) getenv, atoi, atoll
#include <system_error>

namespace basalt::models::qwen4exp::serve {

namespace {
// The ring depth of a read laid out for an idle card: deeper than any chunk needs, so the layout takes its own.
constexpr int kFullRing = 1 << 20;

// The main card's side of a loan's return: the copies on a stream of their own, an event behind each batch.
class LoanCard final : public LoanCopies {
public:
    LoanCard(basalt::core::ExpertCache& cache, int64_t n_expert) : cache_(cache), n_expert_(n_expert) {}
    ~LoanCard() override {
        const basalt::core::OnDevice on(0);
        for (cudaEvent_t e : events_) cudaEventDestroy(e);
        if (stream_ != nullptr) cudaStreamDestroy(stream_);
    }
    cudaStream_t stream() const { return stream_; }

    /// The stream, and an event for each of `batches`; kept for the next returns.
    bool ready(size_t batches, std::string& err) {
        const basalt::core::OnDevice on(0);
        if (stream_ == nullptr && !ok(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), err)) {
            stream_ = nullptr;
            return false;
        }
        while (events_.size() < batches) {
            cudaEvent_t e = nullptr;
            if (!ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync), err)) return false;
            events_.push_back(e);
        }
        return true;
    }

    bool attach(std::string& err) override { return ok(cudaSetDevice(0), err); }
    bool copy(const LentEntry& entry, const uint8_t* blob, std::string& err) override {
        const size_t bytes = (size_t) basalt::kernels::cpu::expert_layout().blob_size(entry.first / n_expert_, entry.first % n_expert_);
        return ok(cudaMemcpyAsync(cache_.device_slot(entry.second), blob, bytes, cudaMemcpyHostToDevice, stream_), err);
    }
    bool mark(size_t batch, std::string& err) override { return ok(cudaEventRecord(events_[batch], stream_), err); }
    LoanEvent landed(size_t batch, std::string& err) override {
        const cudaError_t status = cudaEventQuery(events_[batch]);
        if (status == cudaErrorNotReady) return LoanEvent::Pending;
        return ok(status, err) ? LoanEvent::Landed : LoanEvent::Failed;
    }
    bool wait(size_t batch, std::string& err) override { return ok(cudaEventSynchronize(events_[batch]), err); }
    void drain() override {
        std::string err;   // the return's own error is the first one
        (void) ok(cudaStreamSynchronize(stream_), err);
    }

private:
    static bool ok(cudaError_t status, std::string& err) {
        if (status == cudaSuccess) return true;
        err = cudaGetErrorString(status);
        (void) cudaGetLastError();
        return false;
    }

    basalt::core::ExpertCache& cache_;
    int64_t n_expert_;
    cudaStream_t stream_ = nullptr;
    std::vector<cudaEvent_t> events_;
};
}  // namespace

// The slots are lent just before the batched read. The synchronous return covers the paths that require the
// whole cache before their next window.
// Every participant gives its loan back here: the rows it lent are refilled into the same slots from the
// arena, the residency table is restored, and one upload puts it on every device.  A stage refills through
// its own cache and its own device - a slot refilled into the wrong cache would leave that stage's cache
// holding an expert it does not own, which is silent and produces plausible tokens.
// (split in two halves so a layer split can queue every stage's copies before it waits for any)
bool PromptRead::refill_issue(PfPart& p, std::string& e, bool assign) {
    const basalt::core::OnDevice on(p.dev);
    for (const auto& [i, slot] : p.lent) {   // queued, one wait
        const uint8_t* b = rt_.srcp->blob(i / rt_.g.n_expert, i % rt_.g.n_expert);
        const int64_t nb = (int64_t) basalt::kernels::cpu::expert_layout().blob_size(i / rt_.g.n_expert, i % rt_.g.n_expert);
        if (b == nullptr || !(p.cache->fill_slot_queued(slot, b, e, nb)))
            return false;
        if (assign) rt_.host_res[(size_t) i] = slot;
    }
    return true;
}

bool PromptRead::refill_wait(PfPart& p, std::string& e) {
    const basalt::core::OnDevice on(p.dev);
    if (!p.cache->sync_queued(e)) return false;
    p.lent.clear();
    p.lent_chunk = 0;
    return true;
}

bool PromptRead::refill_one(PfPart& p, std::string& e) {
    if (p.lent.empty()) return true;
    if (ov_copied) {
        for (const auto& [i, slot] : p.lent) rt_.host_res[(size_t) i] = slot;
        p.lent.clear();
        p.lent_chunk = 0;
        ov_copied = false;
        return true;
    }
    return refill_issue(p, e) && refill_wait(p, e);
}

// the memory a read beside the decoding slots holds its buffers in, given back: Prefill exposes no wait for the
// prompt path's streams of its own, and another stream (a draft layer's K/V work during the read) may still read
// rows from the region
void PromptRead::free_own(PfPart& p) {
    if (p.own == nullptr) return;
    const basalt::core::OnDevice on(p.dev);
    (void) cudaDeviceSynchronize();
    (void) cudaFree(p.own);
    rt_.repro_prompt_note(p.cache, 0);
    p.own = nullptr;
    p.own_bytes = 0;
    p.own_now = false;
    p.first_now = -1;   // laid out again at the next loan
}

// with several stages every stage's copies go out first (each card on its own link), then each is waited
// for - the same copies into the same slots, so the same cache; one stage: refill_one exactly.
bool PromptRead::refill(std::string& e) {
    int64_t n_lent = 0, n_parts = 0;
    for (PfPart& p : rt_.pf_parts)
        if (!p.lent.empty()) { n_lent += (int64_t) p.lent.size(); ++n_parts; }
    if (n_parts > 1) {
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_issue(p, e)) return false;
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_wait(p, e)) return false;
    } else {
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_one(p, e)) return false;
    }
    if (n_parts > 0) rt_.res_upload();
    ov_copied = false;
    return true;
}

// (Lapilli) BASALT_LOAN_RETURN: when a read's lent experts come back.
//   1 (the default): beside the first windows, each batch as soon as it has landed, or with --adapt-fixed a fixed number of
//      batches a window: the first word comes 0.1 s (600 tokens read) to 0.3 s (16,000) sooner on two V100s;
//   0: all of them before the first window, which waits for them.
// The CPU computes the experts still missing and rounds differently from a card.  As they land, a greedy reply follows the
// copies' timing, as it already does the adaptive rounds'; with --adapt-fixed it still repeats from run to run, though it may
// part from the reply that 0 gives.
int Engine::loan_return_mode() {
    static const int mode = [] {
        const char* v = std::getenv("BASALT_LOAN_RETURN");
        return v != nullptr ? std::atoi(v) : 1;
    }();
    return mode;
}

bool Engine::loan_fixed() const { return o.adapt_fixed; }

const std::vector<uint32_t>& Engine::loan_order() {
    const bool out = std::any_of(pf_parts.begin(), pf_parts.end(), [](const PfPart& p) { return !p.lent.empty(); });
    int64_t tokens = 0;
    if (loan_return_mode() > 0 && out && !drive.d.usage.empty() && stages.empty() && sp.route_hist_take(read_hist_, tokens)) {
        read_hist_tokens_ += tokens;
        sp.route_hist_reset();   // the prompt's next parts count on
    }
    return read_hist_;
}

// The loan of the read that just ended starts back beside the next windows; what is left in `p.lent` goes back before them
// (PromptRead::refill): all of it when it cannot go beside, or the experts without a pinned RAM copy.  (Lapilli) With a peer
// card too: an expert that no card holds is the CPU's in the same planned tail (dm_tier_rows), and the peer's own experts,
// slots and doorbell have no part in the loan.
void Engine::begin_loan_return(PfPart& p, const std::vector<uint32_t>& hist) {
    if (loan_return_mode() <= 0 || p.lent.empty()) return;
    std::string e;
    const auto whole = [&](const char* why) {
        basalt::log::info("basalt batch", "the %zu lent experts come back before the next window: %s%s%s", p.lent.size(), why,
                          e.empty() ? "" : ": ", e.c_str());
    };
    if (!loan_return_ready_ || !loan_part_complete_) return whole("the read was cut short");
    if (o.adapt_swaps == 0) return whole("--adapt-swaps 0 keeps every expert in its place");
    if (o.batch > 1 || turns) return whole("several slots share the cards");
    if (!stages.empty() || !xpeers.empty()) return whole("more cards than a main one and a peer");
    if (o.no_pool || o.diag_fixed_experts || !ver.loan_cpu_misses()) return whole("the windows do not send a missing expert to the CPU");
    if (d_res == nullptr || p.cache != &xcache || p.own != nullptr || srcp != &src) return whole("no RAM copies beside the cache");
    // an expert the peer is still taking in gives up its place in RAM once it is there: those land first (issued, then landed)
    for (int k = 0; k < 2 && peer.valid() && peer.has_pending(); ++k) apply_pending(true);
    if (ba_job || xq_stage != 0 || !pending.empty() || (peer.valid() && peer.has_pending()) || loan_return_.active())
        return whole("an exchange is under way");

    // a lendable slot's expert loses its RAM copy when the peer took the expert in as well: such a one comes from the file
    std::vector<LentEntry> entries, rest;
    for (const LentEntry& x : p.lent) {
        const int64_t layer = x.first / g.n_expert, id = x.first % g.n_expert;
        const bool here = src.resident_blob(layer, id) != nullptr && src.pinned(layer, id) &&
                          xcache.device_slot(x.second) != nullptr && host_res[(size_t) x.first] == basalt::core::kNotResident;
        (here ? entries : rest).push_back(x);
    }
    if (entries.empty()) return whole("no pinned RAM copy of them");
    order_loan_return(entries, hist, prof_rank);
    const size_t count = entries.size();
    std::vector<const uint8_t*> blobs;
    blobs.reserve(count);
    for (const LentEntry& x : entries) blobs.push_back(src.resident_blob(x.first / g.n_expert, x.first % g.n_expert));
    if (loan_card_ == nullptr) loan_card_ = std::make_unique<LoanCard>(xcache, g.n_expert);
    LoanCard& card = static_cast<LoanCard&>(*loan_card_);
    if (!card.ready((count + kLoanReturnBatch - 1) / kLoanReturnBatch, e)) return whole("no stream for its copies");
    // ahead of the copies, which the card takes in the order they come: the prompt's words the drafter lacks, which the first
    // draft would send behind them, then the windows' tables.  Every lent expert is out in those, so a window's start sends the
    // few that came back since the one before, which fit a launch's arguments (Verifier::dm_sync), and waits for no copy
    if (mtp_on) mtp.words_ahead();
    if (!ver.dm_presync(e) || !ver.dm_fence(card.stream())) return whole("the windows' tables did not go up");
    if (!loan_return_.start(std::move(entries), std::move(blobs), host_res.size(), card)) return whole("its thread did not start");
    if (rest.empty()) p.lent_chunk = 0;
    p.lent.swap(rest);
    loan_table_due_ = true;
    loan_windows_ = 0;
    loan_first_ms_ = 0.0;
    loan_misses0_ = drive.d.multi_misses;
    loan_t0_ = Clock::now();
    const std::string pace = loan_fixed() ? std::to_string(kLoanFixedBatches * kLoanReturnBatch) + " a window" : "as their copies land";
    const std::string before = p.lent.empty() ? "" : ", " + std::to_string(p.lent.size()) + " more before them";
    basalt::log::info("basalt batch", "%zu lent experts come back beside the next windows, %s%s", count, pace.c_str(), before.c_str());
}

bool Engine::finish_loan_return(bool wait, std::string& e) {
    if (loan_return_.active()) {
        const size_t all = loan_return_.batches(), count = loan_return_.size();
        size_t least = wait ? all : 0, most = all;
        if (!wait && loan_fixed()) least = most = std::min(all, loan_windows_ * kLoanFixedBatches);
        const std::optional<size_t> back = loan_return_.take(least, most, host_res);
        if (!back) return true;   // the rest before a later window
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - loan_t0_).count();
        if (*back == count)
            basalt::log::info("basalt batch", "the %zu lent experts are back: %.0f ms, %zu windows beside them (the first one over "
                              "after %.0f ms) with %.2f experts a layer on the CPU", count, ms, loan_windows_, loan_first_ms_,
                              (double) (drive.d.multi_misses - loan_misses0_) / (double) std::max<int64_t>(1, (int64_t) loan_windows_ * g.n_layers));
        else   // their slots stay empty and the CPU computes them
            basalt::log::warn("basalt batch", "%zu of the %zu lent experts are back, the others stay in RAM: %s", *back, count,
                              loan_return_.error().c_str());
    }
    if (!loan_table_due_) return true;
    const basalt::core::OnDevice on(0);
    if (const cudaError_t status = res_put(d_res); status != cudaSuccess) {   // tried again before the next window
        (void) cudaGetLastError();
        e = std::string("expert loan residency: ") + cudaGetErrorString(status);
        return false;
    }
    loan_table_due_ = false;
    return true;
}

// The chunk limit of a read of `tokens` that owns the card: the configured chunk, and (Lapilli) just above the longest chunk
// the peer card computes the rows of, the peer's rows: a prompt reads faster in equal routed chunks it shares than in one
// streamed chunk where it only sends its experts over its link (2x V100, x4 link: ~870 tokens/s routed against ~8.9 s per
// streamed chunk + 0.19 ms a token). A peer that takes a long chunk's rows in pieces (PeerShare::Dims::pieces) shares that one
// as well: then the longest chunk, always. BASALT_ROUTED_UNTIL=N sets the limit, 0 turns it off.
int64_t PromptRead::cap_alone(Engine& rt, int64_t tokens) {
    static const int64_t routed_until = [] {
        const char* v = std::getenv("BASALT_ROUTED_UNTIL");
        return v != nullptr ? (int64_t) std::atoll(v) : (int64_t) -1;
    }();
    int64_t cap = rt.read_cap();
    // cards in line (--gpu-mode split) with every expert on one of them: a chunk long enough to hold the whole prompt leaves
    // all but one card idle, so a bare `auto` cuts it (line_chunk). With experts to stream, each chunk streams them again and
    // the long chunk stays. Two V100s in line, Qwen4-35B-A3B: a chunk costs a card 175 ms + 166 us a token (1,050 tokens'
    // worth); three, Flash-Next (issue #13): 169 ms + 225 us
    if (!rt.stages.empty() && rt.o.prefill_auto_fit && rt.every_expert_on_a_card())
        cap = basalt::prefill::line_chunk(tokens, (int) rt.stages.size() + 1, 1024, cap);
    const int64_t peer_rows = rt.sp.peer_routed_rows_max();
    // 15,500: the crossover measured through the server with a peer that takes no longer chunk
    const int64_t until = routed_until >= 0 ? routed_until : rt.sp.peer_rows_max() > peer_rows ? 0 : 15500;
    if (peer_rows > 0 && tokens > peer_rows && tokens < until) cap = std::min(cap, peer_rows);
    return cap;
}

int64_t PromptRead::chunks_alone(Engine& rt, int64_t tokens) {
    if (tokens <= 0) return 0;
    const auto [want, head] = serve_loans::one_card_chunks(tokens, cap_alone(rt, tokens), rt.stages.empty(), rt.o.prefill_auto_fit);
    return (int64_t) serve_loans::chunk_list(tokens, want, head).size();
}

// What a read of `tokens` tokens on an idle card lacks for buffers of its own (lend's own-memory test, its chunk at the
// full ring depth): the free memory it wants beyond what the card has.  0 where lend would not take memory of its own.
uint64_t Engine::read_room_wanted(int64_t tokens) {
    if (tokens <= 0 || pf_parts.size() != 1 || !stages.empty() || pf_parts[0].first < 0) return 0;
    static const bool keep_loan = basalt::core::exp_flag("beside_loan", 0) == 1;
    if (keep_loan) return 0;
    PfPart& p = pf_parts[0];
    const basalt::core::OnDevice on(p.dev);
    const int64_t want = serve_loans::one_card_chunks(tokens, PromptRead::cap_alone(*this, tokens), true, o.prefill_auto_fit).first;
    const uint64_t need = want > 0 ? basalt::prefill::Prefill::bytes_needed(g, *p.ses, want) : 0;
    if (need == 0 || p.own_bytes >= need) return 0;
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    // the held region goes back before a bigger one is taken (lend), so its bytes count as free
    const uint64_t free_now = (uint64_t) free_b + (p.own != nullptr ? p.own_bytes : 0);
    const uint64_t floor = ((uint64_t) std::max<int64_t>(0, o.vram_reserve_mib) << 20) + kOwnHeadroom;
    return own_buffers_fit(free_now, floor, need) ? 0 : floor + need - std::min<uint64_t>(free_now, floor + need);
}
// lend the slots `tokens` batched prompt tokens need: the prompt path's buffers for min(chunk, tokens
// rounded up to 256), laid out in the last of the slots it may borrow - per participant, out of that
// participant's own cache, and marking only that participant's own layers
// `chunk` > 0: that chunk (a split read's), its first one `head` tokens (0: none)
bool PromptRead::lend(int64_t tokens, std::string& e, int64_t chunk, int64_t head) {
    // whether the slots decode while this part is read: it decides the layout, and read_part() reads the part alone
    // when it is false.  On a layer split the read is always exclusive so the windows wait and the loan sizes as on
    // an idle engine.
    beside_ = false;   // a read owns the card: the slots wait for it (the shared engine reads one prompt at a time)
    if (rt_.pf_parts.empty()) {   // its own buffers: nothing to lend
        rt_.sp.set_run_chunk(serve_loans::one_card_chunks(tokens, cap_alone(rt_, tokens), false, false).first);
        return true;
    }
    // the ring depth this read's layout uses; every size computed below (and the layout) follows it, and
    // the full depth is restored on the way out for the sizing done elsewhere
    basalt::prefill::Prefill::set_ring_depth(beside_ ? rt_.kRingDecoding : kFullRing);
    struct RingReset { ~RingReset() { basalt::prefill::Prefill::set_ring_depth(kFullRing); } } ring_reset;
    // what this segment needs, capped by the configured chunk: a request lends only what its own
    // prompt needs, so a large chunk costs a short prompt nothing
    // A bare `auto` reads a prompt in equal chunks of at most this many tokens: past a few thousand tokens
    // a chunk's cost per token stops falling (its experts stream once whatever its size) and then rises
    // with the chunk, so the rule is the fewest equal parts of at most this size, never a small tail.
    // `auto:N` and a fixed N keep the operator's number.  (Chunking changes the GEMM tiles and so the rounding of
    // a prompt's K/V; the answers can differ from another chunking by greedy near-ties.)
    int64_t cap = beside_ ? rt_.read_cap() : cap_alone(rt_, tokens);
    // Loan limits beside decoding slots: the loan stays within kLendCapDecoding slots (they keep their experts in
    // the cache) and takes only slots whose expert has a RAM copy (a lent slot is refilled from RAM, never read
    // from the file, while the slots decode).  A read that runs alone, on an idle engine or while the slots wait
    // for it, lends as an idle engine does and may refill lent slots from the file: a chunk cut to the RAM copies
    // (few when RAM is short or the KV has taken the cache's tail) would stream the experts again every few
    // hundred tokens, and the waiting slots would wait for all of it.  A loan under kBesideChunkFloor is not worth
    // sharing the card for: the part reads alone, below.
    int64_t loan_lim = std::numeric_limits<int64_t>::max();
    if (beside_) {
        loan_lim = rt_.kLendCapDecoding;
        // the RAM-backed slots are the cache's last ones: those still live after the KV took its share
        if (rt_.src.complement_ready())
            loan_lim = std::min<int64_t>(loan_lim, std::max<int64_t>(0, rt_.src.resident_lent_slots() -
                                                                         (rt_.xcache.full_slots() - rt_.xcache.slots())));
    }
    if (loan_lim != std::numeric_limits<int64_t>::max() && !rt_.pf_parts.empty() && rt_.pf_parts[0].first >= 0) {
        // the loan must hold a chunk worth sharing the card: one under the floor streams a chunk's experts again for
        // fewer tokens than the slots' windows cost, so the part reads alone then, in the full ring, and they wait
        beside_ = rt_.part_slots(rt_.pf_parts[0], rt_.kBesideChunkFloor) <= loan_lim;
        if (beside_) {
            const int64_t lc = std::max<int64_t>(256, engine_local::biggest_chunk(cap, [&](int64_t t) {
                return rt_.part_slots(rt_.pf_parts[0], t) <= loan_lim;
            }));
            cap = std::min(cap, lc);
        } else {
            basalt::prefill::Prefill::set_ring_depth(kFullRing);
        }
    }
    auto [want_full, head_tok] = serve_loans::one_card_chunks(tokens, cap, !beside_ && rt_.stages.empty(),
                                                           rt_.o.prefill_auto_fit);
    // a chunk the read must have: a split read's, or the one the read this continues had (if it fits)
    const int64_t fixed_chunk = chunk > 0 ? chunk : (resumed_chunk > 0 && resumed_chunk <= cap) ? resumed_chunk : 0;
    if (fixed_chunk > 0) {
        want_full = fixed_chunk;
        head_tok = chunk > 0 ? head : 0;
    }
    rt_.sp.set_head_chunk(head_tok);
    // the loans lie in every loaned part's cache for the shared chunk relend() chose (the least over the parts): a read
    // never asks for a bigger one
    bool loaned = false;
    for (const PfPart& p : rt_.pf_parts) loaned = loaned || p.first >= 0;
    const int64_t want = loaned && rt_.o.prefill_chunk > 0 ? std::min<int64_t>(want_full, rt_.o.prefill_chunk) : want_full;
    if (want <= 0) {
        e = "prefill: cannot lend buffers for an empty request segment";
        return false;
    }
    // (Lapilli) the main card of a layer split that keeps its own prompt buffers (init_prompt) is not laid out again below: it
    // reads chunks of this size within them, or line_chunk would do nothing where the cards have the most room
    rt_.sp.set_run_chunk(!rt_.stages.empty() && rt_.pf_parts[0].first < 0 ? want : 0);
    bool any = false;
    const int ring_now = (int) basalt::prefill::Prefill::ring_slots_for(rt_.g, rt_.ss, want);
    // `--exp beside_loan=1`: a read beside the decoding slots lends cache slots even when the card has room for its
    // buffers of its own, so the two ways are measured on one binary
    static const bool keep_loan = basalt::core::exp_flag("beside_loan", 0) == 1;
    for (PfPart& p : rt_.pf_parts) {
        if (p.first < 0) continue;
        const int32_t first = std::max<int32_t>(p.first, (int32_t) (p.cache->slots() - rt_.part_slots(p, want)));
        // A read lends nothing when the card has room for its buffers of its own: its layout then sits outside the
        // cache, so no expert leaves its slot, nothing is refilled after the prompt and every window computes it
        // where it lies.  (The loan's guard, `move_routed_below`, needs the adaptive tier's usage table, which does not exist
        // when every expert is resident - the same case in which the card has room.)  One prompt path only: with
        // stages the read is exclusive and lends as idle.
        if (!keep_loan && (beside_ || rt_.stages.empty()) && rt_.pf_parts.size() == 1) {
            const basalt::core::OnDevice on_own(p.dev);
            // the exact bytes of this chunk's layout at the ring depth set above (`part_slots` rounds them to slots)
            const uint64_t need = basalt::prefill::Prefill::bytes_needed(rt_.g, *p.ses, want);
            size_t free_b = 0, total_b = 0;        // the free memory the fit test read; 0 when it did not read it
            bool mem_read = false;
            const uint64_t reserve = (uint64_t) std::max<int64_t>(0, rt_.o.vram_reserve_mib) << 20;
            // the headroom the slots' cells and any other allocation need while the read runs
            const uint64_t own_floor = reserve + rt_.kOwnHeadroom;
            // a bigger region than the part holds: the held one goes back first, so its bytes count as free below
            // (the prompt path is idle inside `lend`, and `relayout` needs nothing of an earlier layout)
            if (p.own != nullptr && p.own_bytes < need) free_own(p);
            if (p.own_bytes < need) {
                void* ptr = nullptr;
                mem_read = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
                if (!mem_read) (void) cudaGetLastError();   // a refused read of the free memory: this code's own error
                const bool room = mem_read && own_buffers_fit((uint64_t) free_b, own_floor, need);
                bool kept = false;
                if (room) {
                    kept = cudaMalloc(&ptr, (size_t) need) == cudaSuccess;
                    if (!kept) (void) cudaGetLastError();   // a refused malloc: this code's own error
                }
                if (kept) {
                    p.own = ptr;
                    p.own_bytes = need;
                    rt_.repro_prompt_note(p.cache, (uint64_t) need);
                    basalt::log::info("basalt batch", "a read keeps its buffers in %.2f "
                                         "GiB of memory of its own and lends no cache slot",
                                      (double) need / 1073741824.0);
                }
            }
            if (p.own != nullptr) {   // the region holds this chunk: the layout sits on it
                // the adaptive tier's copies in flight land before the read starts, as on the loan path
                rt_.ba_join();
                if (!rt_.xq_drain()) { e = "an adaptive refill failed"; return false; }
                // an earlier part of this prompt was read alone with a loan out: it goes back, table and all
                if (!p.lent.empty()) {
                    if (!refill_one(p, e)) return false;
                    rt_.res_upload();
                }
                if (!p.own_now || want != p.sp->chunk() || p.sp->ring_depth() != ring_now) {
                    if (!p.sp->relayout(want, p.own, need, e)) {
                        // the layout did not bind on the region: the read lends cache slots below
                        basalt::log::warn("basalt batch", "a read cannot lay its buffers "
                                             "out in memory of its own (%s): lending cache slots", e.c_str());
                        free_own(p);
                        e.clear();
                    } else {
                        p.own_now = true;
                        p.first_now = -1;   // no cache layout: the next loan from the cache always relayouts
                    }
                }
                if (p.own_now) {
                    p.lent_chunk = 0;
                    continue;   // nothing is lent: no table entry moves, nothing to upload, no slot to move out
                }
            }
            // the card has no room for the buffers, or their layout did not bind: the read lends cache slots below
            // the line below carries the sizes: a refused read of the free memory shows 0.00 and must leave no error
            if (!mem_read && basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
            basalt::log::info("basalt batch", "a read lends cache slots for a part of "
                                 "%lld tokens (chunk %lld): its buffers need %.2f GiB, %.2f GiB is free and %.2f GiB "
                                 "of it stays free",
                              (long long) tokens, (long long) want, (double) need / 1073741824.0,
                              (double) free_b / 1073741824.0, (double) own_floor / 1073741824.0);
        }
        std::vector<serve_loans::LentEntry> again;   // taken again: their slots hold no expert
        if (!p.lent.empty()) {
            // (Lapilli) alone on the card, a deeper ring than this part needs serves it as well: a prompt's short last part then
            // reads in the layout of the long one before it, instead of a layout of its own for which most of the loan goes back
            const bool deep_enough = beside_ ? p.sp->ring_depth() == ring_now : p.sp->ring_depth() >= ring_now;
            // a re-plan (relend: the cache shrank or grew) leaves first_now at -1: the old layout may sit in unmapped slots
            if (want <= p.lent_chunk && deep_enough && !ov_copied && p.first_now >= 0 && (fixed_chunk <= 0 || want == p.sp->chunk()))
                continue;   // its loan covers this (a fixed chunk must be the layout's)
            // the slots the new loan takes again are not refilled first (their experts would be
            // overwritten by the new layout): they join the new loan's list after the refill, and
            // their table entries stay kNotResident the whole time - an upload between here and the
            // marking loop (xq_drain's) would advertise prompt-buffer bytes as expert weights
            if (!ov_copied) {
                serve_loans::LoanSplit split = serve_loans::split_loan(p.lent, first);
                again = std::move(split.again);
                p.lent = std::move(split.back);
            }
            // only this participant's loan goes back: `refill` would return the other participants'
            // loans too, and their buffers are still laid out in their caches - marking those slots
            // resident again would hand the next window a prompt buffer in place of an expert
            if (!refill_one(p, e)) return false;
            for (const auto& t : again) p.lent.emplace_back(t);
        }
        const basalt::core::OnDevice on(p.dev);
        if (beside_ && &p == &rt_.pf_parts[0] && p.lent.empty()) {
            rt_.ba_join();   // no adaptive copy lands in a slot it moves
            if (!rt_.xq_drain()) { e = "an adaptive refill failed"; return false; }
            if (!rt_.move_routed_below(first, "prompt loan", e, &again)) return false;
            any = true;
        }
        if (want != p.sp->chunk() || first != p.first_now || p.sp->ring_depth() != ring_now) {
            // the layout straddles [device_slot(first), +part_bytes): the cache's mapped extent must
            // cover the whole span - a shrunk tail's slots keep their addresses but hold no segments
            const uint64_t off = (uint64_t) p.cache->bytes_of(first);
            const uint64_t span = rt_.part_bytes(p, first);
            if (off + span > (uint64_t) p.cache->mapped_bytes()) {
                e = "the prompt buffers do not fit the cache's mapped extent: slot " + std::to_string(first) +
                    " starts at " + std::to_string(off) + " bytes, the span is " + std::to_string(span) +
                    " bytes and " + std::to_string(p.cache->mapped_bytes()) + " are mapped";
                return false;
            }
            if (!p.sp->relayout(want, p.cache->device_slot(first), span, e)) return false;
            free_own(p);   // the layout has left its own memory
            p.first_now = first;
        }
        for (int64_t l = p.lb; l < p.le; ++l)              // this participant's layers only
            for (int64_t ex = 0; ex < rt_.g.n_expert; ++ex) {
                const size_t i = (size_t) (l * rt_.g.n_expert + ex);
                if (rt_.host_res[i] >= first) {
                    p.lent.emplace_back((int32_t) i, rt_.host_res[i]);
                    rt_.host_res[i] = basalt::core::kNotResident;
                    any = true;
                }
            }
        p.lent_chunk = want;
    }
    if (any) rt_.res_upload();
    return true;
}


bool PromptRead::read(int64_t a0, int64_t b0, const std::function<void(int64_t)>& progress, std::string& e) {
    progress_ = progress;
    // the drafter's K/V of each chunk's rows, which the prompt path hands over after the chunk
    const auto on_chunk = [this](const float* R_rows_in, int64_t T, int64_t p0, std::string& ce) -> bool {
        const float* R_rows = R_rows_in;
        std::vector<int32_t> nxt((size_t) T);
        for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = ids[(size_t) (p0 + t + 1)];
        // a layer split's rows sit on the last stage's card, maybe in its cache's elastic tail: VMM memory only that
        // card may read, and these cards have no peer access, so the drafter on CUDA0 gets them through pinned host
        // memory (the prompt path synchronised the stage's stream before this call).  The drafter reads only the rows
        // from its window on: the rows before it (cut to whole prefill groups) are never read, so they are not copied;
        // the rest go over in blocks through one pinned buffer, cut at the same group boundaries as one call would use.
        bool bounced = false;
        if (rt_.multi_gpu && rt_.mtp_on && !rt_.stages.empty()) {
            // a multiple of the prefill group (kVerifySegMaxT at most).  (Lapilli) 256 rows, the drafter's own relay block: the copy off the
            // last stage and the drafter's upload overlap finely (two V100s, Qwen4-35B-A3B, NVFP4, int8 K/V, tokens/s of a read of 4,096 /
            // 16,384 / 32,768 tokens: 2,048 rows 4,962 / 6,610 / 7,017; 1,024 5,089 / 6,701 / 7,135; 512 5,148 / 6,790 / 7,170; 256 5,180 /
            // 6,815 / 7,190; 128 and 64 the same as 256 within 0.2%; v0.15 5,025 / 6,540 / 6,899)
            static constexpr int64_t kBounceRows = 256;
            static_assert(kBounceRows % basalt::kernels::kVerifySegMaxT == 0, "a block holds whole prefill groups");
            // the bounced prefill runs the drafter's prefill graphs too: the base table, as below
            const bool ok = drafter_prefill_at_base(rt_.vis_sel_off_,
                [&](int32_t off) { rt_.vis_table_shift(off); },
                [&] {
                    if (!rt_.mtp.use_main(ce)) return false;   // first_needed() is the main store's
                    const int64_t HCN = (int64_t) rt_.g.hc * rt_.g.n_embd;
                    const int64_t G = rt_.mtp.prefill_group();
                    const int64_t r0 = basalt::core::split_bounce_first_row(rt_.mtp.first_needed(), p0, T, G);
                    if (r0 > 0 && !rt_.mtp.prefill(R_rows_in, nxt.data(), r0, p0, ce)) return false;   // never dereferenced, as on main
                    const int64_t blk = kBounceRows / G * G;
                    // (Lapilli) two halves: the next block comes off the last stage while the drafter's card takes this one (below)
                    const size_t half = (size_t) (blk * HCN) * sizeof(float), cap = 2 * half;
                    if (cap > rt_.rows_host_bytes_) {
                        if (rt_.rows_host_ != nullptr) cudaFreeHost(rt_.rows_host_);
                        rt_.rows_host_ = nullptr;
                        rt_.rows_host_bytes_ = 0;
                        if (cudaHostAlloc(&rt_.rows_host_, cap, cudaHostAllocPortable) != cudaSuccess) {
                            (void) cudaGetLastError();
                            ce = "mtp prefill: pinned memory for the relayed rows refused";
                            return false;
                        }
                        rt_.rows_host_bytes_ = cap;
                    }
                    // (Lapilli) The bounce's two legs overlap, as the driver's staged copy of v0.15 overlapped them: block k+1 comes off
                    // the last stage's card (on its own link: the slow one, x4, on our second V100) on a stream of its own while the
                    // drafter's card takes block k (its upload from the other half, its graphs).  Up to 0.7.3 they ran one after the other:
                    // a 16,384-token read on two V100s took 1.6% longer than v0.15's, and with these blocks it takes 4% less.  The same rows in the same order: the drafter's
                    // cells keep their bits.  A half is written again only after the prefill that read it returned (prefill_cur ends
                    // with its stream synchronised), and nothing leaves this block with a copy still running into rows_host_.
                    auto& last = *rt_.stages.back();
                    char* const host = static_cast<char*>(rt_.rows_host_);
                    struct Copies {
                        int dev;
                        cudaStream_t s = nullptr;   // its own stream on the last stage's card: nothing else of the read waits behind it
                        cudaEvent_t ev[2] = {nullptr, nullptr};
                        bool live[2] = {false, false};
                        ~Copies() {
                            const basalt::core::OnDevice on(dev);
                            // every copy into rows_host_ runs on `s`: a sync of it ends them all, also one whose event could not be
                            // recorded (an error between its cudaMemcpyAsync and its cudaEventRecord leaves `live` false)
                            if (s != nullptr) (void) cudaStreamSynchronize(s);
                            for (int i = 0; i < 2; ++i)
                                if (ev[i] != nullptr) (void) cudaEventDestroy(ev[i]);
                            if (s != nullptr) (void) cudaStreamDestroy(s);
                        }
                    } cp{last.dev};
                    {
                        const basalt::core::OnDevice on(last.dev);
                        if (cudaStreamCreateWithFlags(&cp.s, cudaStreamNonBlocking) != cudaSuccess) {
                            (void) cudaGetLastError();
                            cp.s = nullptr;
                            ce = "mtp prefill: no stream for the relayed rows";
                            return false;
                        }
                        for (cudaEvent_t& e : cp.ev)
                            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                                (void) cudaGetLastError();
                                e = nullptr;
                                ce = "mtp prefill: no event for the relayed rows";
                                return false;
                            }
                    }
                    const auto off_stage = [&](int64_t off, int b) {   // block `off`'s rows into half b, on the copies' stream
                        const basalt::core::OnDevice on(last.dev);
                        const size_t nbytes = (size_t) (std::min<int64_t>(blk, T - off) * HCN) * sizeof(float);
                        if (cudaMemcpyAsync(host + (size_t) b * half, R_rows_in + (size_t) (off * HCN), nbytes, cudaMemcpyDeviceToHost,
                                            cp.s) != cudaSuccess ||
                            cudaEventRecord(cp.ev[b], cp.s) != cudaSuccess) {
                            (void) cudaGetLastError();
                            ce = "mtp prefill: copying the rows off the last stage failed";
                            return false;
                        }
                        cp.live[b] = true;
                        return true;
                    };
                    if (r0 < T && !off_stage(r0, 0)) return false;
                    for (int64_t off = r0, k = 0; off < T; off += blk, ++k) {
                        const int b = (int) (k & 1);
                        const int64_t n = std::min<int64_t>(blk, T - off);
                        const cudaError_t w = cudaEventSynchronize(cp.ev[b]);
                        cp.live[b] = false;
                        if (w != cudaSuccess) {
                            (void) cudaGetLastError();
                            ce = "mtp prefill: copying the rows off the last stage failed";
                            return false;
                        }
                        if (off + blk < T && !off_stage(off + blk, b ^ 1)) return false;   // the next block, while the drafter takes this one
                        if (!rt_.mtp.prefill(reinterpret_cast<const float*>(host + (size_t) b * half), nxt.data() + off, n, p0 + off, ce))
                            return false;
                    }
                    return true;
                });
            if (!ok) return false;
            bounced = true;
        }
        // batched through the prompt path when it can (one GPU: a layer split's drafter is on the last stage)
        const bool batched = rt_.mtp_on && !rt_.multi_gpu &&
            rt_.sp.draft_kv(rt_.mtp, rt_.mtp.main_store(), rt_.mtp.first_needed(), R_rows, nxt.data(), T, p0, ce);
        if (!ce.empty()) return false;
        if (rt_.mtp_on && !batched && !bounced) {
            // The drafter stages offset + cell (the base table's convention), while its prefill graphs bake the
            // table pointer they are given - and a picture read has moved it (see drafter_prefill_at_base).
            const bool ok = drafter_prefill_at_base(rt_.vis_sel_off_,
                [&](int32_t off) { rt_.vis_table_shift(off); },
                [&] { return rt_.mtp.prefill(R_rows, nxt.data(), T, p0, ce); });
            if (!ok) return false;
        }
        if (rt_.df_on) {   // the block drafter's context: the chunk's last rows, the ones its window can still reach
            const basalt::prefill::Prefill::TapRows taps = rt_.sp.dflash2_tap_rows();
            const int64_t tail = p0 + T - taps.n;
            if (taps.n < T) rt_.dflash2.skip_prompt_gap(rt_.df_read_sess, tail);
            if (!rt_.dflash2.commit(1, rt_.df_read_sess, (int) taps.row0, (int) taps.n, tail, nullptr, ce)) return false;
        }
        if (rt_.dm_on) {   // the DMTP drafter's context: the same chunk rows
            const basalt::prefill::Prefill::TapRows taps = rt_.sp.dflash2_tap_rows();
            if (!rt_.dmtp.commit(1, rt_.df_read_sess, (int) taps.row0, (int) taps.n, p0 + T - taps.n, nullptr, ce)) return false;
        }
        if (progress_) progress_(p0 + T);
        basalt::core::progress_at("reading the prompt (batched), done up to token", p0 + T);
        basalt::core::progress_beat();
        return true;
    };
    basalt::prefill::Prefill& head = rt_.multi_gpu ? rt_.stages.back()->sp : rt_.sp;
    head.on_chunk = on_chunk;
    const SplitPlan split = split_plan(a0, b0, rt_.read_no_split_ ? "the read has pictures or the slot's own position table" : nullptr);
    bool ok = lend(b0 - a0, e, split.chunk, split.head);
    bool ran = true;
    if (ok) {
        if (split.chunk > 0) ok = read_split(a0, b0, split, ran, e);
        else ok = read_part(a0, b0, e);
        if (!ok && !ran) {   // the split could not start: the main card reads the part
            basalt::log::warn("basalt serve", "%s; read on CUDA0", e.c_str());
            e.clear();
            ok = read_part(a0, b0, e);
        }
    }
    head.on_chunk = nullptr;
    return ok;
}

// the whole part on the main card, in the prompt path's own chunks
bool PromptRead::read_part(int64_t a0, int64_t b0, std::string& e) {
    // no window runs meanwhile, so the CPU pool is free: it takes its share of the streamed experts
    const bool lend_pool = !rt_.multi_gpu && !rt_.o.no_pool;
    if (lend_pool) rt_.prompt_cpu();
    const bool ok = rt_.sp.run(ids + a0, b0 - a0, a0, e);
    if (lend_pool) rt_.sp.set_cpu_pool(nullptr);
    return ok;
}

void Engine::release_kept_own() {
    // a read claims its slot before it can lend a kept region, so the reclaim is ordered against the claim: swap the
    // regions out under the claim's lock - a read that claims after this finds them gone and lends fresh ones - then
    // give them back off the lock, where the device sync and the free run.
    struct Freed { void* ptr; int dev; const basalt::core::ExpertCache* cache; };
    std::vector<Freed> freed;
    if (!reading_claims.reclaim_if_no_read([&] {
            for (PfPart& p : pf_parts) {
                if (p.own == nullptr) continue;
                freed.push_back({p.own, p.dev, p.cache});
                p.own = nullptr;
                p.own_bytes = 0;
                p.own_now = false;
                p.first_now = -1;   // laid out again at the next loan
            }
        })) return;
    for (const Freed& f : freed) {
        const basalt::core::OnDevice on(f.dev);
        (void) cudaDeviceSynchronize();
        (void) cudaFree(f.ptr);
        repro_prompt_note(f.cache, 0);
    }
}

bool PromptRead::finish(const std::vector<uint32_t>& hist, std::string& e, bool release_own) {
    // A stopped or failed read returns without Run::finish()'s stream syncs, and the loan return overwrites its
    // buffers from the legacy stream, which does not wait for non-blocking streams: drain first.  A completed
    // single-card read has synchronised its streams, so it keeps the async return's overlap.
    if (!rt_.loan_part_complete_ || !rt_.stages.empty() || rt_.pf_parts.size() > 1) {
        for (PfPart& p : rt_.pf_parts) {
            if (p.lent.empty()) continue;
            const basalt::core::OnDevice on(p.dev >= 0 ? p.dev : 0);   // a -1 part is CUDA0: the thread may sit on a stage's device
            if (!rt_.loan_part_complete_)
                basalt::log::info("basalt batch", "draining the device before a stopped or failed read's loan goes back");
            const cudaError_t s = cudaDeviceSynchronize();
            if (s != cudaSuccess) {
                e = std::string("the read's own work, before the loan return: ") + cudaGetErrorString(s);
                return false;
            }
        }
    }
    if (release_own && rt_.pf_parts.size() == 1) rt_.begin_loan_return(rt_.pf_parts[0], hist);   // (a pause: the other slots' windows need it whole)
    if (!refill(e)) return false;   // what it left
    rt_.loan_part_complete_ = false;
    // a read's own memory goes back: the elastic KV prices its ceiling on the free VRAM, so between requests it must not hold any
    if (release_own && !rt_.keep_own_)
        for (PfPart& p : rt_.pf_parts) free_own(p);
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
