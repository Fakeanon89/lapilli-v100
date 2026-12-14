// tests/program/loan_return_test.cpp - a prompt loan coming back beside the windows, on one card and with a peer card.
//
// The return runs whole - its thread, its batches, its marks - over a card made of host memory.  Around it a model of the
// tiers: the main card's slots, the peer's, the RAM places (each expert the cards lack has one, and so has each lendable
// slot's), windows that read every expert where the tables say it is, and the rounds that exchange experts between the tiers
// and give a RAM place away once its expert is on a card.  A slot or a place holds its expert's number twice, and a copy
// writes one half after the other: a wrong expert and a half-written slot both show.
#include "loan_return.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace basalt::models::qwen4exp::serve;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

struct Rng {   // splitmix64: the same sequence on every compiler
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    size_t below(size_t n) { return (size_t) (next() % n); }
};

struct Bytes {
    int32_t half[2] = {-1, -1};
    bool is(int32_t e) const { return half[0] == e && half[1] == e; }
    void set(int32_t e) { half[0] = half[1] = e; }
};

enum class Call { None, Attach, Copy, Mark, Landed, Wait };

// The card: copies and marks run in order, by the test (`run`) or by a thread of the card's own (`start`).
class Card final : public LoanCopies {
public:
    explicit Card(std::vector<Bytes>& slots) : slots_(slots) {}
    ~Card() override { stop(); }

    Call fail = Call::None;   // this call fails, the `fail_at`th time
    int fail_at = 0;
    size_t most_queued = 0;   // copies waiting at once
    std::vector<int32_t> order;   // the experts as they were queued

    bool attach(std::string& err) override { return pass(Call::Attach, err); }
    bool copy(const LentEntry& entry, const uint8_t* blob, std::string& err) override {
        if (!pass(Call::Copy, err)) return false;
        std::lock_guard<std::mutex> lock(mu_);
        ops_.push_back({entry.second, (const Bytes*) blob, 0});
        order.push_back(entry.first);
        most_queued = std::max(most_queued, (size_t) std::count_if(ops_.begin(), ops_.end(), [](const Op& o) { return o.from != nullptr; }));
        moved_.notify_all();
        return true;
    }
    bool mark(size_t batch, std::string& err) override {
        if (!pass(Call::Mark, err)) return false;
        std::lock_guard<std::mutex> lock(mu_);
        ops_.push_back({0, nullptr, batch + 1});
        moved_.notify_all();
        return true;
    }
    LoanEvent landed(size_t batch, std::string& err) override {
        if (!pass(Call::Landed, err)) return LoanEvent::Failed;
        std::lock_guard<std::mutex> lock(mu_);
        return passed_ > batch ? LoanEvent::Landed : LoanEvent::Pending;
    }
    bool wait(size_t batch, std::string& err) override {
        if (!pass(Call::Wait, err)) return false;
        std::unique_lock<std::mutex> lock(mu_);
        awaited_ = batch + 1;
        moved_.notify_all();
        moved_.wait(lock, [&] { return passed_ > batch; });
        return true;
    }
    void drain() override {
        std::unique_lock<std::mutex> lock(mu_);
        moved_.wait(lock, [&] { return ops_.empty() && !busy_; });
        drained = true;
    }
    bool drained = false;
    size_t queued() {
        std::lock_guard<std::mutex> lock(mu_);
        return ops_.size();
    }

    /// Runs up to `n` of the queued operations, each once the return's thread has queued all it may: it waits for a mark the
    /// card has not passed, or the return's `total_ops` are all queued.
    void run(size_t n, size_t total_ops) {
        for (size_t k = 0; k < n; ++k) {
            {
                std::unique_lock<std::mutex> lock(mu_);
                moved_.wait(lock, [&] { return awaited_ > passed_ || done_ops_ + ops_.size() >= total_ops; });
                if (ops_.empty()) return;
            }
            step();
        }
    }
    /// The card runs by itself, each operation after a random pause of up to `pause_us`.
    void start(uint64_t seed, unsigned pause_us) {
        stop_ = false;
        own_ = std::thread([this, rng = Rng{seed}, pause_us]() mutable {
            for (;;) {
                {
                    std::unique_lock<std::mutex> lock(mu_);
                    moved_.wait(lock, [&] { return stop_ || !ops_.empty(); });
                    if (stop_ && ops_.empty()) return;
                }
                if (pause_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(rng.below(pause_us + 1)));
                step();
            }
        });
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        moved_.notify_all();
        if (own_.joinable()) own_.join();
    }
    void reset() {   // a new return: its marks start at 0
        std::lock_guard<std::mutex> lock(mu_);
        passed_ = done_ops_ = awaited_ = 0;
        order.clear();
    }

private:
    struct Op { int32_t slot; const Bytes* from; size_t mark; };

    bool pass(Call c, std::string& err) {
        if (c != fail || calls_.fetch_add(1) != fail_at) return true;
        err = "the card said no";
        return false;
    }
    void step() {
        Op op;
        {
            std::lock_guard<std::mutex> lock(mu_);
            op = ops_.front();
            ops_.pop_front();
            busy_ = true;
        }
        if (op.from != nullptr) {   // not under the lock: only the marks order it with the windows
            slots_[(size_t) op.slot].half[0] = op.from->half[0];
            std::this_thread::yield();
            slots_[(size_t) op.slot].half[1] = op.from->half[1];
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            busy_ = false;
            ++done_ops_;
            if (op.mark != 0) passed_ = op.mark;
        }
        moved_.notify_all();
    }

    std::vector<Bytes>& slots_;
    std::mutex mu_;
    std::condition_variable moved_;
    std::deque<Op> ops_;
    size_t passed_ = 0, done_ops_ = 0, awaited_ = 0;
    bool busy_ = false, stop_ = false;
    std::atomic<int> calls_{0};
    std::thread own_;
};

constexpr int32_t kBuffers = -7;   // a lent slot: the prompt path's buffers

// The tiers: kMain slots on the main card, the last kLend of them lendable and their experts in RAM too; kPeer on the peer,
// which holds the only copy of its experts (--peer-exclusive); the rest in RAM, with kFree places free.
struct Tiers {
    static constexpr int kExperts = 400, kMain = 120, kLend = 70, kPeer = 160, kFree = 24;
    std::vector<Bytes> main_slots = std::vector<Bytes>(kMain), peer_slots = std::vector<Bytes>(kPeer), ram;
    std::vector<int32_t> host_res = std::vector<int32_t>(kExperts, -1), peer_res = host_res, place = host_res;
    std::vector<int32_t> free_places;
    std::vector<uint32_t> use = std::vector<uint32_t>(kExperts, 0);
    std::vector<LentEntry> lent;
    int wrong = 0, missing = 0, peer_took = 0;

    explicit Tiers(Rng& rng) {
        std::vector<int32_t> e(kExperts);
        std::iota(e.begin(), e.end(), 0);
        for (size_t i = e.size(); i > 1; --i) std::swap(e[i - 1], e[rng.below(i)]);
        for (int i = 0; i < kExperts; ++i) {
            const int32_t x = e[(size_t) i];
            if (i < kMain) {
                host_res[(size_t) x] = i;
                main_slots[(size_t) i].set(x);
            } else if (i < kMain + kPeer) {
                peer_res[(size_t) x] = i - kMain;
                peer_slots[(size_t) (i - kMain)].set(x);
            }
            if ((i >= kMain - kLend && i < kMain) || i >= kMain + kPeer) {
                place[(size_t) x] = (int32_t) ram.size();
                ram.emplace_back().set(x);
            }
            use[(size_t) x] = (uint32_t) rng.below(40);
        }
        for (int i = 0; i < kFree; ++i) {
            free_places.push_back((int32_t) ram.size());
            ram.emplace_back();
        }
    }
    const uint8_t* blob(int32_t e) const { return (const uint8_t*) &ram[(size_t) place[(size_t) e]]; }

    void lend() {
        for (int32_t e = 0; e < kExperts; ++e)
            if (host_res[(size_t) e] >= kMain - kLend) {
                lent.emplace_back(e, host_res[(size_t) e]);
                main_slots[(size_t) host_res[(size_t) e]].set(kBuffers);
                host_res[(size_t) e] = -1;
            }
    }
    bool give_back(LoanReturn& r, Card& card) {
        card.reset();
        order_loan_return(lent, use, {});
        std::vector<const uint8_t*> from;
        for (const auto& [e, s] : lent) from.push_back(blob(e));
        return r.start(lent, std::move(from), (size_t) kExperts, card);
    }
    // a window that routes every expert: each is computed where the tables say
    void window() {
        for (int32_t e = 0; e < kExperts; ++e) {
            const size_t i = (size_t) e;
            if (host_res[i] >= 0) wrong += !main_slots[(size_t) host_res[i]].is(e);
            else if (peer_res[i] >= 0) wrong += !peer_slots[(size_t) peer_res[i]].is(e);
            else if (place[i] >= 0) wrong += !ram[(size_t) place[i]].is(e);
            else ++missing;
        }
    }
    int32_t pick(Rng& rng, const std::vector<int32_t>& from) const { return from.empty() ? -1 : from[rng.below(from.size())]; }
    // `out` leaves slot `at` for `in`: out's bytes go to a free place unless it has one, in's place is free once it is there
    bool exchange(std::vector<Bytes>& slots, std::vector<int32_t>& res, int32_t in, int32_t out, bool keeps_place) {
        const int32_t at = res[(size_t) out];
        if (place[(size_t) out] < 0) {
            if (free_places.empty()) return false;
            place[(size_t) out] = free_places.back();
            free_places.pop_back();
            ram[(size_t) place[(size_t) out]].set(out);
        }
        res[(size_t) out] = -1;
        slots[(size_t) at] = ram[(size_t) place[(size_t) in]];
        res[(size_t) in] = at;
        if (!keeps_place) {
            free_places.push_back(place[(size_t) in]);
            place[(size_t) in] = -1;
        }
        return true;
    }
    // a round as the engine makes it (tiers.cpp): the main card takes the experts in RAM it routes most against residents,
    // the peer then those "no card holds" (r0), and neither touches what the return reserves.  `claims` false: the peer's
    // round as it was before the claim.
    void round(Rng& rng, const LoanReturn& r, bool claims) {
        for (int k = 0; k < 3; ++k) {
            std::vector<int32_t> in, out;
            for (int32_t e = 0; e < kExperts; ++e) {
                const size_t i = (size_t) e;
                if (r.reserves(i)) continue;
                if (host_res[i] >= 0) out.push_back(e);
                else if (peer_res[i] < 0 && place[i] >= 0) in.push_back(e);
            }
            const int32_t a = pick(rng, in), b = pick(rng, out);
            // a lendable slot's expert keeps its place in RAM, whoever it is
            if (a >= 0 && b >= 0) exchange(main_slots, host_res, a, b, host_res[(size_t) b] >= kMain - kLend);
        }
        std::vector<int32_t> r0 = host_res;
        if (claims) r.claim(r0);
        for (int k = 0; k < 4; ++k) {
            std::vector<int32_t> in, out;
            for (int32_t e = 0; e < kExperts; ++e) {
                const size_t i = (size_t) e;
                if (peer_res[i] >= 0) out.push_back(e);
                else if (r0[i] < 0 && place[i] >= 0) in.push_back(e);
            }
            const int32_t a = pick(rng, in), b = pick(rng, out);
            if (a < 0 || b < 0) continue;
            peer_took += r.reserves((size_t) a);
            exchange(peer_slots, peer_res, a, b, false);
        }
    }
    uint64_t hash() const {
        uint64_t h = 1469598103934665603ull;
        for (const std::vector<int32_t>* t : {&host_res, &peer_res})
            for (const int32_t v : *t) { h ^= (uint32_t) v; h *= 1099511628211ull; }
        return h;
    }
};

// Windows and rounds beside a return whose card runs when the test says: any interleaving, the same on every run.
void interleavings(bool claims) {
    int64_t wrong = 0, missing = 0, took = 0, runs = 0, partial = 0;
    for (uint64_t seed = 0; seed < 300; ++seed) {
        Rng rng{seed * 7919 + 1};
        Tiers t(rng);
        Card card(t.main_slots);
        LoanReturn r;
        t.lend();
        const std::vector<LentEntry> before = t.lent;
        t.window();   // the lent experts are the CPU's
        CHECK(t.give_back(r, card) && r.active() && r.size() == before.size());
        const size_t ops = r.size() + r.batches();
        size_t back = 0;
        for (int w = 0; r.active(); ++w) {
            card.run(rng.below(14), ops);
            if (const auto n = r.take(0, SIZE_MAX, t.host_res)) back = *n;
            for (const auto& [e, s] : before)
                partial += r.active() && t.host_res[(size_t) e] == s;
            t.window();
            if (rng.below(3) != 0) t.round(rng, r, claims);
            card.run(rng.below(10), ops);   // beside the window
            CHECK(w < 1000);
            if (w >= 1000) return;
        }
        CHECK(back == before.size() && r.error().empty() && !r.reserves((size_t) before[0].first));
        t.window();
        CHECK(card.most_queued <= kLoanBatchesAhead * kLoanReturnBatch);
        wrong += t.wrong; missing += t.missing; took += t.peer_took;
        ++runs;
    }
    CHECK(missing == 0 && partial > 0);
    if (claims) CHECK(wrong == 0 && took == 0);
    else CHECK(wrong > 0 && took > 0);   // without the claim the peer takes returning experts, and their RAM places serve others
    std::printf("loan_return_test: %lld returns beside windows and rounds%s: %lld experts read wrong, %lld returning ones taken by "
                "the peer\n", (long long) runs, claims ? "" : " (the peer's rounds not told)", (long long) wrong, (long long) took);
}

// The same with a card that runs by itself.  `fixed`: each window takes four batches more.  Returns the tables at each window.
std::vector<uint64_t> live(uint64_t card_seed, unsigned pause_us, bool fixed) {
    Rng rng{42};
    Tiers t(rng);
    std::vector<uint64_t> seen;
    {
        Card card(t.main_slots);
        card.start(card_seed, pause_us);
        LoanReturn r;
        for (int read = 0; read < 2; ++read) {
            t.lent.clear();
            t.lend();
            CHECK(t.give_back(r, card));
            for (size_t w = 0; w < 12; ++w) {
                const size_t n = fixed ? w * 4 : 0;
                (void) r.take(n, fixed ? n : SIZE_MAX, t.host_res);
                seen.push_back(t.hash());
                t.window();
                t.round(rng, r, true);
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            // the next read, a sleep or a K/V that grows: the whole cache first
            const auto back = r.take(SIZE_MAX, SIZE_MAX, t.host_res);
            CHECK((back.has_value() ? *back == t.lent.size() : true) && !r.active() && r.error().empty());
            for (const auto& [e, s] : t.lent) CHECK(t.host_res[(size_t) e] >= 0 || t.peer_res[(size_t) e] >= 0 || t.place[(size_t) e] >= 0);
            t.window();
        }
    }
    CHECK(t.wrong == 0 && t.missing == 0 && t.peer_took == 0);
    return seen;
}

// A card that fails: what had landed is resident, the rest stays the CPU's, nothing is left to write a slot, and the next
// return works.
void failures() {
    struct Case { Call call; int at; size_t back; };   // `back`: the experts that come back, SIZE_MAX: at least none
    const Case cases[] = {{Call::Attach, 0, 0}, {Call::Copy, 0, 0}, {Call::Copy, 20, 16}, {Call::Copy, 40, 32}, {Call::Mark, 0, 0},
                          {Call::Mark, 2, 32}, {Call::Wait, 0, SIZE_MAX}, {Call::Wait, 2, SIZE_MAX}, {Call::Landed, 0, SIZE_MAX}};
    for (const Case& c : cases)
        for (const bool whole : {false, true}) {
            Rng rng{99};
            Tiers t(rng);
            Card card(t.main_slots);
            LoanReturn r;
            t.lend();
            card.fail = c.call;
            card.fail_at = c.at;
            card.start(5, 20);
            CHECK(t.give_back(r, card));
            std::optional<size_t> back;
            for (int w = 0; r.active() && w < 100000; ++w) {
                back = whole ? r.take(SIZE_MAX, SIZE_MAX, t.host_res) : r.take(0, SIZE_MAX, t.host_res);
                t.window();
                if (!back) std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            const bool asked = c.call != Call::Landed || !whole;   // a whole return never asks, it waits
            CHECK(back.has_value() && !r.active() && r.error().empty() == !asked && card.queued() == 0);
            if (c.back != SIZE_MAX) CHECK(*back == c.back);
            if (c.call != Call::Landed) CHECK(card.drained);
            size_t resident = 0;
            for (const auto& [e, s] : t.lent) resident += t.host_res[(size_t) e] == s;
            CHECK(resident == *back && !r.reserves((size_t) t.lent.back().first));
            t.window();
            CHECK(t.wrong == 0 && t.missing == 0);
            // the next read's loan, from what is left
            card.fail = Call::None;
            t.lent.clear();
            t.lend();
            if (t.lent.empty()) continue;
            CHECK(t.give_back(r, card) && r.take(SIZE_MAX, SIZE_MAX, t.host_res) == t.lent.size() && r.error().empty());
            t.window();
            CHECK(t.wrong == 0);
        }
}

}  // namespace

int main() {
    interleavings(true);
    interleavings(false);

    // the order of the copies: what the prompt routed most first
    {
        Rng rng{3};
        Tiers t(rng);
        Card card(t.main_slots);
        LoanReturn r;
        CHECK(!r.start({}, {}, 4, card) && !r.active() && r.take(0, 1, t.host_res) == std::nullopt);
        t.lend();
        card.start(1, 0);
        CHECK(t.give_back(r, card) && !t.give_back(r, card));   // one return at a time
        CHECK(r.take(SIZE_MAX, SIZE_MAX, t.host_res) == t.lent.size());
        CHECK(card.order.size() == t.lent.size());
        for (size_t i = 1; i < card.order.size(); ++i)
            CHECK(t.use[(size_t) card.order[i - 1]] >= t.use[(size_t) card.order[i]]);
    }

    // a card of its own speed: at fixed windows the tables do not depend on it, as the copies land they may
    const std::vector<uint64_t> fixed = live(1, 0, true);
    for (uint64_t seed = 2; seed < 10; ++seed) CHECK(live(seed, (unsigned) (seed * 20), true) == fixed);
    size_t differ = 0;
    const std::vector<uint64_t> first = live(1, 0, false);
    for (uint64_t seed = 2; seed < 10; ++seed) differ += live(seed, (unsigned) (seed * 20), false) != first;
    CHECK(differ > 0);
    std::printf("loan_return_test: at fixed windows 9 card speeds give the same tables; as the copies land, %zu of 8 differ\n", differ);

    failures();

    std::printf(g_fail ? "loan_return_test: %d FAILED\n" : "loan_return_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
