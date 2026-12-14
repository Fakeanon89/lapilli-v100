// tests/models/qwen4exp/prefill/kept_weights_test.cpp - (Lapilli) what the prompt path's products may read again (kept_weights.hpp): a
// scratch is played as an array of which matrix each value comes from, so a product that would read another one's values, or
// values written before the buffers moved, shows.  Host only.
#include "basalt/models/qwen4exp/prefill/kept_weights.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cstdio>
#include <random>
#include <string>
#include <vector>

using basalt::prefill::F16Rows;
using basalt::prefill::KeptWeights;
using basalt::prefill::step_weights;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_fail;
    std::printf("FAIL: %s\n", what.c_str());
}

// a product engine's scratch (Gemm): `product` converts when it must, then reads
struct Engine {
    KeptWeights kept;
    std::vector<const void*> mem;   // a value in each 128
    int64_t room;
    long made = 0, read = 0;
    explicit Engine(int64_t values) : mem((size_t) (values / KeptWeights::kAlign)), room(values / KeptWeights::kAlign * KeptWeights::kAlign) {}
    static int64_t cells(int64_t v) { return (v + KeptWeights::kAlign - 1) / KeptWeights::kAlign; }
    void write(int64_t at, int64_t elems, const void* w) {
        for (int64_t i = at / KeptWeights::kAlign; i < at / KeptWeights::kAlign + cells(elems); ++i) mem[(size_t) i] = w;
    }
    bool holds(int64_t at, int64_t elems, const void* w) const {
        for (int64_t i = at / KeptWeights::kAlign; i < at / KeptWeights::kAlign + cells(elems); ++i)
            if (mem[(size_t) i] != w) return false;
        return true;
    }
    void product(const void* w, int64_t elems) {
        const bool there = kept.holds(w, elems);
        const KeptWeights::Place p = kept.of(w, elems, room);
        check(there == p.ready, "holds says what of finds");
        check(p.at >= 0 && p.at % KeptWeights::kAlign == 0 && p.at + elems <= room, "a place inside the scratch");
        if (!p.ready) {
            write(p.at, elems, w);
            ++made;
        }
        ++read;
        check(holds(p.at, elems, w), "a product reads its own matrix");
    }
    void pass(const void* w, int64_t elems) {
        const int64_t at = kept.passing(elems, room);
        check(at + elems <= room, "a passing matrix inside the scratch");
        write(at, elems, w);
        check(holds(at, elems, w), "a passing matrix is read whole");
    }
    void moved() {   // the loan went back, or another layout: the memory holds something else
        for (const void*& m : mem) m = this;
    }
};

}  // namespace

int main() {
    char id[4096];   // addresses to name matrices by

    {   // nothing is kept unless asked for
        Engine e(1 << 16);
        e.kept.start(false);
        for (int k = 0; k < 5; ++k) {
            const KeptWeights::Place p = e.kept.of(&id[1], 1000, e.room);
            check(!p.ready && p.at == 0, "one matrix after the other at the start");
            e.product(&id[k], 1000);
        }
        check(e.made == 5 && e.kept.size() == 0, "each converted");
    }
    {   // a step of two lanes, for every shape built in: the second lane converts nothing
        for (const auto& s : basalt::models::qwen4exp::kShapes) {
            const int64_t N = s.embd, NE = 512, room = step_weights(N, s.conv(), s.value(), s.gdn_v, s.idx_dim + s.idx_q(), s.ff, s.lr, 4, NE);
            Engine e(room);
            for (int layer = 0; layer < 6; ++layer) {
                const char* o = &id[64 * layer];         // this layer's matrices; the shared expert is the last layer's
                const bool qsa = layer % 4 == 3;
                for (int lane = 0; lane < 2; ++lane) {
                    if (lane == 0) e.kept.start(true);
                    const long before = e.made;
                    e.product(o + 0, N * s.ff);
                    e.product(o + 1, N * s.ff);
                    e.product(o + 2, N * s.ff);
                    e.product(o + 3, N);
                    e.pass(o + 4, 4 * N * s.lr);
                    e.pass(o + 5, 4 * N * s.lr);
                    e.product(o + 6, 16 * N);
                    if (qsa) {
                        e.product(o + 7, 512 * N);
                        e.product(o + 8, 512 * N);
                        e.product(o + 9, 2 * s.value() * N);
                        e.product(o + 10, s.idx_dim * N);
                        e.product(o + 11, s.idx_q() * N);
                        e.product(o + 12, s.value() * N);
                    } else {
                        e.product(o + 7, s.conv() * N);
                        e.product(o + 8, s.value() * N);
                        e.product(o + 9, s.gdn_v * N);
                        e.product(o + 10, s.gdn_v * N);
                        e.product(o + 11, s.value() * N);
                    }
                    e.pass(o + 13, 4 * N * s.lr);
                    e.pass(o + 14, 4 * N * s.lr);
                    e.product(o + 15, 16 * N);
                    e.product(o + 16, NE * N);
                    e.product(o + 64 + 16, NE * N);      // the next layer's router, for the guess
                    check(lane == 0 || e.made == before, "the second lane converts nothing");
                }
            }
        }
    }
    {   // no room for the whole step: more conversions, never another matrix's values
        Engine e(40000);
        e.kept.start(true);
        for (int it = 0; it < 4; ++it)
            for (int k = 0; k < 7; ++k) e.product(&id[k], 9000 + 100 * k);
        check(e.made > 7, "it converted some again");
    }
    {   // more matrices than a set remembers
        Engine e(1 << 20);
        e.kept.start(true);
        for (int it = 0; it < 2; ++it)
            for (int k = 0; k < KeptWeights::kMost + 9; ++k) e.product(&id[k], 500);
        check(e.kept.size() <= KeptWeights::kMost, "a bounded set");
    }
    {   // the same address with another size is another matrix
        Engine e(1 << 16);
        e.kept.start(true);
        e.product(&id[0], 1000);
        check(!e.kept.of(&id[0], 2000, e.room).ready, "the size counts");
    }
    {   // random reads: lanes, single chunks, loans that go back, other models
        std::mt19937 rng(17);
        for (int game = 0; game < 400; ++game) {
            Engine e(20000 + (int64_t) (rng() % 200000));
            for (int read = 0; read < 6; ++read) {
                e.moved();
                e.kept.start(rng() % 4 != 0);   // Chunk::inputs: whatever is in the scratch is not this read's
                for (int step = 0; step < 12; ++step) {
                    if (rng() % 3 == 0) e.kept.start(rng() % 5 != 0);
                    for (int lane = 0; lane < 2; ++lane)
                        for (int k = 0; k < 10; ++k) {
                            const int w = (int) (rng() % 40);
                            if (w % 7 == 0) e.pass(&id[200 + w], 100 + 300 * (w % 5));
                            else e.product(&id[w], 100 + 317 * (w % 23));
                        }
                }
            }
        }
    }
    {   // the rows known as images
        uint16_t a[4], b[4];
        F16Rows r;
        check(!r.has(a) && !r.has(nullptr), "none at first");
        check(r.set(a, true) && r.set(a, true) && r.has(a) && !r.has(b), "one");
        check(!r.has(a + 1), "by the first row only");
        check(r.set(nullptr, true) && !r.has(nullptr), "no buffer, nothing to know");
        check(r.set(b, true) && r.set(a, false) && !r.has(a) && r.has(b), "BF16 again");
        check(r.set(a, false), "forgetting twice is nothing");
        check(r.set(a, true) && r.set(a + 1, true) && r.set(a + 2, true) && !r.set(a + 3, true), "four at most, and it says so");
        check(r.has(a + 2) && !r.has(a + 3), "the fifth is not known");
        r.clear();
        check(!r.has(a) && !r.has(b), "the buffers moved");
    }
    std::printf("kept_weights_test: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail != 0;
}
