// tests/program/host_guard_test.cpp - (Lapilli) the draft copy of a decode window, read against a guard page.
//
//     host_guard_test
//
// A quality gate's teacher-forced window (score=, ppl_t=16) can be wider than the buffers its drafts come from: on
// Gemma 4, max_verify_window() is 16 rows and max_window() is 7 drafts.  A copy that does not stop at its source reads
// past a heap block, and faults only when that block happens to end where the heap's committed memory ends.  Here the
// source ends exactly where a page that cannot be read begins, so such a read faults on every run.
//
// Checked, each in a probe that reports a fault instead of dying (Windows: SEH; elsewhere: a child process):
//   - the guard itself: the last element reads, the next one faults (else the test proves nothing and fails);
//   - copy_drafts with T = 16 and 7 drafts (the gate's window on Gemma 4): no fault, 7 rows written, rows 8 to 15
//     untouched;
//   - an empty buffer with T = 16: no read at all;
//   - a user's windows, T <= drafts + 1 (8, 4, 2, 1, 0): every row as an unbounded copy writes it, the last draft read
//     and no further.
// Without the bound in copy_drafts, the second and third checks fault: KO, and the test goes on.  A probe that fails
// otherwise (no child, or a child that dies of something else) fails its check too.
#include "program/serve/draft_copy.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "../platform/guard_pages.hpp"   // the guarded buffer and the fault probe: the OS calls live there

namespace {

using basalt::program::serve::copy_drafts;
using basalt::test::GuardedInts;
using basalt::test::Probe;
using basalt::test::probe;

struct Call {
    int32_t* window;
    int T;
    const int32_t* src;
    size_t src_n;
    int written;
    const int32_t* read_at;   // for the guard's own check: one int read there
};

void do_copy(void* a) {
    Call* c = (Call*) a;
    c->written = copy_drafts(c->window, c->T, c->src, c->src_n);
}
void do_read(void* a) {
    Call* c = (Call*) a;
    const volatile int32_t* p = c->read_at;
    c->written = *p;
}

int bad = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "OK" : "KO", what);
    if (!ok) ++bad;
}

}  // namespace

int main() {
    // the guard: the 7th value reads, the 8th faults
    GuardedInts g(7);
    check(g.ok(), "the guarded buffer is allocated");
    if (!g.ok()) {
        std::printf("HOST-GUARD-TEST KO %d\n", bad);
        return 1;
    }
    for (int i = 0; i < 7; ++i) g.data()[i] = 100 + i;
    Call r{nullptr, 0, nullptr, 0, 0, g.data() + 6};
    check(probe(&do_read, &r) == Probe::clean && r.written == 106, "the guard: the last value reads");
    r.read_at = g.data() + 7;
    check(probe(&do_read, &r) == Probe::fault, "the guard: one value further faults (else nothing below is proven)");

    // the quality gate's window on Gemma 4: 16 rows, 7 drafts
    int32_t w[16];
    for (int32_t& x : w) x = -1;
    Call c{w, 16, g.data(), g.size(), -9, nullptr};
    const Probe p16 = probe(&do_copy, &c);
    check(p16 == Probe::clean, "copy_drafts(T=16, 7 drafts) reads no further than its source");
    if (p16 == Probe::clean) {
        bool rows = c.written == 7 && w[0] == -1;
        for (int i = 1; i <= 7; ++i) rows = rows && w[i] == 100 + i - 1;
        for (int i = 8; i < 16; ++i) rows = rows && w[i] == -1;
        check(rows, "copy_drafts(T=16, 7 drafts): rows 1 to 7 written, row 0 and rows 8 to 15 untouched, 7 returned");
    }

    // an empty buffer: nothing to read
    GuardedInts e(0);
    for (int32_t& x : w) x = -1;
    Call ce{w, 16, e.data(), 0, -9, nullptr};
    const bool empty_ok = e.ok() && probe(&do_copy, &ce) == Probe::clean && ce.written == 0 && w[1] == -1;
    check(empty_ok, "copy_drafts(T=16, no draft) reads nothing");

    // a user's windows (T <= drafts + 1): the rows an unbounded copy writes, the last draft read and none past it
    const int widths[] = {8, 4, 2, 1, 0};
    for (const int T : widths) {
        for (int32_t& x : w) x = -1;
        Call u{w, T, g.data(), g.size(), -9, nullptr};
        bool ok = probe(&do_copy, &u) == Probe::clean && u.written == (T > 1 ? T - 1 : 0);
        for (int i = 1; i < 16; ++i) ok = ok && w[i] == (i < T ? 100 + i - 1 : -1);
        char what[96];
        std::snprintf(what, sizeof what, "copy_drafts(T=%d, 7 drafts): the rows an unbounded copy writes", T);
        check(ok, what);
    }

    std::printf("HOST-GUARD-TEST %s", bad == 0 ? "OK\n" : "KO ");
    if (bad != 0) std::printf("%d\n", bad);
    return bad == 0 ? 0 : 1;
}
