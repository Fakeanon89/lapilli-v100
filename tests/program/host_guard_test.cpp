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

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using basalt::program::serve::copy_drafts;

size_t page_size() {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (size_t) si.dwPageSize;
#else
    return (size_t) sysconf(_SC_PAGESIZE);
#endif
}

// n int32 values whose last one ends exactly where a page no one may read or write begins
class GuardedInts {
public:
    explicit GuardedInts(size_t n) : n_(n) {
        const size_t page = page_size();
        body_ = (n * sizeof(int32_t) + page - 1) / page * page;
        if (body_ == 0) body_ = page;
#if defined(_WIN32)
        base_ = (unsigned char*) VirtualAlloc(nullptr, body_ + page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        DWORD old = 0;
        if (base_ != nullptr && !VirtualProtect(base_ + body_, page, PAGE_NOACCESS, &old)) {
            VirtualFree(base_, 0, MEM_RELEASE);
            base_ = nullptr;
        }
#else
        void* p = mmap(nullptr, body_ + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        base_ = p == MAP_FAILED ? nullptr : (unsigned char*) p;
        if (base_ != nullptr && mprotect(base_ + body_, page, PROT_NONE) != 0) {
            munmap(base_, body_ + page);
            base_ = nullptr;
        }
#endif
        if (base_ != nullptr) data_ = (int32_t*) (base_ + body_ - n * sizeof(int32_t));
    }
    ~GuardedInts() {
        if (base_ == nullptr) return;
#if defined(_WIN32)
        VirtualFree(base_, 0, MEM_RELEASE);
#else
        munmap(base_, body_ + page_size());
#endif
    }
    GuardedInts(const GuardedInts&) = delete;
    GuardedInts& operator=(const GuardedInts&) = delete;
    bool ok() const { return data_ != nullptr; }
    int32_t* data() const { return data_; }
    size_t size() const { return n_; }

private:
    size_t n_ = 0, body_ = 0;
    unsigned char* base_ = nullptr;
    int32_t* data_ = nullptr;
};

struct Call {
    int32_t* window;
    int T;
    const int32_t* src;
    size_t src_n;
    int written;
    const int32_t* read_at;   // for the guard's own check: one int read there
};

void do_copy(Call* c) { c->written = copy_drafts(c->window, c->T, c->src, c->src_n); }
void do_read(Call* c) {
    const volatile int32_t* p = c->read_at;
    c->written = *p;
}

// what a probe saw: fn returned, fn faulted on a memory access, or the probe itself failed
enum class Probe { clean, fault, broken };

#if defined(_WIN32)
// no object with a destructor in this function: __try has nothing to unwind
Probe probe(void (*fn)(Call*), Call* c) {
    __try {
        fn(c);
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER
                                                                 : EXCEPTION_CONTINUE_SEARCH) {
        return Probe::fault;
    }
    return Probe::clean;
}
#else
Probe probe(void (*fn)(Call*), Call* c) {
    std::fflush(stdout);   // the child must not print again what this process holds in its buffer
    const pid_t pid = fork();
    if (pid == 0) {
        const struct rlimit no_core = {0, 0};
        setrlimit(RLIMIT_CORE, &no_core);   // a fault can be the expected result: no core file for it
        fn(c);
        _exit(0);
    }
    if (pid < 0) return Probe::broken;
    int st = 0;
    pid_t got = -1;
    do {
        got = waitpid(pid, &st, 0);
    } while (got < 0 && errno == EINTR);
    if (got != pid) return Probe::broken;
    if (WIFSIGNALED(st) && (WTERMSIG(st) == SIGSEGV || WTERMSIG(st) == SIGBUS)) return Probe::fault;
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        std::printf("   the probe's child ended otherwise (wait status %d)\n", st);
        return Probe::broken;
    }
    fn(c);   // no fault in the child, the same mappings here: run it again for its rows and its count
    return Probe::clean;
}
#endif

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
