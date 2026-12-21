// tests/platform/guard_pages.hpp - (Lapilli) a guarded buffer and a fault probe, for the tests that read against a page no one
// may read or write.  The OS calls live here, beside the platform backends' own tests, so the tests that use them keep none
// (tools/check_platform_boundary.sh).
//
// GuardedInts(n): n int32 values whose last one ends exactly where such a page begins, so one read past them faults on every
// run.  probe(fn, arg): runs fn(arg) and says whether it returned, faulted on a memory access, or could not be probed
// (Windows: SEH in this process; elsewhere: a child process, then fn again here when the child ran clean, for its results).
#pragma once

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

namespace basalt::test {

inline size_t guard_page_size() {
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
        const size_t page = guard_page_size();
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
        munmap(base_, body_ + guard_page_size());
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

// what a probe saw: fn returned, fn faulted on a memory access, or the probe itself failed
enum class Probe { clean, fault, broken };

#if defined(_WIN32)
// no object with a destructor in this function: __try has nothing to unwind
inline Probe probe(void (*fn)(void*), void* arg) {
    __try {
        fn(arg);
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return Probe::fault;
    }
    return Probe::clean;
}
#else
inline Probe probe(void (*fn)(void*), void* arg) {
    std::fflush(stdout);   // the child must not print again what this process holds in its buffer
    const pid_t pid = fork();
    if (pid == 0) {
        const struct rlimit no_core = {0, 0};
        setrlimit(RLIMIT_CORE, &no_core);   // a fault can be the expected result: no core file for it
        fn(arg);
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
    fn(arg);   // no fault in the child, the same mappings here: run it again for its results
    return Probe::clean;
}
#endif

}  // namespace basalt::test
