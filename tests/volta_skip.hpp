// tests/volta_skip.hpp - (Lapilli) a test of kernels that no V100 runs (m16n8k16 or wider tensor cores, TMA, E2M1 and E4M3
// conversions) says so and exits 77 there.  The engine asks basalt::volta::card() before each of those launches.
#pragma once

#include "basalt/kernels/volta_card.hpp"

#include <cstdio>

inline bool skip_on_volta(const char* what) {
    if (!basalt::volta::card()) return false;
    std::printf("%s: not run on a V100: skipped\n", what);
    return true;
}

/// The bits a kernel gave when they were recorded: `upstream`'s (its card and its standard library's std::normal_distribution, which
/// draws the inputs), or `v100`'s, a V100 under Windows (MSVC draws other inputs, and a V100 sums in another order).  On a V100 with
/// another standard library nothing is recorded: the hash is printed, not judged.
inline bool frozen_bits_ok(unsigned long long got, unsigned long long upstream, unsigned long long v100, const char* what) {
    if (!basalt::volta::card()) return got == upstream;
#ifdef _MSVC_STL_VERSION   // Microsoft's standard library: the one the V100's bits were recorded with
    const bool ok = got == v100;
    std::printf("%s: a V100's recorded bits %016llx: %s\n", what, v100, ok ? "the same" : "DIFFERENT");
    return ok;
#else
    std::printf("%s: no bits recorded for a V100 with this standard library: not judged\n", what);
    return true;
#endif
}
