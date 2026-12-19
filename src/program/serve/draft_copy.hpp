// src/program/serve/draft_copy.hpp - (Lapilli) the draft rows of a verify window, copied from a buffer of drafts.
//
// A window is T rows: row 0 the last token, rows 1 .. T - 1 its drafts.  The drafts come from buffers of max_window()
// entries (SessionRequest's drafts_ and sbuf_), but a quality gate's teacher-forced window (score=, ppl_t=) can be
// max_verify_window() rows: on Gemma 4, 16 rows against a drafter's 7.  Copied without a bound, such a window reads
// 15 drafts from a buffer of 7, 32 bytes past a heap block, and faults whenever the block ends where the heap has
// committed no more memory.  The gate writes its forced tokens over every row after the copy: only the read mattered.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::program::serve {

/// window[1 .. T) = src[0 .. T - 1), at most `src_n` of them: rows past the source keep what they held.  Returns
/// how many rows it wrote.  A window whose T - 1 drafts fit the source (every window outside a quality gate) copies
/// as before.
inline int copy_drafts(int32_t* window, int T, const int32_t* src, size_t src_n) {
    const int n = T <= 1 ? 0 : (size_t) (T - 1) < src_n ? T - 1 : (int) src_n;
    for (int i = 1; i <= n; ++i) window[(size_t) i] = src[(size_t) i - 1];
    return n;
}

}  // namespace basalt::program::serve
