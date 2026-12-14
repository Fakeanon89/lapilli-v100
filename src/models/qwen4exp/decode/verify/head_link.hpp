// src/models/qwen4exp/decode/verify/head_link.hpp - the exact head split's hand-offs, when kernels carry them.
//
// (Lapilli) The split's cards meet in host memory: this card's input goes to the peer, the peer's logits come back into this
// card's rows.  Copies recorded in the window's graph moved them.  A card has one engine for the copies towards it, which keeps
// the queue it works on while that queue has work: beside a prompt's loan coming back (LoanReturn) the window's last copy got its
// turn behind the last expert, and the first word with it.  Kernels that read and write the mapped memory queue behind nothing
// (kernels::copy_from_mapped, 16 bytes at a time), and a solo window is about 1 % shorter with them at any time (two V100s).
// Host only, the kernel behind `copy`, for the test.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::core::verify_detail {

/// Whether those kernels can carry a split at row `first` of `n_vocab`, an input of `input_bytes` a window row: every piece
/// is whole 16-byte words and starts on one (the buffers themselves do).
inline bool head_link_fits(int64_t first, int64_t n_vocab, size_t input_bytes) {
    return first > 0 && first < n_vocab && first % 4 == 0 && n_vocab % 4 == 0 && input_bytes > 0 && input_bytes % 16 == 0;
}

/// One card's share of the logits into its place: T rows of `count` values, one after the other at `from`, into the values
/// [first, first + count) of the T rows of `n_vocab` at `logits`.  `copy(dst, src, n)` moves n floats.
template <class Copy>
void head_link_place(float* logits, const float* from, int64_t first, int64_t count, int64_t n_vocab, int T, Copy copy) {
    for (int64_t t = 0; t < T; ++t) copy(logits + t * n_vocab + first, from + t * count, count);
}

}  // namespace basalt::core::verify_detail
