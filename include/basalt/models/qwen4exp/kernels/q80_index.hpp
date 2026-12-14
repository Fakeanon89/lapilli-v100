// include/basalt/models/qwen4exp/kernels/q80_index.hpp - (Lapilli, V100) the draft head's pick through an index of a Q8_0 head
// (basalt/kernels/head_index.hpp) whose rows are kept in bit planes (q80_vhead.hpp).
//
// Every token of the vocabulary can be drafted.  The subset the Flash-Next's pack carries (40,525 tokens, 65,774 more after one of
// those) leaves out 9 to 11 % of the tokens of French text, 1 to 3 % of English and code, and each one ends a chain.  Measured on
// 22,484 steps of its drafter: the index's pick is the whole head's best row 99.2 % of the time (99.6 % weighted by chance) and its
// chance is within 0.03 of the whole head's (from 0.3 up); 54 us a pick, 70 for the two-stage argmax of the subset.  Written text, 32
// prompts of 300 tokens, the subset against the index (2 x V100, UD-Q4_K_XL): French +7.9 % (+-1.5), code +4.7 % (+-1.5), English
// +2.1 % (+-1.1), Chinese +1.1 % (+-1.3), reasoning 0.0 % (+-2.1).
#pragma once

#include "basalt/kernels/head_index.hpp"

namespace basalt::kernels {

/// Whether the pick reads a head of `cols` columns (the widths a head is kept in planes for: 2048, 2560).
bool q80_index_cols(int64_t cols);

/// The index's pick for one row: `x_q8_1` its q8_1 activations (native_quantize_q8_1, n_in = ix.cols), ix.head the head's plane rows.
/// `out_id` the token, `out_prob` its probability among the rows scored.  One launch on `stream`; capturable.
void q80_index_pick(const HeadIndex& ix, const void* x_q8_1, int* out_id, float* out_prob, void* stream);

}  // namespace basalt::kernels
