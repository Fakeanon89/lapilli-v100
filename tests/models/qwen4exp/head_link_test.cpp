// (Lapilli) The exact head split's hand-offs by kernels (decode/verify/head_link.hpp): which splits they fit, and that both
// cards' shares land where the copies of an ordinary window put them.  CPU only: the kernel is a copy of whole 16-byte words.
#include "models/qwen4exp/decode/verify/head_link.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using basalt::core::verify_detail::head_link_fits;
using basalt::core::verify_detail::head_link_place;

int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++failures;
    std::printf("FAILED: %s\n", what);
}

struct Floats {   // on 16 bytes, as a card's buffers are
    Floats(size_t count, float v) : room(count + 4, v) {
        size_t off = 0;
        while ((uintptr_t) (room.data() + off) % 16 != 0) ++off;
        p = room.data() + off;
    }
    Floats(const Floats&) = delete;
    Floats& operator=(const Floats&) = delete;
    std::vector<float> room;
    float* p = nullptr;
};

// kernels::copy_from_mapped's own conditions
void words(float* dst, const float* src, int64_t n) {
    check(n % 4 == 0 && (uintptr_t) dst % 16 == 0 && (uintptr_t) src % 16 == 0, "a piece is not whole 16-byte words");
    std::memcpy(dst, src, (size_t) n * sizeof(float));
}

// a window of T rows split at `first`: this card's share, then the peer's, against each row's own values
void split(int64_t first, int64_t n_vocab, int T) {
    const int64_t rest = n_vocab - first;
    Floats own((size_t) (T * first), 0.0f), peer((size_t) (T * rest), 0.0f), logits((size_t) ((T + 1) * n_vocab), -1.0f);
    const auto value = [&](int64_t t, int64_t i) { return (float) (t * 1000003 % 911 * 4096 + i % 4093); };
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t i = 0; i < first; ++i) own.p[t * first + i] = value(t, i);
        for (int64_t i = 0; i < rest; ++i) peer.p[t * rest + i] = value(t, first + i);
    }
    int copies = 0;
    const auto copy = [&](float* d, const float* s, int64_t n) { ++copies; words(d, s, n); };
    head_link_place(logits.p, own.p, 0, first, n_vocab, T, copy);
    head_link_place(logits.p, peer.p, first, rest, n_vocab, T, copy);
    check(copies == 2 * T, "one copy a row and a card");
    bool right = true, outside = true;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t i = 0; i < n_vocab; ++i) right = right && logits.p[t * n_vocab + i] == value(t, i);
    for (int64_t i = 0; i < n_vocab; ++i) outside = outside && logits.p[T * n_vocab + i] == -1.0f;
    check(right, "a logit is not in its place");
    check(outside, "a row past the window was written");
}
}  // namespace

int main() {
    // the split of Qwen3.8-Flash-Next's head over two equal cards, its input rows of 2560 values (80 blocks of 36 bytes)
    check(head_link_fits(141056, 248320, 80 * 36), "Flash-Next's split");
    check(head_link_fits(4, 8, 16), "the smallest split");
    check(!head_link_fits(0, 248320, 2880), "no split");
    check(!head_link_fits(248320, 248320, 2880), "the peer without a row");
    check(!head_link_fits(141054, 248320, 2880), "a split inside a 16-byte word");
    check(!head_link_fits(141056, 248322, 2880), "rows that do not start on 16 bytes");
    check(!head_link_fits(141056, 248320, 0), "no input");
    check(!head_link_fits(141056, 248320, 36), "an input row of one block");
    for (int T = 1; T <= 8; ++T) split(141056, 248320, T);
    for (const int64_t first : {4, 8, 60}) split(first, 64, 3);
    if (failures == 0) std::printf("head_link_test: passed\n");
    return failures != 0;
}
