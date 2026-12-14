// include/basalt/models/qwen4exp/prefill/kept_weights.hpp - (Lapilli) what a product engine remembers of its buffers: which weights
// its scratch still holds in the form its products take, and which rows already have that form.  Host only, no launch here.
//
// A read in two lanes (state.hpp, Lane) takes both halves of a chunk through a layer one after the other, with the same matrices.
// The first lane converts them; the second one finds the values in the scratch.  Everything runs on one stream, conversions and
// products alike: a product queued after a conversion reads its values, and one queued before another conversion takes their
// place has read them by then.  So a place may be given again as soon as no later product will ask for what it holds.
#pragma once

#include <cstdint>

namespace basalt::prefill {

/// The scratch of `room` values, as one set of matrices at a time.
class KeptWeights {
public:
    struct Place {
        int64_t at = 0;       ///< the first value's place in the scratch
        bool ready = false;   ///< the values are there
    };
    /// A new set: nothing converted before is read again (another layer's products begin, or the scratch may have held something
    /// else since: a read starts, the buffers moved).  `keep`: what is converted from now on stays for the products that ask
    /// for it again; otherwise each matrix takes the scratch's start, and the next one its place.
    void start(bool keep) {
        n_ = 0;
        end_ = 0;
        keep_ = keep;
    }
    /// The place of the `elems` values a product takes from the matrix `w`.  Not ready: the caller converts them there first.
    Place of(const void* w, int64_t elems, int64_t room) {
        if (!keep_) return {};
        if (const int i = find(w, elems); i >= 0) return {kept_[i].at, true};
        const int64_t at = passing(elems, room);
        if (n_ < kMost) {
            kept_[n_++] = {w, elems, at};
            end_ = at + (elems + kAlign - 1) / kAlign * kAlign;
        }
        return {at, false};
    }
    /// The place of values one product reads and no other: behind the kept ones, or at the start when they leave too little
    /// room, and then the set is dropped.
    int64_t passing(int64_t elems, int64_t room) {
        if (end_ + elems > room) {
            n_ = 0;
            end_ = 0;
        }
        return end_;
    }
    int size() const { return n_; }
    /// Whether `of` would find the matrix's values there.
    bool holds(const void* w, int64_t elems) const { return keep_ && find(w, elems) >= 0; }

    static constexpr int kMost = 24;          ///< matrices of a set
    static constexpr int64_t kAlign = 256;    ///< values: 512 bytes, the alignment the scratch itself has

private:
    struct Entry {
        const void* w;
        int64_t elems, at;
    };
    int find(const void* w, int64_t elems) const {
        for (int i = 0; i < n_; ++i)
            if (kept_[i].w == w && kept_[i].elems == elems) return i;
        return -1;
    }
    Entry kept_[kMost] = {};
    int n_ = 0;
    int64_t end_ = 0;
    bool keep_ = false;
};

/// The room, in values, of what two lanes multiply by in one step of the first one: the last layer's shared expert (`shared` wide) and
/// its gate, this layer's GDN (a product of `conv` rows, two of `value`, two of `gdn_v`) or attention (keys and values of 512,
/// queries and gates of 2 `value`, the output, the indexer's `index` rows), the hyper-connections' injections, this router and the
/// next one; then the largest matrix that only passes, a hyper-connection's low-rank one.
constexpr int64_t step_weights(int64_t embd, int64_t conv, int64_t value, int64_t gdn_v, int64_t index, int64_t shared, int64_t lowrank,
                               int64_t streams, int64_t experts) {
    const int64_t gdn = embd * (conv + 2 * value + 2 * gdn_v), qsa = embd * (2 * 512 + 3 * value + index);
    const int64_t kept = embd * (3 * shared + 1) + (gdn > qsa ? gdn : qsa) + 2 * streams * streams * embd + 2 * experts * embd;
    return kept + streams * embd * lowrank + KeptWeights::kMost * KeptWeights::kAlign;
}

/// Which of the caller's buffers hold FP16 images where a product expects BF16 rows: a lane's mixed rows each, and what a layer
/// writes for one block of products.
class F16Rows {
public:
    /// The rows at `X` are images from now on, or BF16 again.  False: no place left to remember it.
    bool set(const uint16_t* X, bool on) {
        if (X == nullptr || has(X) == on) return true;
        for (const uint16_t*& r : at_)
            if (r == (on ? nullptr : X)) {
                r = on ? X : nullptr;
                return true;
            }
        return false;
    }
    bool has(const uint16_t* X) const {
        for (const uint16_t* r : at_)
            if (X != nullptr && r == X) return true;
        return false;
    }
    void clear() {
        for (const uint16_t*& r : at_) r = nullptr;
    }

private:
    const uint16_t* at_[4] = {};
};

}  // namespace basalt::prefill
