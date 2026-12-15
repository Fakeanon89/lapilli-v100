// include/basalt/core/read_as.hpp - what a conversation's cells were written with, beside its tokens.
#pragma once

#include <cstdint>

namespace basalt::core {

/// What a conversation's cells were written with, beside its tokens and pictures: the control vector on or off (`cvec`),
/// and (Lapilli) the adapters' mix (`mix`: 0 for the model alone, else a key of the mix's adapter files and forces, below
/// 2^63, lora::mix_key).  A conversation goes on only under the same: the cells another wrote give other words.
struct ReadAs {
    bool cvec = true;
    uint64_t mix = 0;
    bool operator==(const ReadAs&) const = default;
};

/// The model alone, with or without the control vector.
inline ReadAs read_as(bool cvec) { return ReadAs{cvec, 0}; }

}  // namespace basalt::core
