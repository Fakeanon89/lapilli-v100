// src/program/serve/lora_book.hpp - (Lapilli) the adapters an engine placed (LORA LOAD), and a request's mix of them.
#pragma once

#include "basalt/kernels/lora.hpp"
#include "basalt/model/adapter.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <string>

namespace basalt::program::serve {

using LoraMix = basalt::kernels::lora::Mix;

/// The model alone: no adapter.
LoraMix lora_none();
inline bool lora_empty(const LoraMix& m) { return m.who[0] < 0; }
bool lora_uses(const LoraMix& m, int number);

/// The adapters LORA LOAD placed, by number (0 to kernels::lora::kAdapters - 1).  The protocol:
///   INFO lora=8                         the engine and its model take adapters (absent: an engine that cannot)
///   LORA LOAD <n> <text_only 0|1> <path>  -> LORA <n> rank=R tables=T bytes=B fingerprint=<16 hex> [note=<text>]
///   LORA DROP <n>                       -> LORA <n> dropped
///   GEN ... lora=<n>:<force>[,...]      a request's mix: at most four, forces finite in [-10, 10]; force 0 leaves it out
/// A refusal is `ERR lora: ...`.
class LoraBook {
public:
    struct Placed {
        bool on = false;
        uint64_t fingerprint = 0;
        int rank = 0, tables = 0;
        int64_t bytes = 0;
    };
    /// Whether an adapter was ever placed: from then on every request sets its session's mix, an empty one too.
    bool used = false;
    std::array<Placed, basalt::kernels::lora::kAdapters> at{};

    /// `text` (the GEN line's `lora=`) as a mix of placed adapters, in increasing number. False with the refusal in `err`.
    bool parse(const std::string& text, LoraMix& mix, std::string& err) const;
    /// The mix's key (core::ReadAs::mix): 0 for the model alone, else not 0 and below 2^63; the files' fingerprints and the
    /// forces, in increasing number, so the same files at the same forces give the same key whatever their numbers.
    uint64_t key(const LoraMix& mix) const;
    /// LORA LOAD or LORA DROP on `model`; `in_use(n)`: a running request's mix holds adapter n. The reply line, or false
    /// with the refusal in `err`.
    bool command(const std::string& line, basalt::model::LoadedModel& model, const std::function<bool(int)>& in_use,
                 std::string& reply, std::string& err);
};

}  // namespace basalt::program::serve
