// src/lora/safetensors.hpp - a strict reader of a safetensors file's header.
//
// The format: 8 bytes, the header's length N (little-endian); N bytes of JSON, an object whose keys are tensor names and
// whose values are {"dtype": "F16", "shape": [r, k], "data_offsets": [begin, end]}, plus an optional "__metadata__" object
// of strings; then the data, which the tensors tile exactly: sorted by offset, each one begins where the one before ends,
// holds exactly its shape's bytes, and the last one ends at the end of the file. The reader takes what the format's
// reference implementation takes, and refuses the rest: a duplicate name, an unknown dtype or field, a number that is
// not a plain non-negative integer, invalid UTF-8, a header longer than kMaxHeaderBytes.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::lora::detail {

struct StTensor {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0, end = 0;   ///< in the data area, which starts at StHeader::data_start
};

struct StHeader {
    uint64_t file_bytes = 0;
    uint64_t data_start = 0;       ///< 8 + N
    std::vector<StTensor> tensors; ///< in the header's order
    std::string raw;               ///< the file's first data_start bytes
};

/// Reads and checks the header of the open file `fd` (named `file` in messages). Refuses on any defect.
StHeader safetensors_header(int fd, uint64_t file_bytes, const std::string& file);

/// Bits per element of a safetensors dtype, 0 for one the format does not define.
int dtype_bits(const std::string& dtype);

}  // namespace basalt::lora::detail
