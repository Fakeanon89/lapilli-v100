// include/basalt/lora/pack.hpp - a fitted table in FP16, as the LoRA kernels read it (include/basalt/kernels/lora.hpp).
//
// Each matrix is multiplied by a power of two that puts its largest magnitude in [2^13, 2^14), then every value is rounded
// once to the nearest FP16 (ties to even): no value overflows, a value 2^38 times smaller than the largest is still kept
// (as a subnormal), and the powers of two come back exactly in `unscale`. B carries the pair's scale and the model's own
// factor on that matrix's output, computed in double before its one rounding.
#pragma once

#include "basalt/lora/adapter.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::lora {

struct Packed {
    std::vector<uint16_t> a;   ///< rank x k: fp16(A 2^ea)
    std::vector<uint16_t> b;   ///< n x rank: fp16(B scale factor 2^eb)
    float unscale = 1.0f;      ///< 2^-(ea + eb): unscale (b (a x)) is scale factor B (A x), up to the two roundings
    int ea = 0, eb = 0;
};

/// Packs `t`. `factor` is the model's own on this matrix's output (1 / s for an NVFP4 matrix whose scale s comes later; 1
/// otherwise). False with `err` when the powers of two leave FP32's range or `factor` is not a finite non-zero number.
bool pack(const Table& t, double factor, Packed& out, std::string& err);

/// The FP16 bits nearest to `x` (ties to even), from a double: one rounding. |x| must be below 65520.
uint16_t f16_nearest(double x);

}  // namespace basalt::lora
