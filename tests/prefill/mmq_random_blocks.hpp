// tests/prefill/mmq_random_blocks.hpp - (Lapilli) random weight blocks of a ggml format for the MMQ tests: any code, any scale
// index, a finite super-block scale over binades (zero now and then); every fourth block holds the largest codes and scales.
#pragma once

#include "basalt/ggml/ggml.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>

namespace mmq_test {

inline const char* name_of(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q2_0: return "Q2_0";
        case GGML_TYPE_Q5_0: return "Q5_0";
        case GGML_TYPE_Q5_1: return "Q5_1";
        case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_Q2_K: return "Q2_K";
        case GGML_TYPE_Q3_K: return "Q3_K";
        case GGML_TYPE_Q4_K: return "Q4_K";
        case GGML_TYPE_Q5_K: return "Q5_K";
        case GGML_TYPE_Q6_K: return "Q6_K";
        case GGML_TYPE_IQ1_S: return "IQ1_S";
        case GGML_TYPE_IQ1_M: return "IQ1_M";
        case GGML_TYPE_IQ2_XXS: return "IQ2_XXS";
        case GGML_TYPE_IQ2_XS: return "IQ2_XS";
        case GGML_TYPE_IQ2_S: return "IQ2_S";
        case GGML_TYPE_IQ3_XXS: return "IQ3_XXS";
        case GGML_TYPE_IQ3_S: return "IQ3_S";
        case GGML_TYPE_IQ4_NL: return "IQ4_NL";
        case GGML_TYPE_IQ4_XS: return "IQ4_XS";
        case GGML_TYPE_MXFP4: return "MXFP4";
        case GGML_TYPE_NVFP4: return "NVFP4";
        default: return "?";
    }
}

// a format the ggml of this tree quantizes to (ggml_quantize_chunk writes nothing for the others: their weights would be zeros)
inline bool quantizable(ggml_type t) { return ggml_get_type_traits(t)->from_float_ref != nullptr; }

// `down`: the scales that many binades lower (not NVFP4's, whose range its file's fp32 factors bring back)
inline void random_blocks(ggml_type t, uint8_t* b, size_t bytes, std::mt19937& rng, int down = 0) {
    const auto half = [&]() -> uint16_t {
        if (rng() % 50 == 0) return 0;
        const float v = std::ldexp(1.0f + (float) (rng() % 1024) / 1024.0f, -4 - down - (int) (rng() % 12));
        return ggml_fp32_to_fp16(rng() % 2 ? v : -v);
    };
    const size_t sz = ggml_type_size(t);
    size_t k = 0;
    for (size_t i = 0; i + sz <= bytes; i += sz, ++k) {
        uint8_t* p = b + i;
        for (size_t j = 0; j < sz; ++j) p[j] = (uint8_t) rng();
        if (k % 4 == 0) std::memset(p, t == GGML_TYPE_Q8_0 ? 0x80 : 0xFF, sz);
        const uint16_t d = half(), m = half();
        const auto at = [&](size_t off, uint16_t v) { std::memcpy(p + off, &v, 2); };
        switch (t) {
            case GGML_TYPE_Q2_K: at(sz - 4, d); at(sz - 2, m); break;   // the halves end the block
            case GGML_TYPE_Q3_K: case GGML_TYPE_Q6_K: at(sz - 2, d); break;
            case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q5_1: at(0, d); at(2, m); break;
            case GGML_TYPE_IQ1_M:   // the scale's four nibbles on top of the block's last four 16-bit words
                for (int q = 0; q < 4; ++q) {
                    uint16_t w;
                    std::memcpy(&w, p + sz - 8 + 2 * q, 2);
                    at(sz - 8 + 2 * (size_t) q, (uint16_t) ((w & 0x0FFF) | (((d >> (4 * q)) & 0xF) << 12)));
                }
                break;
            case GGML_TYPE_MXFP4: p[0] = (uint8_t) (112 - down + (int) (rng() % 16)); break;
            case GGML_TYPE_NVFP4:
                for (int q = 0; q < 4; ++q) p[q] = (uint8_t) (0x20 + rng() % 0x40);
                break;
            default: at(0, d); break;   // the half comes first: Q2_0, Q5_0, Q8_0 and the i-quants
        }
    }
}

}  // namespace mmq_test
