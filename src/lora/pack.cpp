// src/lora/pack.cpp - see pack.hpp.
#include "basalt/lora/pack.hpp"

#include <cmath>

namespace basalt::lora {

uint16_t f16_nearest(double x) {
    const uint16_t sign = std::signbit(x) ? 0x8000u : 0u;
    const double v = std::fabs(x);
    if (v == 0.0) return sign;
    int e = 0;
    std::frexp(v, &e);   // v = f 2^e, f in [0.5, 1)
    if (e - 1 < -14) {
        // a subnormal: units of 2^-24, rounded to nearest even; 1024 units is the smallest normal, which the bits spell too
        return (uint16_t) (sign | (uint16_t) std::rint(std::ldexp(v, 24)));
    }
    double q = std::rint(std::ldexp(v, 11 - e));   // 11 significant bits, in [2^10, 2^11]
    if (q == 2048.0) {
        q = 1024.0;
        ++e;
    }
    return (uint16_t) (sign | (uint16_t) ((e - 1 + 15) << 10) | (uint16_t) ((int) q - 1024));
}

namespace {

/// The power of two that puts `largest` in [2^13, 2^14); 0 for a matrix of zeros.
int exponent_for(double largest) {
    if (largest == 0.0) return 0;
    int e = 0;
    std::frexp(largest, &e);
    return 14 - e;
}

}  // namespace

bool pack(const Table& t, double factor, Packed& out, std::string& err) {
    out = Packed{};
    if (!std::isfinite(factor) || factor == 0.0) {
        err = "lora: " + t.site + ": the model's factor on this matrix is not a finite non-zero number";
        return false;
    }
    double amax = 0.0, bmax = 0.0;
    const double s = (double) t.scale * factor;
    for (float v : t.a) amax = std::fmax(amax, std::fabs((double) v));
    for (float v : t.b) bmax = std::fmax(bmax, std::fabs((double) v * s));
    out.ea = exponent_for(amax);
    out.eb = exponent_for(bmax);
    const int total = out.ea + out.eb;
    if (!std::isfinite(bmax) || total > 126 || total < -127) {
        err = "lora: " + t.site + ": the adapter's values are too small or too large for the card's 16-bit format";
        return false;
    }
    out.unscale = std::ldexp(1.0f, -total);
    out.a.resize(t.a.size());
    out.b.resize(t.b.size());
    for (size_t i = 0; i < t.a.size(); ++i) out.a[i] = f16_nearest(std::ldexp((double) t.a[i], out.ea));
    for (size_t i = 0; i < t.b.size(); ++i) out.b[i] = f16_nearest(std::ldexp((double) t.b[i] * s, out.eb));
    return true;
}

}  // namespace basalt::lora
