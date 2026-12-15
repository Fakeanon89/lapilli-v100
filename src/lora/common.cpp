// src/lora/common.cpp - see common.hpp.
#include "common.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/lora/adapter.hpp"
#include "basalt/platform/file.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace basalt::lora {

uint64_t fnv1a(const void* p, uint64_t n, uint64_t h) {
    const uint8_t* b = (const uint8_t*) p;
    for (uint64_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

namespace detail {

std::string shown(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size() && out.size() < 160; ++i) {
        const unsigned char c = (unsigned char) s[i];
        if (c >= 0x20 && c < 0x7F) {
            out += (char) c;
        } else {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\x%02x", c);
            out += buf;
        }
    }
    if (out.size() >= 160) out += "...";
    return out;
}

std::string base_name(const std::string& path) {
    const size_t cut = path.find_last_of("/\\");
    return cut == std::string::npos ? path : path.substr(cut + 1);
}

int dtype_type(const std::string& dtype) {
    if (dtype == "F32") return 0;
    if (dtype == "F16") return 1;
    if (dtype == "BF16") return 30;
    return -1;
}

uint64_t type_bytes(int ggml_type, uint64_t n) {
    switch (ggml_type) {
    case 0: return n * 4;
    case 1:
    case 30: return n * 2;
    case 8: return n % 32 ? 0 : n / 32 * 34;
    default: return 0;
    }
}

void decode(const uint8_t* src, int ggml_type, uint64_t n, float* dst, const std::string& what) {
    switch (ggml_type) {
    case 0: std::memcpy(dst, src, (size_t) n * 4); break;
    case 1:
        for (uint64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(read_u16(src + 2 * i));
        break;
    case 30:
        for (uint64_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(read_u16(src + 2 * i));
        break;
    case 8:
        for (uint64_t i = 0; i < n; i += 32) dequantize_q8_0(src + i / 32 * 34, dst + i);
        break;
    default: refuse(what + " has a type the readers do not take");
    }
    for (uint64_t i = 0; i < n; ++i)
        if (!std::isfinite(dst[i])) refuse(what + " holds a value that is not a finite number");
}

void read_at(int fd, uint64_t off, void* dst, uint64_t n, const std::string& file) {
    if (n != 0 && !platform::pread_all(fd, dst, n, off)) refuse(file + " is cut short");
}

Fd::Fd(const std::string& path) : fd_(platform::open_fd_utf8(path)) {
    if (fd_ < 0) refuse("cannot open " + path);
}

Fd::~Fd() {
    if (fd_ >= 0) platform::close_fd(fd_);
}

}  // namespace detail
}  // namespace basalt::lora
