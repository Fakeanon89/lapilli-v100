// src/lora/safetensors.cpp - see safetensors.hpp.
#include "safetensors.hpp"

#include "basalt/lora/adapter.hpp"
#include "common.hpp"

#include <algorithm>
#include <cstring>
#include <set>

namespace basalt::lora::detail {

int dtype_bits(const std::string& d) {
    static const struct { const char* name; int bits; } kTypes[] = {
        {"BOOL", 8}, {"U8", 8}, {"I8", 8}, {"F8_E5M2", 8}, {"F8_E4M3", 8}, {"F8_E4M3FNUZ", 8}, {"F8_E5M2FNUZ", 8},
        {"F8_E8M0", 8}, {"E8M0", 8}, {"I16", 16}, {"U16", 16}, {"F16", 16}, {"BF16", 16}, {"I32", 32}, {"U32", 32},
        {"F32", 32}, {"F64", 64}, {"I64", 64}, {"U64", 64}, {"C64", 64}, {"F4", 4}, {"F6_E2M3", 6}, {"F6_E3M2", 6},
    };
    for (const auto& t : kTypes)
        if (d == t.name) return t.bits;
    return 0;
}

namespace {

bool valid_utf8(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char) s[i++];
        if (c < 0x80) continue;
        int more = 0;
        uint32_t cp = 0;
        if (c >= 0xC2 && c < 0xE0) { more = 1; cp = c & 0x1Fu; }
        else if (c >= 0xE0 && c < 0xF0) { more = 2; cp = c & 0x0Fu; }
        else if (c >= 0xF0 && c < 0xF5) { more = 3; cp = c & 0x07u; }
        else return false;
        for (int j = 0; j < more; ++j) {
            if (i >= s.size() || ((unsigned char) s[i] & 0xC0u) != 0x80u) return false;
            cp = cp << 6 | ((unsigned char) s[i++] & 0x3Fu);
        }
        if ((more == 2 && cp < 0x800) || (more == 3 && cp < 0x10000) || (cp >= 0xD800 && cp < 0xE000) || cp > 0x10FFFF)
            return false;
    }
    return true;
}

void put_utf8(std::string& o, uint32_t c) {
    if (c < 0x80) { o += (char) c; }
    else if (c < 0x800) { o += (char) (0xC0 | (c >> 6)); o += (char) (0x80 | (c & 0x3F)); }
    else if (c < 0x10000) { o += (char) (0xE0 | (c >> 12)); o += (char) (0x80 | ((c >> 6) & 0x3F)); o += (char) (0x80 | (c & 0x3F)); }
    else {
        o += (char) (0xF0 | (c >> 18)); o += (char) (0x80 | ((c >> 12) & 0x3F));
        o += (char) (0x80 | ((c >> 6) & 0x3F)); o += (char) (0x80 | (c & 0x3F));
    }
}

/// A cursor over the header's JSON, which reads only what the format allows.
class Cursor {
public:
    Cursor(const std::string& text, const std::string& file) : t_(text), file_(file) {}

    [[noreturn]] void bad(const std::string& why) const {
        refuse(file_ + " is not a valid safetensors file: " + why + " at byte " + std::to_string(8 + p_));
    }
    void ws() {
        while (p_ < t_.size() && (t_[p_] == ' ' || t_[p_] == '\t' || t_[p_] == '\n' || t_[p_] == '\r')) ++p_;
    }
    bool at(char c) {
        ws();
        return p_ < t_.size() && t_[p_] == c;
    }
    void need(char c) {
        if (!at(c)) bad(std::string("'") + c + "' expected");
        ++p_;
    }
    bool done() {
        ws();
        return p_ == t_.size();
    }
    std::string str() {
        if (!at('"')) bad("a string expected");
        ++p_;
        std::string out;
        for (;;) {
            if (p_ >= t_.size()) bad("an unterminated string");
            const unsigned char c = (unsigned char) t_[p_++];
            if (c == '"') return out;
            if (c < 0x20) bad("a control character in a string");
            if (c != '\\') {
                out += (char) c;
                continue;
            }
            if (p_ >= t_.size()) bad("an unterminated string");
            switch (t_[p_++]) {
            case '"': out += '"'; break;
            case '\\': out += '\\'; break;
            case '/': out += '/'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case 'u': {
                uint32_t cp = hex4();
                if (cp >= 0xDC00 && cp < 0xE000) bad("a lone surrogate");
                if (cp >= 0xD800 && cp < 0xDC00) {
                    if (p_ + 1 >= t_.size() || t_[p_] != '\\' || t_[p_ + 1] != 'u') bad("a lone surrogate");
                    p_ += 2;
                    const uint32_t lo = hex4();
                    if (lo < 0xDC00 || lo >= 0xE000) bad("a lone surrogate");
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                put_utf8(out, cp);
                break;
            }
            default: bad("a bad escape");
            }
        }
    }
    /// A plain non-negative integer: digits, no sign, no leading zero, no fraction or exponent, at most 2^62.
    uint64_t uint() {
        ws();
        const size_t s = p_;
        while (p_ < t_.size() && t_[p_] >= '0' && t_[p_] <= '9') ++p_;
        if (p_ == s) bad("a non-negative integer expected");
        if (p_ - s > 1 && t_[s] == '0') bad("a number with a leading zero");
        if (p_ < t_.size() && (t_[p_] == '.' || t_[p_] == 'e' || t_[p_] == 'E')) bad("a number that is not an integer");
        if (p_ - s > 19) bad("a number too large");
        uint64_t v = 0;
        for (size_t i = s; i < p_; ++i) v = v * 10 + (uint64_t) (t_[i] - '0');
        if (v > (1ull << 62)) bad("a number too large");
        return v;
    }

private:
    uint32_t hex4() {
        if (t_.size() - p_ < 4) bad("a bad \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = t_[p_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t) (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t) (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t) (c - 'A' + 10);
            else bad("a bad \\u escape");
        }
        return v;
    }

    const std::string& t_;
    const std::string& file_;
    size_t p_ = 0;
};

std::string mib(uint64_t n) { return std::to_string((n + (1ull << 20) - 1) >> 20) + " MiB"; }

void tensor_entry(Cursor& c, StTensor& t, const std::string& file) {
    const std::string who = file + ": the tensor " + shown(t.name);
    bool has_dtype = false, has_shape = false, has_offsets = false;
    c.need('{');
    if (!c.at('}')) {
        for (;;) {
            const std::string field = c.str();
            c.need(':');
            if (field == "dtype") {
                if (has_dtype) refuse(who + " has two dtypes");
                t.dtype = c.str();
                if (dtype_bits(t.dtype) == 0) refuse(who + " has the dtype " + shown(t.dtype) + ", which the format does not define");
                has_dtype = true;
            } else if (field == "shape") {
                if (has_shape) refuse(who + " has two shapes");
                c.need('[');
                if (!c.at(']')) {
                    for (;;) {
                        if (t.shape.size() == 8) refuse(who + " has more than 8 dimensions");
                        t.shape.push_back(c.uint());
                        if (!c.at(',')) break;
                        c.need(',');
                    }
                }
                c.need(']');
                has_shape = true;
            } else if (field == "data_offsets") {
                if (has_offsets) refuse(who + " has two data_offsets");
                c.need('[');
                t.begin = c.uint();
                c.need(',');
                t.end = c.uint();
                c.need(']');
                has_offsets = true;
            } else {
                refuse(who + " has the field " + shown(field) + ", which the format does not define");
            }
            if (!c.at(',')) break;
            c.need(',');
        }
    }
    c.need('}');
    if (!has_dtype || !has_shape || !has_offsets) refuse(who + " lacks its dtype, shape or data_offsets");
    if (t.end < t.begin) refuse(who + " ends before it begins");
}

void metadata(Cursor& c) {
    c.need('{');
    if (!c.at('}')) {
        for (;;) {
            c.str();
            c.need(':');
            c.str();   // the format allows strings only
            if (!c.at(',')) break;
            c.need(',');
        }
    }
    c.need('}');
}

}  // namespace

StHeader safetensors_header(int fd, uint64_t file_bytes, const std::string& file) {
    StHeader h;
    h.file_bytes = file_bytes;
    if (file_bytes < 8) refuse(file + " is cut short: " + std::to_string(file_bytes) + " bytes, not even a header's length");
    uint8_t len8[8];
    read_at(fd, 0, len8, 8, file);
    uint64_t n = 0;
    for (int i = 7; i >= 0; --i) n = n << 8 | len8[i];
    if (n > kMaxHeaderBytes) refuse("the header of " + file + " is " + mib(n) + ", the most is " + mib(kMaxHeaderBytes));
    if (n > file_bytes - 8)
        refuse(file + " is cut short: its header needs " + std::to_string(n) + " bytes, the file has " +
               std::to_string(file_bytes - 8) + " after its length");
    h.data_start = 8 + n;
    h.raw.resize((size_t) h.data_start);
    std::memcpy(&h.raw[0], len8, 8);
    read_at(fd, 8, &h.raw[8], n, file);
    const std::string text = h.raw.substr(8);
    if (!valid_utf8(text)) refuse(file + " is not a valid safetensors file: its header is not UTF-8");
    if (text.empty() || text[0] != '{') refuse(file + " is not a valid safetensors file: its header is not a JSON object");

    Cursor c(text, file);
    std::set<std::string> names;
    bool meta = false;
    c.need('{');
    if (!c.at('}')) {
        for (;;) {
            std::string key = c.str();
            c.need(':');
            if (key == "__metadata__") {
                if (meta) refuse(file + " has two __metadata__ entries");
                meta = true;
                metadata(c);
            } else {
                if (!names.insert(key).second) refuse(file + ": the tensor " + shown(key) + " is named twice");
                if (h.tensors.size() == (size_t) 1 << 20) refuse(file + " has more than 1,048,576 tensors");
                StTensor t;
                t.name = std::move(key);
                tensor_entry(c, t, file);
                h.tensors.push_back(std::move(t));
            }
            if (!c.at(',')) break;
            c.need(',');
        }
    }
    c.need('}');
    if (!c.done()) c.bad("trailing data after the header");

    // The data area, tiled exactly: each tensor's bytes are its shape's, and they follow one another with no gap or overlap.
    std::vector<const StTensor*> order;
    for (const auto& t : h.tensors) order.push_back(&t);
    std::sort(order.begin(), order.end(), [](const StTensor* x, const StTensor* y) {
        return x->begin != y->begin ? x->begin < y->begin : x->end < y->end;
    });
    const uint64_t data = file_bytes - h.data_start;
    uint64_t at = 0;
    for (const StTensor* t : order) {
        const std::string who = file + ": the tensor " + shown(t->name);
        if (t->begin != at) refuse(who + (t->begin < at ? " overlaps the tensor before it" : " leaves a gap before it"));
        uint64_t elements = 1;
        for (uint64_t d : t->shape) {
            if (d != 0 && elements > (1ull << 62) / d) refuse(who + " has too many values");
            elements *= d;
        }
        const uint64_t bits = (uint64_t) dtype_bits(t->dtype);
        if (elements > (1ull << 62) / bits) refuse(who + " has too many values");
        if (elements * bits % 8) refuse(who + " is not a whole number of bytes");
        if (t->end - t->begin != elements * bits / 8)
            refuse(who + " holds " + std::to_string(t->end - t->begin) + " bytes, its shape and dtype need " +
                   std::to_string(elements * bits / 8));
        at = t->end;
    }
    if (at > data)
        refuse(file + " is cut short: its tensors need " + std::to_string(at) + " bytes of data, the file has " + std::to_string(data));
    if (at < data) refuse(file + " has " + std::to_string(data - at) + " bytes after its last tensor");
    return h;
}

}  // namespace basalt::lora::detail
