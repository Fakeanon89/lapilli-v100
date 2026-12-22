// src/core/model_file.cpp - the .basalt reader, the byte ranges the loaders share, a small JSON parser and the
// hc8 table.  Host only.  See the header.
#include "basalt/core/model_file.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace basalt::core {

// ================================ byte ranges ================================

bool FileRange::exists() const {
    if (held) return true;
    uint64_t sz = 0;
    if (path.empty() || !platform::file_size(path, sz)) return false;
    return offset <= sz && (bytes == 0 || bytes <= sz - offset);
}

uint64_t FileRange::size() const {
    if (held) return held->size();
    uint64_t sz = 0;
    if (path.empty() || !platform::file_size(path, sz) || offset > sz) return 0;
    return bytes != 0 ? bytes : sz - offset;
}

namespace {

// A large read without the file cache: block-aligned unbuffered reads into an aligned bounce buffer, copied out.
// False when the file system, the platform or the allocation refuses, and the caller takes the ordinary read.
bool pread_direct(const std::string& path, void* dst, uint64_t n, uint64_t off) {
    constexpr uint64_t kAlign = 4096, kChunk = 16ull << 20;
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    if (n > kMaxU64 - off || off + n > kMaxU64 - (kAlign - 1)) return false;
    const int fd = platform::open_unbuffered(path);
    if (fd < 0) return false;
    void* bounce = basalt::platform::alloc_aligned((size_t) (std::min<uint64_t>(n, kChunk) + 2 * kAlign), kAlign);
    if (bounce == nullptr) { platform::close_fd(fd); return false; }
    bool ok = true;
    for (uint64_t done = 0; ok && done < n;) {
        const uint64_t pos = off + done, len = std::min<uint64_t>(kChunk, n - done);
        const uint64_t a0 = pos - pos % kAlign, a1 = (pos + len + kAlign - 1) / kAlign * kAlign;
        uint64_t got = 0;
        while (got < pos + len - a0) {
            const int64_t r = platform::pread(fd, (uint8_t*) bounce + got, (size_t) (a1 - a0 - got), a0 + got);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) break;
            got += (uint64_t) r;
        }
        ok = got >= pos + len - a0;
        if (ok) std::memcpy((uint8_t*) dst + done, (uint8_t*) bounce + (pos - a0), (size_t) len);
        done += len;
    }
    basalt::platform::free_aligned(bounce);
    platform::close_fd(fd);
    return ok;
}

}  // namespace

bool read_range_at(const FileRange& r, uint64_t off, void* dst, uint64_t n, std::string& err) {
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    if (r.held) {
        if (off > r.held->size() || n > r.held->size() - off) { err = "read past the end of " + r.path; return false; }
        if (n > 0) std::memcpy(dst, r.held->data() + off, (size_t) n);
        return true;
    }
    if (r.bytes != 0 && (off > r.bytes || n > r.bytes - off)) { err = "read past the end of a section of " + r.path; return false; }
    if (off > kMaxU64 - r.offset || n > kMaxU64 - (r.offset + off)) { err = "read offset overflows in " + r.path; return false; }
    constexpr uint64_t kDirectMin = 256ull << 10;
    if (n >= kDirectMin && pread_direct(r.path, dst, n, r.offset + off)) return true;
    const int fd = platform::open_fd_utf8(r.path);
    if (fd < 0) { err = "cannot open " + r.path; return false; }
    const bool ok = platform::pread_all(fd, dst, n, r.offset + off);
    platform::close_fd(fd);
    if (!ok) err = "short read from " + r.path;
    return ok;
}

bool read_range(const FileRange& r, std::vector<uint8_t>& out, std::string& err) {
    if (r.held) {
        out = *r.held;
        return true;
    }
    uint64_t sz = 0;
    if (r.path.empty() || !platform::file_size(r.path, sz)) { err = "cannot open " + r.path; return false; }
    if (r.offset > sz || (r.bytes != 0 && r.bytes > sz - r.offset)) {
        err = r.path + ": the section runs past the end of the file";
        return false;
    }
    const uint64_t n = r.bytes != 0 ? r.bytes : sz - r.offset;
    out.resize((size_t) n);
    return n == 0 || read_range_at(r, 0, out.data(), n, err);
}

// ================================ JSON ================================

const Json* Json::get(const std::string& key) const {
    const auto it = members.find(key);
    return it == members.end() ? nullptr : &it->second;
}

double Json::num() const {
    if (type == Type::Float) return f;
    if (type == Type::Int) return neg ? -(double) u : (double) u;
    return 0.0;
}

int64_t Json::i64() const {
    if (type == Type::Float) return (int64_t) f;
    return neg ? (int64_t) (uint64_t(0) - u) : (int64_t) u;
}

namespace {

struct JsonParser {
    const char* p;
    const char* end;
    const char* begin;
    std::string err;

    bool fail(const char* what) {
        if (err.empty()) err = std::string(what) + " at byte " + std::to_string((size_t) (p - begin));
        return false;
    }
    void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }

    static void utf8(std::string& s, uint32_t c) {
        if (c < 0x80) s += (char) c;
        else if (c < 0x800) { s += (char) (0xC0 | (c >> 6)); s += (char) (0x80 | (c & 0x3F)); }
        else if (c < 0x10000) {
            s += (char) (0xE0 | (c >> 12)); s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F));
        } else {
            s += (char) (0xF0 | (c >> 18)); s += (char) (0x80 | ((c >> 12) & 0x3F));
            s += (char) (0x80 | ((c >> 6) & 0x3F)); s += (char) (0x80 | (c & 0x3F));
        }
    }
    bool hex4(uint32_t& v) {
        if (end - p < 4) return fail("bad \\u escape");
        v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t) (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t) (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t) (c - 'A' + 10);
            else return fail("bad \\u escape");
        }
        return true;
    }
    bool str(std::string& out) {
        ++p;   // the opening quote
        out.clear();
        while (p < end) {
            const char c = *p++;
            if (c == '"') return true;
            if (c != '\\') { out += c; continue; }
            if (p >= end) break;
            const char e = *p++;
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t c1 = 0;
                    if (!hex4(c1)) return false;
                    if (c1 >= 0xD800 && c1 < 0xDC00 && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        p += 2;
                        uint32_t c2 = 0;
                        if (!hex4(c2)) return false;
                        if (c2 >= 0xDC00 && c2 < 0xE000) c1 = 0x10000 + ((c1 - 0xD800) << 10) + (c2 - 0xDC00);
                        else { utf8(out, c1); c1 = c2; }
                    }
                    utf8(out, c1);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool number(Json& v) {
        const char* a = p;
        bool neg = false;
        if (p < end && *p == '-') { neg = true; ++p; }
        const char* digits = p;
        while (p < end && *p >= '0' && *p <= '9') ++p;
        if (p == digits) return fail("bad number");
        bool is_float = false;
        if (p < end && *p == '.') { is_float = true; ++p; while (p < end && *p >= '0' && *p <= '9') ++p; }
        if (p < end && (*p == 'e' || *p == 'E')) {
            is_float = true;
            ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        const std::string tok(a, (size_t) (p - a));
        if (!is_float) {
            constexpr uint64_t kMaxNeg = uint64_t(1) << 63;
            constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
            const uint64_t limit = neg ? kMaxNeg : kMaxU64;
            uint64_t val = 0;
            bool fits = true;
            for (const char* q = digits; q < p; ++q) {
                const uint64_t d = (uint64_t) (*q - '0');
                if (val > (limit - d) / 10) {
                    fits = false;
                    break;
                }
                val = val * 10 + d;
            }
            if (fits) {
                v.type = Json::Type::Int;
                v.neg = neg && val != 0;
                v.u = val;
                return true;
            }
        }
        v.type = Json::Type::Float;
        v.f = std::strtod(tok.c_str(), nullptr);
        return true;
    }
    bool value(Json& v, int depth) {
        if (depth > 64) return fail("nesting too deep");
        ws();
        if (p >= end) return fail("unexpected end");
        const char c = *p;
        if (c == '{') {
            ++p;
            v.type = Json::Type::Object;
            ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                ws();
                if (p >= end || *p != '"') return fail("expected a key");
                std::string key;
                if (!str(key)) return false;
                ws();
                if (p >= end || *p != ':') return fail("expected ':'");
                ++p;
                Json child;
                if (!value(child, depth + 1)) return false;
                v.members[std::move(key)] = std::move(child);
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++p;
            v.type = Json::Type::Array;
            ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                Json child;
                if (!value(child, depth + 1)) return false;
                if (v.items.size() < Json::kJsonArrayKeep) v.items.push_back(std::move(child));
                ++v.count;
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { v.type = Json::Type::String; return str(v.s); }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) { p += 4; v.type = Json::Type::Bool; v.b = true; return true; }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) { p += 5; v.type = Json::Type::Bool; v.b = false; return true; }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) { p += 4; v.type = Json::Type::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return number(v);
        return fail("unexpected character");
    }
};

}  // namespace

bool parse_json(const char* text, size_t n, Json& out, std::string& err) {
    JsonParser ps{text, text + n, text, {}};
    out = Json{};
    if (!ps.value(out, 0)) { err = "json: " + ps.err; return false; }
    ps.ws();
    if (ps.p != ps.end) { err = "json: trailing data at byte " + std::to_string((size_t) (ps.p - ps.begin)); return false; }
    return true;
}

// ================================ the model file ================================

namespace {

std::string base_name(const std::string& path) {
    const size_t at = path.find_last_of("/\\");
    return at == std::string::npos ? path : path.substr(at + 1);
}

constexpr const char kFirstSuffix[] = "-01.basalt";

/// The path of part `index` (from 0) of the pack whose first part is `first`: its trailing -01 becomes -02, -03, ...
std::string part_path_of(const std::string& first, uint32_t index) {
    char num[8];
    std::snprintf(num, sizeof num, "-%02u", (unsigned) (index + 1));
    return first.substr(0, first.size() - (sizeof kFirstSuffix - 1)) + num + ".basalt";
}

bool read_head(const std::string& path, uint64_t& actual, std::vector<uint8_t>& head) {
    head.assign((size_t) kHeaderBytes, 0);
    if (!platform::file_size(path, actual) || actual < kHeaderBytes) return false;
    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) return false;
    const bool ok = platform::pread_all(fd, head.data(), kHeaderBytes, 0);
    platform::close_fd(fd);
    return ok;
}

}  // namespace

bool ModelFile::open(const std::string& path, std::string& err, bool allow_parts) {
    path_ = path;
    sections_.clear();
    part_paths_.clear();
    meta_ = Json{};
    meta_loaded_ = false;
    const std::string name = base_name(path);
    uint64_t actual = 0;
    if (!platform::file_size(path, actual)) { err = "cannot open " + path; return false; }
    if (actual < kHeaderBytes) { err = path + ": not a .basalt model file (too short)"; return false; }
    std::vector<uint8_t> head;
    if (!read_head(path, actual, head)) { err = "cannot read the header of " + path; return false; }
    FileHeader h;
    std::memcpy(&h, head.data(), sizeof h);
    if (std::memcmp(h.magic, kModelMagic, sizeof kModelMagic) != 0) {
        err = path + ": not a .basalt model file (bad magic)";
        return false;
    }
    if (h.version != kModelVersion && h.version != kModelVersionV2) {
        err = path + ": .basalt version " + std::to_string(h.version) + ", this build reads versions " +
              std::to_string(kModelVersionV2) + " and " + std::to_string(kModelVersion) +
              (h.version < kModelVersionV2 ? "; upgrade it with tools/migrations/basalt_v1_to_v2.py" : "");
        return false;
    }
    if (h.part != 0) { err = name + ": not part 1"; return false; }
    if (h.version == kModelVersionV2 && h.extra_parts != 0) {
        err = path + ": version 2 has no parts";
        return false;
    }
    const uint32_t n_parts = (uint32_t) h.extra_parts + 1;
    if (n_parts > kMaxParts) { err = name + ": too many parts"; return false; }
    if (n_parts > 1 && !allow_parts) { err = name + ": this model reads one file, not parts"; return false; }
    if (h.n_sections > kMaxSections ||
        sizeof(FileHeader) + (size_t) h.n_sections * sizeof(SectionEntry) + (size_t) h.extra_parts * sizeof(PartEntry) >
            kHeaderBytes) {
        err = path + ": the section table is too long";
        return false;
    }
    if (actual < h.file_bytes) {
        err = path + ": truncated (" + std::to_string(actual) + " of " + std::to_string(h.file_bytes) + " bytes)";
        return false;
    }
    file_bytes_ = h.file_bytes;
    pack_bytes_ = h.file_bytes;
    part_paths_.push_back(path);
    std::vector<uint64_t> part_bytes{h.file_bytes};
    if (n_parts > 1) {
        const size_t suffix = sizeof kFirstSuffix - 1;
        if (name.size() < suffix || name.compare(name.size() - suffix, suffix, kFirstSuffix) != 0) {
            err = name + ": not named -01";
            return false;
        }
        for (uint32_t i = 1; i < n_parts; ++i) {
            PartEntry pe;
            std::memcpy(&pe, head.data() + sizeof(FileHeader) + (size_t) h.n_sections * sizeof(SectionEntry) +
                                 (size_t) (i - 1) * sizeof pe, sizeof pe);
            const std::string pp = part_path_of(path, i);
            const std::string pn = base_name(pp);
            uint64_t have = 0;
            std::vector<uint8_t> ph;
            if (!platform::file_size(pp, have)) { err = pn + ": missing"; return false; }
            if (have < kHeaderBytes || !read_head(pp, have, ph)) { err = pn + ": not this pack"; return false; }
            FileHeader x;
            std::memcpy(&x, ph.data(), sizeof x);
            if (std::memcmp(x.magic, kModelMagic, sizeof kModelMagic) != 0 || x.version != kModelVersion ||
                x.part != i || x.extra_parts != h.extra_parts || std::memcmp(x.pack_id, h.pack_id, 32) != 0 ||
                std::memcmp(pe.pack_id, h.pack_id, 32) != 0 || x.file_bytes != pe.bytes) {
                err = pn + ": not this pack";
                return false;
            }
            if (have < pe.bytes) { err = pn + ": truncated"; return false; }
            part_paths_.push_back(pp);
            part_bytes.push_back(pe.bytes);
            pack_bytes_ += pe.bytes;
        }
    }
    for (uint32_t i = 0; i < h.n_sections; ++i) {
        SectionEntry e;
        std::memcpy(&e, head.data() + sizeof(FileHeader) + (size_t) i * sizeof(SectionEntry), sizeof e);
        Section s;
        s.name.assign(e.name, strnlen(e.name, sizeof e.name));
        s.offset = e.offset;
        s.bytes = e.bytes;
        if (e.part >= n_parts) { err = path + ": section '" + s.name + "' names a part the pack does not have"; return false; }
        s.path = part_paths_[e.part];
        const uint64_t fb = part_bytes[e.part];
        if (s.offset % kSectionAlign != 0 || s.offset < kHeaderBytes || s.offset > fb || s.bytes > fb - s.offset) {
            err = path + ": section '" + s.name + "' lies outside the file or is misaligned";
            return false;
        }
        sections_.push_back(std::move(s));
    }
    return true;
}

const ModelFile::Section* ModelFile::find(const std::string& name) const {
    for (const Section& s : sections_)
        if (s.name == name) return &s;
    return nullptr;
}

FileRange ModelFile::range(const std::string& name) const {
    const Section* s = find(name);
    // an empty section reads as absent (a zero size would mean "to the end of the file")
    if (s == nullptr || s->bytes == 0) return {};
    return FileRange(s->path, s->offset, s->bytes);
}

bool ModelFile::read(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
    const Section* s = find(name);
    if (s == nullptr) { err = path_ + " has no '" + name + "' section"; return false; }
    out.resize((size_t) s->bytes);
    if (s->bytes == 0) return true;
    return read_range_at(FileRange(s->path, s->offset, s->bytes), 0, out.data(), s->bytes, err);
}

bool ModelFile::load_meta(std::string& err) {
    if (meta_loaded_) return true;
    std::vector<uint8_t> raw;
    if (!read("meta", raw, err)) return false;
    if (!parse_json((const char*) raw.data(), raw.size(), meta_, err)) { err = path_ + ": meta: " + err; return false; }
    if (!meta_.is_object()) { err = path_ + ": meta is not a JSON object"; return false; }
    meta_loaded_ = true;
    return true;
}

namespace {

MetaValue meta_value(const Json& j) {
    MetaValue v;
    switch (j.type) {
        case Json::Type::Bool: v.type = MetaType::BOOL; v.u = j.b ? 1 : 0; break;
        case Json::Type::Int:
            v.type = j.neg ? MetaType::I64 : MetaType::U64;
            v.u = j.neg ? (uint64_t(0) - j.u) : j.u;
            if (j.neg) v.f = -(double) j.u;
            break;
        case Json::Type::Float: v.type = MetaType::F64; v.f = j.f; break;
        case Json::Type::String: v.type = MetaType::STRING; v.s = j.s; break;
        case Json::Type::Array:
            v.type = MetaType::ARRAY;
            v.count = j.count;
            for (const Json& x : j.items) v.items.push_back(meta_value(x));
            v.elem = v.items.empty() ? MetaType::U32 : v.items[0].type;
            break;
        default: v.type = MetaType::U32; break;
    }
    return v;
}

}  // namespace

bool ModelFile::register_gguf_view(std::string& err) const {
    const Json* kv = meta_.get("gguf_kv");
    const Json* tensors = meta_.get("tensors");
    const Section* gg = find("gguf");
    if (kv == nullptr || !kv->is_object() || tensors == nullptr || !tensors->is_object()) {
        err = path_ + ": meta has no gguf_kv / tensors";
        return false;
    }
    auto view = std::make_shared<VirtualGguf>();
    for (const auto& [k, v] : kv->members) view->meta.emplace(k, meta_value(v));
    auto is_nonneg_int = [](const Json* j) { return j != nullptr && j->type == Json::Type::Int && !j->neg; };
    for (const auto& [name, t] : tensors->members) {
        const Json* type_id = t.get("type_id");
        const Json* shape = t.get("shape");
        const Json* off = t.get("offset");
        if (gg == nullptr || !is_nonneg_int(type_id) || type_id->u64() > std::numeric_limits<uint32_t>::max() ||
            shape == nullptr || !shape->is_array() || !is_nonneg_int(off) ||
            shape->items.empty() || shape->items.size() > 4 || shape->count != shape->items.size()) {
            err = path_ + ": meta.tensors['" + name + "'] is malformed (or there is no gguf section)";
            return false;
        }
        TensorInfo ti;
        ti.name = name;
        for (const Json& d : shape->items) {
            if (!is_nonneg_int(&d)) {
                err = path_ + ": meta.tensors['" + name + "'] has a non-integer or negative dimension";
                return false;
            }
            ti.shape.push_back(d.u64());
        }
        ti.type = (uint32_t) type_id->u64();
        // a tensor may name another section (the Engram table); its offset is relative to that section
        const Section* sec = gg;
        if (const Json* sn = t.get("section"); sn != nullptr && sn->is_string()) {
            sec = find(sn->s);
            if (sec == nullptr) {
                err = path_ + ": tensor " + name + " names a missing section " + sn->s;
                return false;
            }
        }
        if (sec->path != gg->path) {
            err = path_ + ": tensor " + name + " is in another part than the gguf section";
            return false;
        }
        if (off->u64() > sec->bytes) {
            err = path_ + ": tensor " + name + " runs past the end of its section";
            return false;
        }
        if (const Json* nb = t.get("bytes")) {
            if (!is_nonneg_int(nb) || nb->u64() > sec->bytes - off->u64()) {
                err = path_ + ": tensor " + name + " runs past the end of its section";
                return false;
            }
        }
        ti.offset = sec->offset + off->u64();
        view->tensors.push_back(std::move(ti));
    }
    if (gg != nullptr && gg->path != path_) view->data_path = gg->path;
    gguf_register_virtual(path_, std::move(view));
    return true;
}

// ================================ the sources ================================

void model_sources(const ModelFile& m, ModelSources& s) {
    s.dense = m.range("dense");
    s.dense_index = m.range("dense.index");
    s.experts = m.range("experts");
    s.experts_layout = m.range("experts.layout");
    s.hc8 = m.range("hc8");
    s.mtp_dense = m.range("mtp/dense");
    s.mtp_dense_index = m.range("mtp/dense.index");
    s.mtp_experts = m.range("mtp/experts");
    s.mtp_draft_vocab = m.range("mtp/draft_vocab");
    s.dflash2 = m.range("dflash2");
    s.dmtp = m.range("dmtp");
    s.vision = m.range("vision/mmproj");
    s.model_path = m.path();
}

// ================================ the hc8 table ================================

namespace {
std::map<std::string, Hc8Copy>& hc8_table() {
    static std::map<std::string, Hc8Copy> t;
    return t;
}
}  // namespace

void hc8_set_table(std::map<std::string, Hc8Copy> table) { hc8_table() = std::move(table); }

const Hc8Copy* hc8_find(const std::string& name, int rows, int cols) {
    const auto it = hc8_table().find(name);
    if (it == hc8_table().end() || (int) it->second.rows != rows || (int) it->second.cols != cols) return nullptr;
    return &it->second;
}

bool hc8_read(const FileRange& r, std::map<std::string, Hc8Copy>& out, std::string& err) {
    out.clear();
    Hc8Header h{};
    if (!read_range_at(r, 0, &h, sizeof h, err)) return false;
    if (std::memcmp(h.magic, "BASALTH8", 8) != 0 || h.version != 1) { err = "hc8: bad magic or version in " + r.path; return false; }
    const uint64_t total = r.size();
    if (h.n_entries > 4096) { err = "hc8: implausible entry count"; return false; }
    std::vector<Hc8Entry> entries(h.n_entries);
    if (h.n_entries && !read_range_at(r, sizeof h, entries.data(), entries.size() * sizeof(Hc8Entry), err)) return false;
    for (const Hc8Entry& e : entries) {
        Hc8Copy c;
        c.name.assign(e.name, strnlen(e.name, sizeof e.name));
        c.rows = e.rows;
        c.cols = e.cols;
        c.srow = e.srow;
        const auto mul_u64 = [](uint64_t a, uint64_t b, uint64_t& prod) {
            if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
            prod = a * b;
            return true;
        };
        uint64_t q_bytes = 0, s_elems = 0, s_bytes = 0;
        const bool ok_size = mul_u64(e.rows, e.cols, q_bytes) && mul_u64(e.rows, e.srow, s_elems) &&
                             mul_u64(s_elems, 2, s_bytes) &&
                             q_bytes <= std::numeric_limits<uint64_t>::max() - s_bytes;
        const uint64_t want = ok_size ? q_bytes + s_bytes : 0;
        if (!ok_size || e.bytes != want || e.offset > total || want > total - e.offset || e.cols % 32 != 0 ||
            e.srow < e.cols / 32) {
            err = "hc8: entry " + c.name + " is malformed";
            return false;
        }
        c.data.resize((size_t) want);
        if (!read_range_at(r, e.offset, c.data.data(), want, err)) return false;
        out[c.name] = std::move(c);
    }
    return true;
}

// ================================ the hc_fp8 table ================================

namespace {
std::map<std::string, HcFp8Copy>& hc_fp8_table() {
    static std::map<std::string, HcFp8Copy> t;
    return t;
}
}  // namespace

bool hc_fp8_read(const ModelFile& mf, std::string& err) {
    auto& t = hc_fp8_table();
    t.clear();
    const Json* rec = mf.meta().get("hc_fp8");
    if (rec == nullptr) return true;
    const FileRange r = mf.range("hc_fp8");
    const Json* tensors = rec->get("tensors");
    if (r.empty() || tensors == nullptr || !tensors->is_object()) {
        err = "meta.hc_fp8 does not describe the hc_fp8 section";
        return false;
    }
    const auto is_u64 = [](const Json* j) { return j != nullptr && j->type == Json::Type::Int && !j->neg; };
    const auto mul_u64 = [](uint64_t a, uint64_t b, uint64_t& prod) {
        if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
        prod = a * b;
        return true;
    };
    for (const auto& [name, e] : tensors->members) {
        const Json *rows = e.get("rows"), *cols = e.get("cols"), *codes = e.get("codes"), *scales = e.get("scales");
        uint64_t q_bytes = 0, s_bytes = 0;
        const bool ok = is_u64(rows) && is_u64(cols) && is_u64(codes) && is_u64(scales) &&
                        rows->u64() <= std::numeric_limits<uint32_t>::max() &&
                        cols->u64() <= std::numeric_limits<uint32_t>::max() &&
                        mul_u64(rows->u64(), cols->u64(), q_bytes) && mul_u64(rows->u64(), 2, s_bytes) &&
                        codes->u64() <= r.bytes && q_bytes <= r.bytes - codes->u64() &&
                        scales->u64() <= r.bytes && s_bytes <= r.bytes - scales->u64();
        if (!ok) {
            err = "meta.hc_fp8: " + name + " lies outside the section";
            t.clear();
            return false;
        }
        t[name] = HcFp8Copy{r.path, (uint32_t) rows->u64(), (uint32_t) cols->u64(), r.offset + codes->u64(),
                            r.offset + scales->u64()};
    }
    return true;
}

const HcFp8Copy* hc_fp8_find(const std::string& name, int rows, int cols) {
    const auto it = hc_fp8_table().find(name);
    if (it == hc_fp8_table().end() || (int) it->second.rows != rows || (int) it->second.cols != cols) return nullptr;
    return &it->second;
}

bool hc_fp8_loaded() { return !hc_fp8_table().empty(); }
const std::map<std::string, HcFp8Copy>& hc_fp8_all() { return hc_fp8_table(); }

const Hc8Copy* hc8_find_any(const std::string& name) {
    const auto it = hc8_table().find(name);
    return it == hc8_table().end() ? nullptr : &it->second;
}

std::vector<std::string> hc8_table_names() {
    std::vector<std::string> names;
    names.reserve(hc8_table().size());
    for (const auto& kv : hc8_table()) names.push_back(kv.first);
    return names;
}

namespace {

uint16_t fp32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((x >> 23) & 0xFFu) - 127;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 128) return (uint16_t) (sign | 0x7C00u | (mant ? 0x0200u : 0u));
    if (exp > 15) return (uint16_t) (sign | 0x7C00u);
    if (exp >= -14) {
        mant |= 0x800000u;
        const uint32_t round_bit = 1u << 12;
        uint32_t res = ((uint32_t) (exp + 15) << 10) | (mant >> 13);
        const uint32_t rem = mant & 0x1FFFu;
        if (rem > round_bit || (rem == round_bit && (res & 1u))) ++res;
        return (uint16_t) (sign | res);
    }
    if (exp < -24) return (uint16_t) sign;
    mant |= 0x800000u;
    const uint32_t shift = (uint32_t) (-1 - exp + 13);
    const uint32_t round_bit = 1u << (shift - 1);
    uint32_t res = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    if (rem > round_bit || (rem == round_bit && (res & 1u))) ++res;
    return (uint16_t) (sign | res);
}

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            float v = std::ldexp((float) mant, -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

float bf16_to_fp32(uint16_t b) {
    const uint32_t u = ((uint32_t) b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float e4m3fn_to_fp32(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) return 0.0f;
    if (exp == 0) return sign * std::ldexp((float) mant, -9);
    return sign * std::ldexp(1.0f + (float) mant / 8.0f, (int) exp - 7);
}

void quantize_i8_rows_to_q8_0(const int8_t* codes, const float* row_scales, int64_t rows, int64_t cols,
                                std::vector<uint8_t>& out) {
    const int64_t nb = cols / 32;
    out.resize((size_t) (rows * nb * 34));
    for (int64_t r = 0; r < rows; ++r) {
        const float rs = row_scales[r];
        const float abs_rs = std::fabs(rs);
        const int8_t* src_row = codes + r * cols;
        uint8_t* dst_row = out.data() + (size_t) (r * nb * 34);
        for (int64_t b = 0; b < nb; ++b) {
            const int8_t* src = src_row + b * 32;
            uint8_t* dst = dst_row + (size_t) (b * 34);
            int max_c = 0;
            for (int i = 0; i < 32; ++i) {
                const int a = src[i] < 0 ? -(int) src[i] : (int) src[i];
                if (a > max_c) max_c = a;
            }
            const float amax = (float) max_c * abs_rs;
            const uint16_t d_f16 = amax > 0.0f ? fp32_to_fp16(amax / 127.0f) : 0;
            std::memcpy(dst, &d_f16, 2);
            const float d_val = fp16_to_fp32(d_f16);
            const float mul = d_val != 0.0f ? (rs / d_val) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                long q = std::lround((float) src[i] * mul);
                if (q > 127) q = 127;
                else if (q < -127) q = -127;
                dst[2 + i] = (uint8_t) (int8_t) q;
            }
        }
    }
}

std::map<std::string, VirtualQ8Tensor>& i8_dense_store() {
    static std::map<std::string, VirtualQ8Tensor> s;
    return s;
}

std::optional<VirtualQ8Tensor>& i8_head_store() {
    static std::optional<VirtualQ8Tensor> s;
    return s;
}

}  // namespace

bool hc_fp8_to_hc8(const ModelFile& mf, std::map<std::string, Hc8Copy>& out, std::string& err) {
    out.clear();
    const FileRange sec = mf.range("hc_fp8");
    if (sec.empty() || hc_fp8_table().empty()) {
        err = "hc_fp8: no entries loaded";
        return false;
    }
    std::vector<uint8_t> buf;
    if (!read_range(sec, buf, err)) return false;
    for (const auto& [name, e] : hc_fp8_table()) {
        if (e.cols == 0 || e.cols % 32 != 0 || e.codes < sec.offset || e.scales < sec.offset) {
            err = "hc_fp8: invalid entry " + name;
            return false;
        }
        const uint64_t codes_off = e.codes - sec.offset;
        const uint64_t scales_off = e.scales - sec.offset;
        if (codes_off > buf.size() || (uint64_t) e.rows * e.cols > buf.size() - codes_off ||
            scales_off > buf.size() || (uint64_t) e.rows * 2 > buf.size() - scales_off) {
            err = "hc_fp8: out-of-bounds entry " + name;
            return false;
        }
        Hc8Copy c;
        c.name = name;
        c.rows = e.rows;
        c.cols = e.cols;
        c.srow = e.cols / 32;
        c.data.resize((size_t) e.rows * e.cols + (size_t) e.rows * c.srow * 2);
        const uint8_t* codes = buf.data() + codes_off;
        const uint16_t* scales = (const uint16_t*) (buf.data() + scales_off);
        int8_t* dst_q = (int8_t*) c.data.data();
        uint16_t* dst_s = (uint16_t*) (c.data.data() + (size_t) e.rows * e.cols);
        for (uint32_t r = 0; r < e.rows; ++r) {
            const float rs = bf16_to_fp32(scales[r]);
            for (uint32_t b = 0; b < c.srow; ++b) {
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float v = e4m3fn_to_fp32(codes[(size_t) r * e.cols + b * 32 + i]) * rs;
                    vals[i] = v;
                    const float a = std::fabs(v);
                    if (a > amax) amax = a;
                }
                const uint16_t d_f16 = amax > 0.0f ? fp32_to_fp16(amax / 127.0f) : 0;
                dst_s[(size_t) r * c.srow + b] = d_f16;
                const float d_val = fp16_to_fp32(d_f16);
                const float id = d_val != 0.0f ? (1.0f / d_val) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    long q = std::lround(vals[i] * id);
                    if (q > 127) q = 127;
                    else if (q < -127) q = -127;
                    dst_q[(size_t) r * e.cols + b * 32 + i] = (int8_t) q;
                }
            }
        }
        out[name] = std::move(c);
    }
    hc_fp8_table().clear();
    return true;
}

bool i8_compat_load(const ModelFile& m, std::string& err) {
    i8_dense_store().clear();
    i8_head_store().reset();
    if (const FileRange sec = m.range("dense_i8"); !sec.empty()) {
        const Json* d8 = m.meta().get("dense_i8");
        const Json* tensors = d8 ? d8->get("tensors") : nullptr;
        if (!tensors || !tensors->is_object()) {
            err = "dense_i8: meta.dense_i8.tensors is missing";
            return false;
        }
        std::vector<uint8_t> buf;
        if (!read_range(sec, buf, err)) return false;
        static const char* suffixes[] = {
            ".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
            ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
            ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
            ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"};
        for (const auto& [name, t] : tensors->members) {
            if (name.rfind("blk.", 0) != 0) continue;
            bool ok_suffix = false;
            for (const char* s : suffixes) {
                const size_t sl = std::strlen(s);
                if (name.size() >= sl && name.compare(name.size() - sl, sl, s) == 0) { ok_suffix = true; break; }
            }
            if (!ok_suffix) continue;
            const Json* j_in = t.get("in");
            const Json* j_out = t.get("out");
            const Json* j_off = t.get("offset");
            const Json* j_soff = t.get("scales_offset");
            if (!j_in || !j_out || !j_off || !j_soff || j_in->neg || j_out->neg || j_off->neg || j_soff->neg) {
                err = "dense_i8: malformed entry " + name;
                return false;
            }
            const uint64_t in = j_in->u64(), out_r = j_out->u64();
            const uint64_t off = j_off->u64(), soff = j_soff->u64();
            if (in == 0 || in % 32 != 0 || off > buf.size() || out_r * in > buf.size() - off ||
                soff > buf.size() || out_r * 4 > buf.size() - soff) {
                err = "dense_i8: out-of-bounds entry " + name;
                return false;
            }
            VirtualQ8Tensor vt;
            vt.name = name;
            vt.ne0 = (int64_t) in;
            vt.ne1 = (int64_t) out_r;
            quantize_i8_rows_to_q8_0((const int8_t*) (buf.data() + off), (const float*) (buf.data() + soff),
                                     vt.ne1, vt.ne0, vt.q8_0);
            i8_dense_store()[name] = std::move(vt);
        }
    }
    if (const FileRange sec = m.range("head_i8"); !sec.empty()) {
        const Json* h8 = m.meta().get("head_i8");
        if (!h8 || !h8->is_object()) {
            err = "head_i8: meta.head_i8 is missing";
            return false;
        }
        const Json* j_in = h8->get("in");
        const Json* j_out = h8->get("out");
        const Json* j_soff = h8->get("scales_offset");
        if (!j_in || !j_out || !j_soff || j_in->neg || j_out->neg || j_soff->neg) {
            err = "head_i8: malformed metadata";
            return false;
        }
        const uint64_t in = j_in->u64(), out_r = j_out->u64(), soff = j_soff->u64();
        std::vector<uint8_t> buf;
        if (!read_range(sec, buf, err)) return false;
        if (in == 0 || in % 32 != 0 || out_r * in > buf.size() || soff > buf.size() || out_r * 4 > buf.size() - soff) {
            err = "head_i8: out-of-bounds payload";
            return false;
        }
        VirtualQ8Tensor vt;
        vt.name = "output.weight";
        vt.ne0 = (int64_t) in;
        vt.ne1 = (int64_t) out_r;
        quantize_i8_rows_to_q8_0((const int8_t*) buf.data(), (const float*) (buf.data() + soff),
                                 vt.ne1, vt.ne0, vt.q8_0);
        i8_head_store() = std::move(vt);
    }
    return true;
}

const std::map<std::string, VirtualQ8Tensor>& i8_dense_table() { return i8_dense_store(); }
const VirtualQ8Tensor* i8_head_tensor() { return i8_head_store().has_value() ? &*i8_head_store() : nullptr; }

}  // namespace basalt::core
