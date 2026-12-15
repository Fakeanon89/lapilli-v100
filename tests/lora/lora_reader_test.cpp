// tests/lora/lora_reader_test.cpp - the adapter readers and the fit, on tools/lora/synthetic.py's cases (no GPU, no download).
//
//     lora_reader_test <fixture folder> <data/lora/names.json>
//
// For each case of <fixture>/cases.json: read, fit to its small model, then compare what must come out: a refusal's sentence,
// the tables bit for bit (numpy computed them from the checkpoint order, the value heads by reshaping as llama.cpp does), the
// packed tables of the same adapter in its other format, the notes. Then: a good PEFT and a good GGUF file cut at every byte
// count are refused unless every byte read is still there; every byte of their headers changed three ways is read or refused
// (and what is read is whole); PEFT's pattern rule; the FP16 rounding against the kernels' converter.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/lora/adapter.hpp"
#include "basalt/lora/pack.hpp"
#include "basalt/platform/file.hpp"

#include "../../src/lora/readers.hpp"
#include "../../src/program/grammar/json_value.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace basalt;
using program::grammar::JsonReader;
using program::grammar::JsonValue;

namespace {

int failures = 0;
long checks = 0;

void expect(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

bool read_file(const std::string& path, std::string& out) {
    uint64_t n = 0;
    if (!platform::file_size(path, n)) return false;
    out.assign((size_t) n, '\0');
    const int fd = platform::open_fd_utf8(path);
    const bool ok = fd >= 0 && (n == 0 || platform::pread_all(fd, &out[0], n, 0));
    if (fd >= 0) platform::close_fd(fd);
    return ok;
}

bool write_file(const std::string& path, const std::string& bytes) {
    const int fd = platform::open_write_utf8(path);
    const bool ok = fd >= 0 && (bytes.empty() || platform::pwrite_all(fd, bytes.data(), bytes.size(), 0));
    if (fd >= 0) platform::close_fd(fd);
    return ok;
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

bool printable(const std::string& s) {
    for (unsigned char c : s)
        if (c < 0x20 || c == 0x7F) return false;
    return true;
}

lora::Model model_of(const JsonValue& m) {
    lora::Model out;
    out.family = m.get("family")->s;
    out.layers = (int) m.get("layers")->as_int();
    for (const auto& s : m.get("sites")->items) out.sites.push_back({s.items[0].s, s.items[1].as_int(), s.items[2].as_int()});
    if (const JsonValue* g = m.get("gdn")) {
        out.gdn_k_heads = (int) g->items[0].as_int();
        out.gdn_v_heads = (int) g->items[1].as_int();
        out.gdn_k_dim = (int) g->items[2].as_int();
        out.gdn_v_dim = (int) g->items[3].as_int();
    }
    return out;
}

/// The tables `f` against those of the case (numpy's), bit for bit.
void compare_tables(const std::string& name, const lora::Fitted& f, const JsonValue& want, const std::vector<float>& blob) {
    expect(f.tables.size() == want.items.size(), name + ": " + std::to_string(f.tables.size()) + " tables, " +
                                                     std::to_string(want.items.size()) + " expected");
    // the fit sorts its tables by site and row; numpy's are matched by the same key
    std::map<std::pair<std::string, int64_t>, const JsonValue*> by;
    for (const auto& w : want.items) by[{w.get("site")->s, w.get("row0")->as_int()}] = &w;
    for (const auto& t : f.tables) {
        const auto it = by.find({t.site, t.row0});
        if (it == by.end()) {
            expect(false, name + ": an unexpected table on " + t.site);
            continue;
        }
        const JsonValue& w = *it->second;
        const std::string who = name + ": " + t.site + " row " + std::to_string(t.row0);
        expect(t.n == w.get("n")->as_int() && t.k == w.get("k")->as_int() && t.rank == w.get("rank")->as_int(),
               who + ": its sizes (n " + std::to_string(t.n) + ", k " + std::to_string(t.k) + ", rank " + std::to_string(t.rank) + ")");
        expect(same_bits(t.scale, (float) w.get("scale")->as_double()), who + ": its scale " + std::to_string(t.scale));
        const size_t a0 = (size_t) w.get("a")->as_int(), b0 = (size_t) w.get("b")->as_int();
        bool a_ok = t.a.size() == (size_t) (t.rank * t.k) && a0 + t.a.size() <= blob.size();
        bool b_ok = t.b.size() == (size_t) (t.n * t.rank) && b0 + t.b.size() <= blob.size();
        for (size_t i = 0; a_ok && i < t.a.size(); ++i) a_ok = same_bits(t.a[i], blob[a0 + i]);
        for (size_t i = 0; b_ok && i < t.b.size(); ++i) b_ok = same_bits(t.b[i], blob[b0 + i]);
        expect(a_ok, who + ": A differs from numpy's");
        expect(b_ok, who + ": B differs from numpy's");
    }
}

std::vector<lora::Packed> packed(const lora::Fitted& f, std::vector<std::string>& keys) {
    std::vector<lora::Packed> out;
    for (const auto& t : f.tables) {
        lora::Packed p;
        std::string err;
        expect(lora::pack(t, 1.0, p, err), "pack " + t.site + ": " + err);
        // each matrix's largest magnitude lands in [2^13, 2^14) (a matrix of zeros stays zero), and the powers of two come back
        for (const auto* m : {&p.a, &p.b}) {
            float big = 0.0f;
            for (uint16_t h : *m) big = std::max(big, std::fabs(kernels::f32_from_f16(h)));
            expect(big == 0.0f || (big >= 8192.0f && big < 16384.0f), "pack " + t.site + ": its largest value " + std::to_string(big));
        }
        expect(same_bits(p.unscale, std::ldexp(1.0f, -(p.ea + p.eb))), "pack " + t.site + ": unscale");
        keys.push_back(t.site + "@" + std::to_string(t.row0) + "x" + std::to_string(t.n) + "k" + std::to_string(t.k) + "r" +
                       std::to_string(t.rank));
        out.push_back(std::move(p));
    }
    return out;
}

/// What an adapter that was read holds is whole: sizes that agree, finite values, a rank within the limit.
bool whole(const lora::Adapter& a) {
    for (const auto& p : a.pairs) {
        if (p.rank < 1 || p.rank > lora::kMaxRank || p.k < 1 || p.n < 1) return false;
        if (p.a.size() != (size_t) (p.rank * p.k) || p.b.size() != (size_t) (p.n * p.rank) || !std::isfinite(p.scale)) return false;
        for (float v : p.a) if (!std::isfinite(v)) return false;
        for (float v : p.b) if (!std::isfinite(v)) return false;
    }
    return true;
}

/// Every byte count of `file` (in `folder`, read as `as`): refused below `need`, and read from `need` on.
void cut_short(const std::string& folder, const std::string& file, const std::string& as, uint64_t need, const lora::Names& names,
               const std::string& family, const std::string& tmp) {
    std::string bytes;
    expect(read_file(folder + "/" + file, bytes), "read " + file);
    std::string cfg;
    const bool peft = as.size() > 12 && as.compare(as.size() - 12, 12, ".safetensors") == 0;
    if (peft) expect(read_file(folder + "/adapter_config.json", cfg) && write_file(tmp + "/adapter_config.json", cfg), "config copy");
    long wrong = 0;
    for (uint64_t n = 0; n <= bytes.size(); ++n) {
        if (!write_file(tmp + "/" + as, bytes.substr(0, (size_t) n))) { ++wrong; continue; }
        lora::Adapter a;
        std::string err;
        const bool ok = lora::read(tmp + "/" + as, family, names, a, err);
        if (ok != (n >= need) || (!ok && err.rfind("lora: ", 0) != 0) || (ok && !whole(a))) {
            if (wrong < 3) std::printf("  cut at %llu of %zu: %s\n", (unsigned long long) n, bytes.size(), ok ? "read" : err.c_str());
            ++wrong;
        }
    }
    expect(wrong == 0, file + " cut short: " + std::to_string(wrong) + " byte counts not handled as they must be");
}

/// Every byte of the first `head` bytes of `file`, set three other ways: read whole, or refused with a sentence.
void bytes_changed(const std::string& folder, const std::string& file, const std::string& as, uint64_t head, const lora::Names& names,
                   const std::string& family, const std::string& tmp) {
    std::string bytes;
    expect(read_file(folder + "/" + file, bytes), "read " + file);
    std::string cfg;
    if (read_file(folder + "/adapter_config.json", cfg)) write_file(tmp + "/adapter_config.json", cfg);
    long bad = 0, read_ok = 0, refused = 0;
    for (uint64_t i = 0; i < head && i < bytes.size(); ++i) {
        for (unsigned char v : {(unsigned char) (bytes[(size_t) i] ^ 0x01), (unsigned char) 0x00, (unsigned char) 0xFF}) {
            if ((unsigned char) bytes[(size_t) i] == v) continue;
            std::string b = bytes;
            b[(size_t) i] = (char) v;
            write_file(tmp + "/" + as, b);
            lora::Adapter a;
            std::string err;
            if (lora::read(tmp + "/" + as, family, names, a, err)) {
                ++read_ok;
                if (!whole(a)) {
                    if (bad < 3) std::printf("  byte %llu set to %u: read, but not whole\n", (unsigned long long) i, v);
                    ++bad;
                }
            } else {
                ++refused;
                if (err.rfind("lora: ", 0) != 0 || !printable(err)) {
                    if (bad < 3) std::printf("  byte %llu set to %u: refused as \"%s\"\n", (unsigned long long) i, v, err.c_str());
                    ++bad;
                }
            }
        }
    }
    expect(bad == 0, file + ": " + std::to_string(bad) + " changed headers read badly");
    std::printf("  %s: %ld changed headers read, %ld refused\n", file.c_str(), read_ok, refused);
}

void patterns() {
    using lora::detail::pattern_matches;
    struct Case {
        const char* key;
        const char* name;
        bool supported, hit;
    } kCases[] = {
        {"q_proj", "model.layers.0.self_attn.q_proj", true, true},
        {"self_attn.q_proj", "model.layers.0.self_attn.q_proj", true, true},
        {"proj", "model.layers.0.self_attn.q_proj", true, false},          // a suffix starts after a dot
        {"o_proj", "model.layers.0.self_attn.q_proj", true, false},
        {"layers.1.self_attn.q_proj", "model.layers.11.self_attn.q_proj", true, false},
        {"layers.1.self_attn.q_proj", "model.layers.1.self_attn.q_proj", true, true},
        {"self_attn.o.proj", "model.layers.0.self_attn.o_proj", true, true},   // '.' is any character, as in PEFT's regex
        {"self_attn\\.o\\.proj", "model.layers.0.self_attn.o_proj", true, false},
        {"^model.layers.0.self_attn.q_proj$", "model.layers.0.self_attn.q_proj", true, true},
        {"^layers.0.self_attn.q_proj", "model.layers.0.self_attn.q_proj", true, false},
        {"q_proj|k_proj", "model.layers.0.self_attn.q_proj", false, false},
        {"layers.*.q_proj", "model.layers.0.self_attn.q_proj", false, false},
        {"[0-9]", "x", false, false},
    };
    for (const auto& c : kCases) {
        bool hit = false;
        const bool supported = pattern_matches(c.key, c.name, hit);
        expect(supported == c.supported && (!supported || hit == c.hit),
               std::string("pattern ") + c.key + " on " + c.name + ": " + (supported ? (hit ? "hit" : "miss") : "unsupported"));
    }
}

void rounding() {
    // f16_nearest from a double against the kernels' f16_from_f32 (checked there against numpy) on floats: one rounding each
    std::mt19937 rng(7);
    long wrong = 0;
    for (int i = 0; i < 2000000; ++i) {
        uint32_t u = rng();
        float f;
        std::memcpy(&f, &u, 4);
        if (!std::isfinite(f) || std::fabs(f) >= 65520.0f) continue;
        if (lora::f16_nearest((double) f) != kernels::f16_from_f32(f)) ++wrong;
    }
    for (uint32_t h = 0; h < 0x7C00u; ++h) {   // every finite fp16, both signs: exact, and the ties between two of them
        const double v = (double) kernels::f32_from_f16((uint16_t) h);
        if (lora::f16_nearest(v) != h || lora::f16_nearest(-v) != (h | 0x8000u)) ++wrong;
        if (h + 1 < 0x7C00u) {
            const double mid = (v + (double) kernels::f32_from_f16((uint16_t) (h + 1))) / 2.0;
            if (lora::f16_nearest(mid) != ((h & 1u) ? h + 1 : h)) ++wrong;
        }
    }
    expect(wrong == 0, "f16_nearest: " + std::to_string(wrong) + " values rounded otherwise than the kernels' converter");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: lora_reader_test <fixture folder> <names.json>\n");
        return 2;
    }
    const std::string dir = argv[1];
    lora::Names names;
    std::string err;
    if (!names.load(argv[2], err)) {
        std::printf("FAIL names: %s\n", err.c_str());
        return 1;
    }
    std::string text;
    JsonValue doc;
    if (!read_file(dir + "/cases.json", text) || !JsonReader::parse(text, doc, err)) {
        std::printf("FAIL %s/cases.json: %s (run tools/lora/synthetic.py --out %s)\n", dir.c_str(), err.c_str(), dir.c_str());
        return 1;
    }
    std::string raw;
    read_file(dir + "/tables.f32", raw);
    std::vector<float> blob(raw.size() / 4);
    if (!blob.empty()) std::memcpy(blob.data(), raw.data(), blob.size() * 4);

    std::map<std::string, std::vector<lora::Packed>> done;
    std::map<std::string, std::vector<std::string>> done_keys;
    int cases = 0;
    for (const auto& c : doc.get("cases")->items) {
        ++cases;
        const std::string name = c.get("name")->s, want = c.get("expect")->s;
        const lora::Model m = model_of(*doc.get("models")->get(c.get("model")->s));
        const JsonValue* t_only = c.get("text_only");
        lora::Adapter ad;
        lora::Fitted f;
        std::string e;
        bool ok = lora::read(dir + "/" + c.get("path")->s, m.family, names, ad, e);
        if (ok) ok = lora::fit(ad, m, t_only && t_only->is_true(), f, e);
        if (want != "ok") {
            expect(!ok && e.find(want) != std::string::npos && e.rfind("lora: ", 0) == 0 && printable(e),
                   name + ": expected a refusal with \"" + want + "\", got " + (ok ? "none" : "\"" + e + "\""));
            continue;
        }
        expect(ok, name + ": refused: " + e);
        if (!ok) continue;
        if (const JsonValue* tables = c.get("tables")) compare_tables(name, f, *tables, blob);
        if (const JsonValue* note = c.get("notes")) {
            bool seen = false;
            for (const auto& n : f.notes) seen |= n.find(note->s) != std::string::npos && printable(n);
            expect(seen, name + ": no note with \"" + note->s + "\"");
        } else {
            expect(f.notes.empty(), name + ": an unexpected note: " + (f.notes.empty() ? "" : f.notes[0]));
        }
        std::vector<std::string> keys;
        done[name] = packed(f, keys);
        done_keys[name] = keys;
        if (const JsonValue* same = c.get("same_as")) {
            const auto& a = done[name];
            const auto& b = done[same->s];
            bool eq = a.size() == b.size() && done_keys[name] == done_keys[same->s];
            for (size_t i = 0; eq && i < a.size(); ++i)
                eq = a[i].a == b[i].a && a[i].b == b[i].b && same_bits(a[i].unscale, b[i].unscale);
            expect(eq, name + ": its packed tables differ from " + same->s + "'s");
        }
        expect(ad.fingerprint != 0, name + ": no fingerprint");
    }

    const std::string tmp = dir + "/scratch";   // in the fixture's folder, which the build owns
    expect(platform::make_dirs(tmp), "a scratch folder");
    {
        // the safetensors file: every byte counts; the GGUF: up to its last tensor's last byte (the padding after it is not read)
        std::string g;
        read_file(dir + "/gemma4-o-f32.gguf", g);
        uint64_t need = 0;
        {
            basalt::GgufFile gf(dir + "/gemma4-o-f32.gguf");
            for (const auto& t : gf.tensors()) need = std::max(need, gf.data_start() + t.offset + basalt::tensor_payload_bytes(t));
        }
        std::string st;
        read_file(dir + "/gemma4-o-f32/peft/adapter_model.safetensors", st);
        cut_short(dir + "/gemma4-o-f32/peft", "adapter_model.safetensors", "adapter_model.safetensors", st.size(), names, "gemma4", tmp);
        cut_short(dir, "gemma4-o-f32.gguf", "cut.gguf", need, names, "gemma4", tmp);
        uint64_t head = 0;
        for (int i = 7; i >= 0; --i) head = head << 8 | (unsigned char) st[(size_t) i];
        bytes_changed(dir + "/gemma4-o-f32/peft", "adapter_model.safetensors", "adapter_model.safetensors", 8 + head, names, "gemma4", tmp);
        basalt::GgufFile gf(dir + "/gemma4-o-f32.gguf");
        bytes_changed(dir, "gemma4-o-f32.gguf", "changed.gguf", gf.data_start(), names, "gemma4", tmp);
    }
    patterns();
    rounding();
    {
        lora::Adapter a;
        std::string e;
        expect(!lora::read(dir + "/gemma4-o-f32.gguf", "nonesuch", names, a, e) &&
                   e == "lora: no adapter names are known for the model family nonesuch",
               "an unknown family: " + e);
    }
    std::printf("lora_reader_test: %d cases, %ld checks, %d failures\n", cases, checks, failures);
    return failures == 0 ? 0 : 1;
}
