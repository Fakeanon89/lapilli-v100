// src/program/serve/lora_book.cpp - (Lapilli) the adapters an engine placed (LORA LOAD), and a request's mix of them.
#include "lora_book.hpp"

#include "basalt/log.hpp"
#include "basalt/lora/adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace basalt::program::serve {

namespace L = basalt::kernels::lora;

LoraMix lora_none() {
    LoraMix m{};
    for (int s = 0; s < L::kMixed; ++s) {
        m.who[s] = -1;
        m.scale[s] = 0.0f;
    }
    return m;
}

bool lora_uses(const LoraMix& m, int number) {
    for (int s = 0; s < L::kMixed; ++s)
        if (m.who[s] == number) return true;
    return false;
}

namespace {

/// A whole number 0..kAdapters-1 spelled exactly; -1 otherwise.
int number_of(const std::string& s) {
    if (s.size() != 1 || s[0] < '0' || s[0] >= '0' + L::kAdapters) return -1;
    return s[0] - '0';
}

std::string loaded_list(const LoraBook& b) {
    std::string out;
    for (int i = 0; i < L::kAdapters; ++i)
        if (b.at[(size_t) i].on) out += (out.empty() ? "" : ", ") + std::to_string(i);
    return out.empty() ? "none" : out;
}

std::string hex16(uint64_t v) {
    char t[17];
    std::snprintf(t, sizeof t, "%016llx", (unsigned long long) v);
    return t;
}

}  // namespace

bool LoraBook::parse(const std::string& text, LoraMix& mix, std::string& err) const {
    mix = lora_none();
    std::vector<std::pair<int, float>> got;
    size_t at_ = 0;
    while (at_ <= text.size()) {
        const size_t comma = std::min(text.find(',', at_), text.size());
        const std::string item = text.substr(at_, comma - at_);
        at_ = comma + 1;
        const size_t colon = item.find(':');
        const int n = colon == std::string::npos ? -1 : number_of(item.substr(0, colon));
        const std::string f = colon == std::string::npos ? std::string() : item.substr(colon + 1);
        char* end = nullptr;
        const float force = f.empty() ? NAN : std::strtof(f.c_str(), &end);
        if (n < 0 || end == nullptr || *end != '\0') {
            err = "lora: expected <adapter>:<force>, got \"" + item.substr(0, 40) + "\"";
            return false;
        }
        if (!at[(size_t) n].on) {
            err = "lora: no adapter " + std::to_string(n) + ". Loaded: " + loaded_list(*this);
            return false;
        }
        if (!std::isfinite(force) || force < -10.0f || force > 10.0f) {
            err = "lora: the force of adapter " + std::to_string(n) + " must be a number from -10 to 10";
            return false;
        }
        if (std::any_of(got.begin(), got.end(), [&](const std::pair<int, float>& g) { return g.first == n; })) {
            err = "lora: adapter " + std::to_string(n) + " appears twice";
            return false;
        }
        got.emplace_back(n, force);
        if (comma == text.size()) break;
    }
    got.erase(std::remove_if(got.begin(), got.end(), [](const std::pair<int, float>& g) { return g.second == 0.0f; }), got.end());
    if (got.size() > (size_t) L::kMixed) {
        err = "lora: at most " + std::to_string(L::kMixed) + " adapters in one request";
        return false;
    }
    std::sort(got.begin(), got.end());
    for (size_t s = 0; s < got.size(); ++s) {
        mix.who[s] = (int8_t) got[s].first;
        mix.scale[s] = got[s].second;
    }
    return true;
}

uint64_t LoraBook::key(const LoraMix& mix) const {
    if (lora_empty(mix)) return 0;
    uint64_t h = basalt::lora::fnv1a("lapilli lora mix", 16);
    for (int s = 0; s < L::kMixed && mix.who[s] >= 0; ++s) {
        const uint64_t f = at[(size_t) mix.who[s]].fingerprint;
        uint32_t bits = 0;
        std::memcpy(&bits, &mix.scale[s], 4);
        h = basalt::lora::fnv1a(&f, sizeof f, h);
        h = basalt::lora::fnv1a(&bits, sizeof bits, h);
    }
    h &= 0x7FFFFFFFFFFFFFFFull;
    return h != 0 ? h : 1;
}

bool LoraBook::command(const std::string& line, basalt::model::LoadedModel& model, const std::function<bool(int)>& in_use,
                       std::string& reply, std::string& err) {
    // LORA, the verb, the number, then a LOAD's text_only flag and its path: the rest of the line, spaces and all
    std::vector<std::string> w;
    size_t pos = 0;
    for (int i = 0; i < 5 && pos < line.size(); ++i) {
        while (pos < line.size() && line[pos] == ' ') ++pos;
        if (pos >= line.size()) break;
        const bool rest = i == 4 && w[1] == "LOAD";
        const size_t end = rest ? line.size() : std::min(line.find(' ', pos), line.size());
        w.push_back(line.substr(pos, end - pos));
        pos = end;
    }
    const int n = w.size() > 2 ? number_of(w[2]) : -1;
    if (w.size() >= 2 && w[1] == "DROP" && w.size() == 3 && n >= 0) {
        if (!at[(size_t) n].on) {
            err = "lora: no adapter " + std::to_string(n) + ". Loaded: " + loaded_list(*this);
            return false;
        }
        if (in_use(n)) {
            err = "lora: adapter " + std::to_string(n) + " is in use by a running request";
            return false;
        }
        if (const basalt::model::Result r = model.lora_drop(n); !r.ok()) {
            err = r.message.rfind("lora: ", 0) == 0 ? r.message : "lora: " + r.message;
            return false;
        }
        at[(size_t) n] = Placed{};
        reply = "LORA " + std::to_string(n) + " dropped";
        return true;
    }
    if (!(w.size() == 5 && w[1] == "LOAD" && n >= 0 && (w[3] == "0" || w[3] == "1") && !w[4].empty())) {
        err = "lora: expected LORA LOAD <0-7> <text_only 0|1> <path> or LORA DROP <0-7>";
        return false;
    }
    if (at[(size_t) n].on) {
        err = "lora: adapter " + std::to_string(n) + " is loaded already: drop it first";
        return false;
    }
    basalt::lora::Model m;
    model.lora_model(m);
    if (m.sites.empty()) {
        err = "lora: this model takes no adapters: Lapilli applies them to Gemma 4 for now";
        return false;
    }
    basalt::lora::Names names;
    std::string e;
    if (!names.load(basalt::lora::Names::shipped(), e)) {
        err = "lora: the engine cannot read its table of names (" + e + ")";
        return false;
    }
    basalt::lora::Adapter a;
    basalt::lora::Fitted f;
    if (!basalt::lora::read(w[4], m.family, names, a, err) || !basalt::lora::fit(a, m, w[3] == "1", f, err)) return false;
    if (const basalt::model::Result r = model.lora_load(n, f, a.fingerprint); !r.ok()) {
        err = r.message.rfind("lora: ", 0) == 0 ? r.message : "lora: " + r.message;
        return false;
    }
    Placed p;
    p.on = true;
    p.fingerprint = a.fingerprint;
    p.tables = (int) f.tables.size();
    for (const basalt::lora::Table& t : f.tables) {
        p.rank = std::max(p.rank, t.rank);
        p.bytes += (int64_t) ((t.rank + 7) / 8 * 8) * (t.k + t.n) * 2;   // FP16 A and B, the rank padded to 8 (kernels/lora.hpp)
    }
    at[(size_t) n] = p;
    used = true;
    reply = "LORA " + std::to_string(n) + " rank=" + std::to_string(p.rank) + " tables=" + std::to_string(p.tables) +
            " bytes=" + std::to_string(p.bytes) + " fingerprint=" + hex16(p.fingerprint);
    std::string notes;
    for (const std::string& note : f.notes) notes += (notes.empty() ? "" : " / ") + note;
    if (!notes.empty()) reply += " note=" + notes;
    for (const std::string& note : f.notes) basalt::log::info("basalt lora", "%s", note.c_str());
    basalt::log::info("basalt lora", "adapter %d: %d tables, rank %d, %lld bytes, from %s", n, p.tables, p.rank,
                      (long long) p.bytes, w[4].c_str());
    return true;
}

}  // namespace basalt::program::serve
