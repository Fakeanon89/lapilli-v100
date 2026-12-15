// src/lora/names.cpp - data/lora/names.json, read (tools/lora/names.py writes it from the converters' tables).
#include "basalt/lora/adapter.hpp"

#include "../program/grammar/json_value.hpp"
#include "basalt/platform/file.hpp"
#include "common.hpp"

#include <vector>

namespace basalt::lora {

using program::grammar::JsonReader;
using program::grammar::JsonValue;

namespace {

const JsonValue* member(const JsonValue& o, const char* key, JsonValue::Type type, std::string& err) {
    const JsonValue* v = o.is(JsonValue::Type::Object) ? o.get(key) : nullptr;
    if (!v || !v->is(type)) {
        err = std::string("names.json: ") + key + " missing or of the wrong kind";
        return nullptr;
    }
    return v;
}

bool strings(const JsonValue& v, std::vector<std::string>& out, std::string& err) {
    if (!v.is(JsonValue::Type::Array)) { err = "names.json: a list of names expected"; return false; }
    for (const auto& s : v.items) {
        if (!s.is(JsonValue::Type::String)) { err = "names.json: a list of names expected"; return false; }
        out.push_back(s.s);
    }
    return true;
}

bool order_of(const std::string& s, Order& o) {
    static const struct { const char* name; Order order; } kOrders[] = {
        {"vrows", Order::VRows}, {"zrows", Order::ZRows}, {"vcols", Order::VCols}, {"heads", Order::Heads},
    };
    for (const auto& k : kOrders)
        if (s == k.name) { o = k.order; return true; }
    return false;
}

bool entries(const JsonValue& table, std::map<std::string, Names::Entry>& out, std::string& err) {
    if (!table.is(JsonValue::Type::Object)) { err = "names.json: a table of names expected"; return false; }
    for (const auto& [module, v] : table.members) {
        Names::Entry e;
        if (!v.is(JsonValue::Type::Object)) { err = "names.json: " + module + ": an object expected"; return false; }
        if (const JsonValue* g = v.get("gguf")) {
            if (!g->is(JsonValue::Type::String)) { err = "names.json: " + module + ": gguf is not a name"; return false; }
            e.gguf = g->s;
        }
        if (const JsonValue* s = v.get("split")) {
            if (!strings(*s, e.split, err)) return false;
        }
        if (const JsonValue* o = v.get("order")) {
            if (!o->is(JsonValue::Type::String) || !order_of(o->s, e.order)) {
                err = "names.json: " + module + ": an unknown order";
                return false;
            }
        }
        if (const JsonValue* p = v.get("part")) {
            if (!p->is(JsonValue::Type::String) || (p->s != "q" && p->s != "k" && p->s != "v")) {
                err = "names.json: " + module + ": an unknown part";
                return false;
            }
            e.order = p->s == "q" ? Order::PartQ : p->s == "k" ? Order::PartK : Order::PartV;
        }
        if (e.gguf.empty() == e.split.empty()) {
            err = "names.json: " + module + ": one of gguf and split expected";
            return false;
        }
        if (!out.emplace(module, e).second) { err = "names.json: " + module + " is named twice"; return false; }
    }
    return true;
}

}  // namespace

std::string Names::shipped() { return platform::install_root() + "/data/lora/names.json"; }

const Names::Family* Names::family(const std::string& name) const {
    const auto it = families_.find(name);
    return it == families_.end() ? nullptr : &it->second;
}

bool Names::load(const std::string& path, std::string& err) {
    uint64_t bytes = 0;
    if (!platform::file_size(path, bytes) || bytes > (16u << 20)) {
        err = "cannot read " + path;
        return false;
    }
    std::string text((size_t) bytes, '\0');
    const int fd = platform::open_fd_utf8(path);
    const bool ok = fd >= 0 && platform::pread_all(fd, &text[0], bytes, 0);
    if (fd >= 0) platform::close_fd(fd);
    if (!ok) {
        err = "cannot read " + path;
        return false;
    }
    JsonValue doc;
    if (!JsonReader::parse(text, doc, err)) {
        err = path + ": " + err;
        return false;
    }
    const JsonValue* roots = member(doc, "roots", JsonValue::Type::Array, err);
    const JsonValue* fams = member(doc, "families", JsonValue::Type::Object, err);
    if (!roots || !fams || !strings(*roots, roots_, err)) return false;
    for (const auto& [name, f] : fams->members) {
        Family fam;
        const JsonValue* archs = member(f, "archs", JsonValue::Type::Array, err);
        const JsonValue* layer = member(f, "layer", JsonValue::Type::Object, err);
        const JsonValue* global = member(f, "global", JsonValue::Type::Object, err);
        const JsonValue* fused = member(f, "fused", JsonValue::Type::Object, err);
        const JsonValue* rename = member(f, "rename", JsonValue::Type::Object, err);
        const JsonValue* extra = member(f, "extra", JsonValue::Type::Object, err);
        if (!archs || !layer || !global || !fused || !rename || !extra) return false;
        if (!strings(*archs, fam.archs, err) || !entries(*layer, fam.layer, err) || !entries(*global, fam.global, err)) return false;
        if (const JsonValue* x = extra->get("layer"); x && !entries(*x, fam.layer, err)) return false;
        if (const JsonValue* x = extra->get("global"); x && !entries(*x, fam.global, err)) return false;
        for (const auto& [k, v] : fused->members) {
            std::vector<std::string> parts;
            if (!strings(v, parts, err)) return false;
            fam.fused[k] = parts;
        }
        for (const auto& [k, v] : rename->members) {
            if (!v.is(JsonValue::Type::String)) { err = "names.json: rename " + k + ": a name expected"; return false; }
            fam.rename[k] = v.s;
        }
        families_[name] = std::move(fam);
    }
    return true;
}

}  // namespace basalt::lora
