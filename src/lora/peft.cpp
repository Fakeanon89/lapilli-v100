// src/lora/peft.cpp - a PEFT adapter: adapter_config.json and adapter_model.safetensors.
//
// The config says how strong each matrix is (r, lora_alpha, use_rslora, rank_pattern, alpha_pattern) and which variant of
// LoRA the adapter is. Everything that changes the arithmetic is read or refused; a key this reader does not know is
// refused when it is set to anything but its empty value, so a newer PEFT's new option cannot be dropped in silence.
//
// A tensor's name is [base_model.model.]<root><module>.lora_A[.default][.weight] (lora_B the same): the root is one of
// names.json's, the module is layers.N.<matrix> or a global one (the head). names.json says which pack matrix it is.
#include "readers.hpp"

#include "../program/grammar/json_value.hpp"
#include "basalt/platform/file.hpp"
#include "common.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <utility>

namespace basalt::lora::detail {

using program::grammar::JsonReader;
using program::grammar::JsonValue;
using Type = JsonValue::Type;

bool pattern_matches(const std::string& key, const std::string& name, bool& hit) {
    // the key as atoms: 0 a dot, 1 any character, else the character itself
    std::string atoms;
    std::vector<char> kind;
    size_t i = 0;
    bool anchored = false;
    if (i < key.size() && key[i] == '^') { anchored = true; ++i; }
    size_t end = key.size();
    if (end > i && key[end - 1] == '$' && (end < 2 || key[end - 2] != '\\')) --end;
    for (; i < end; ++i) {
        const char c = key[i];
        if (c == '\\') {
            if (i + 1 >= end || key[i + 1] != '.') return false;
            atoms += '.';
            kind.push_back(0);
            ++i;
        } else if (c == '.') {
            atoms += '.';
            kind.push_back(1);
        } else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_') {
            atoms += c;
            kind.push_back(2);
        } else {
            return false;
        }
    }
    hit = false;
    if (atoms.empty()) return false;
    for (size_t s = 0; s <= name.size(); ++s) {
        if (s > 0 && (anchored || name[s - 1] != '.')) continue;   // (.*\.)? ends at a dot; ^ allows the start only
        if (name.size() - s != atoms.size()) continue;
        bool ok = true;
        for (size_t j = 0; j < atoms.size() && ok; ++j)
            ok = kind[j] == 1 || name[s + j] == atoms[j];
        if (ok) { hit = true; break; }
    }
    return true;
}

namespace {

bool inactive(const JsonValue& v) {
    switch (v.type) {
    case Type::Null: return true;
    case Type::Bool: return !v.b;
    case Type::Number: return v.as_double() == 0.0;
    case Type::String: return v.s.empty();
    case Type::Array: return v.items.empty();
    case Type::Object: return v.members.empty();
    }
    return false;
}

std::string list_of(const JsonValue& v) {
    std::string out;
    if (v.is(Type::Array)) {
        for (size_t i = 0; i < v.items.size() && i < 4; ++i)
            out += (i ? ", " : "") + (v.items[i].is(Type::String) ? shown(v.items[i].s) : std::string("..."));
        if (v.items.size() > 4) out += ", ...";
    } else if (v.is(Type::Object)) {
        for (size_t i = 0; i < v.members.size() && i < 4; ++i) out += (i ? ", " : "") + shown(v.members[i].first);
        if (v.members.size() > 4) out += ", ...";
    } else if (v.is(Type::String)) {
        out = shown(v.s);
    }
    return out;
}

[[noreturn]] void variant(const char* name) {
    refuse(std::string("this adapter uses ") + name + ", which Lapilli does not run. Merge it into the model, then convert the model");
}

struct Pattern {
    std::string key;
    double value = 0;
};

struct Config {
    int r = 8;                 // PEFT's defaults
    double alpha = 8;
    bool rslora = false;
    std::vector<Pattern> ranks, alphas;
    std::string text;
};

std::vector<Pattern> patterns(const JsonValue& v, const char* field, bool integer) {
    std::vector<Pattern> out;
    if (v.is(Type::Null)) return out;
    if (!v.is(Type::Object)) refuse(std::string("adapter_config.json: ") + field + " is not an object");
    for (const auto& [key, value] : v.members) {
        bool hit = false;
        if (!pattern_matches(key, "", hit))
            refuse(std::string("adapter_config.json: the ") + field + " key " + shown(key) +
                   " is a regular expression Lapilli does not read (letters, digits, '_', '.', '\\.', '^' and '$' only)");
        int64_t i = 0;
        if (!value.is(Type::Number) || (integer && (!value.parse_int64(i) || i < 1 || i > (1 << 30))) ||
            !std::isfinite(value.as_double()))
            refuse(std::string("adapter_config.json: the ") + field + " value of " + shown(key) + " is not " +
                   (integer ? "a positive integer" : "a finite number"));
        out.push_back({key, integer ? (double) i : value.as_double()});
    }
    return out;
}

Config config(const std::string& path) {
    const std::string file = base_name(path);
    uint64_t bytes = 0;
    if (!platform::file_size(path, bytes)) refuse("no such file: " + path);
    if (bytes > (1u << 20)) refuse(file + " is larger than 1 MiB");
    Config c;
    c.text.resize((size_t) bytes);
    {
        Fd fd(path);
        read_at(fd.get(), 0, &c.text[0], bytes, file);
    }
    JsonValue doc;
    std::string err;
    if (!JsonReader::parse(c.text, doc, err)) refuse(file + " is not valid JSON: " + err);
    if (!doc.is(Type::Object)) refuse(file + " is not a JSON object");
    std::set<std::string> seen;
    for (const auto& m : doc.members)
        if (!seen.insert(m.first).second) refuse(file + " names " + shown(m.first) + " twice");

    const JsonValue* type = doc.get("peft_type");
    if (!type || !type->is(Type::String)) refuse(file + " is not a PEFT adapter's config: it has no peft_type");
    if (type->s != "LORA") refuse("this adapter is " + shown(type->s) + ", not LoRA (peft_type)");

    // read: the scale's settings; refused when set: what changes the arithmetic otherwise; known and harmless: the rest
    static const char* const kInformational[] = {
        "peft_type", "base_model_name_or_path", "revision", "task_type", "inference_mode", "auto_mapping", "peft_version",
        "lora_dropout", "megatron_config", "megatron_core", "loftq_config", "eva_config", "corda_config", "astra_config",
        "lora_ga_config", "runtime_config", "ensure_weight_tying", "qalora_group_size", "layers_pattern", "target_modules",
        "exclude_modules", "layers_to_transform", "target_parameters"};
    for (const auto& [key, v] : doc.members) {
        if (key == "r") {
            int64_t r = 0;
            if (!v.parse_int64(r) || r < 1 || r > (1 << 30)) refuse(file + ": r is not a positive integer");
            c.r = (int) r;
        } else if (key == "lora_alpha") {
            if (!v.is(Type::Number) || !std::isfinite(v.as_double())) refuse(file + ": lora_alpha is not a finite number");
            c.alpha = v.as_double();
        } else if (key == "use_rslora") {
            if (!v.is(Type::Bool) && !v.is(Type::Null)) refuse(file + ": use_rslora is not true or false");
            c.rslora = v.is_true();
        } else if (key == "rank_pattern") {
            c.ranks = patterns(v, "rank_pattern", true);
        } else if (key == "alpha_pattern") {
            c.alphas = patterns(v, "alpha_pattern", false);
        } else if (key == "use_dora") {
            if (!inactive(v)) variant("DoRA");
        } else if (key == "alora_invocation_tokens") {
            if (!inactive(v)) variant("aLoRA");
        } else if (key == "velora_config") {
            if (!inactive(v)) variant("VeLoRA");
        } else if (key == "monteclora_config") {
            if (!inactive(v)) variant("MonteCLoRA");
        } else if (key == "use_bdlora") {
            if (!inactive(v)) variant("BD-LoRA");
        } else if (key == "arrow_config") {
            if (!inactive(v)) variant("Arrow");
        } else if (key == "kasa_config") {
            if (!inactive(v)) variant("KaSA");
        } else if (key == "use_qalora") {
            if (!inactive(v)) variant("QA-LoRA");
        } else if (key == "init_lora_weights") {
            if (v.is(Type::Bool) || v.is(Type::Null)) continue;
            if (!v.is(Type::String)) refuse(file + ": init_lora_weights is neither true, false nor a name");
            const std::string& s = v.s;
            if (s == "gaussian" || s == "eva" || s == "orthogonal" || s == "nora") continue;
            if (s == "mica") variant("MiCA");
            if (s.rfind("pissa", 0) == 0 || s == "olora" || s == "corda" || s == "astra" || s == "loftq" || s == "lora_ga")
                refuse("this adapter was trained on base weights its initialization changed (init_lora_weights " + shown(s) +
                       "): save it again with PEFT's path_initial_model_for_weight_conversion");
            refuse(file + ": init_lora_weights " + shown(s) + " is not one Lapilli knows");
        } else if (key == "modules_to_save") {
            if (!inactive(v))
                refuse("this adapter replaces whole matrices (" + list_of(v) + "): merge it into the model, then convert the model");
        } else if (key == "trainable_token_indices") {
            if (!inactive(v))
                refuse("this adapter changes token embeddings (trainable_token_indices): merge it into the model, then convert the model");
        } else if (key == "layer_replication") {
            if (!inactive(v)) refuse("this adapter repeats layers of the model (layer_replication), which Lapilli does not run");
        } else if (key == "bias") {
            if (!v.is(Type::Null) && !(v.is(Type::String) && v.s == "none"))
                refuse("this adapter trains the model's biases (bias: " + list_of(v) + "), which Lapilli does not apply");
        } else if (key == "lora_bias") {
            if (!inactive(v)) refuse("this adapter has a bias in its lora_B matrices (lora_bias), which Lapilli does not apply");
        } else if (key == "fan_in_fan_out") {
            if (!inactive(v)) refuse(file + " sets fan_in_fan_out, which Lapilli does not apply");
        } else if (std::find_if(std::begin(kInformational), std::end(kInformational),
                                [&](const char* k) { return key == k; }) == std::end(kInformational)) {
            if (!inactive(v)) refuse(file + " sets " + shown(key) + ", which Lapilli does not know");
        }
    }
    return c;
}

/// PEFT's rule for one matrix: the first pattern key that matches it (in the file's order), else the default.
double pick(const std::vector<Pattern>& ps, const std::string& key, double fallback) {
    for (const auto& p : ps) {
        bool hit = false;
        pattern_matches(p.key, key, hit);
        if (hit) return p.value;
    }
    return fallback;
}

/// A tensor name taken apart.
struct Name {
    std::string module;     ///< as the file writes it, without the lora suffix (PEFT's key for rank_pattern)
    bool is_a = false;
};

/// Splits a tensor's name at its lora_A or lora_B part. Refuses the lora parts this reader does not apply (embeddings,
/// DoRA's magnitude) and a name that is not a LoRA tensor.
Name split_name(const std::string& full, const std::string& file) {
    std::vector<std::string> seg;
    for (size_t s = 0;;) {
        const size_t d = full.find('.', s);
        seg.push_back(full.substr(s, d == std::string::npos ? std::string::npos : d - s));
        if (d == std::string::npos) break;
        s = d + 1;
    }
    size_t at = seg.size();
    for (size_t i = seg.size(); i-- > 0;) {
        const std::string& x = seg[i];
        if (x == "lora_A" || x == "lora_B" || x == "lora_embedding_A" || x == "lora_embedding_B" || x == "lora_magnitude_vector") {
            at = i;
            break;
        }
    }
    if (at == seg.size() || at == 0)
        refuse(file + ": the tensor " + shown(full) + " is not a LoRA matrix (lora_A or lora_B): merge the adapter into the model, "
               "then convert the model");
    const std::string& part = seg[at];
    if (part == "lora_magnitude_vector") variant("DoRA");
    if (part == "lora_embedding_A" || part == "lora_embedding_B")
        refuse("this adapter changes token embeddings (" + shown(full) + "): merge it into the model, then convert the model");
    const size_t tail = seg.size() - at - 1;
    const bool tail_ok = tail == 0 || (tail == 1 && (seg[at + 1] == "weight" || seg[at + 1] == "default")) ||
                         (tail == 2 && seg[at + 1] == "default" && seg[at + 2] == "weight");
    if (!tail_ok) refuse(file + ": the tensor " + shown(full) + " is not a LoRA matrix (lora_A or lora_B)");
    Name n;
    n.is_a = part == "lora_A";
    for (size_t i = 0; i < at; ++i) n.module += (i ? "." : "") + seg[i];
    return n;
}

bool parse_layer(const std::string& s, size_t& pos, int& layer) {
    const size_t start = pos;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
    if (pos == start || pos - start > 5 || (pos - start > 1 && s[start] == '0') || pos >= s.size() || s[pos] != '.') return false;
    layer = std::stoi(s.substr(start, pos - start));
    ++pos;
    return true;
}

bool vision_root(const std::string& rest) {
    static const char* const kVision[] = {"vision_tower.", "visual.", "vision_model.", "vision.", "multi_modal_projector.",
                                          "mm_projector.", "embed_vision.", "vision_encoder.", "aligner."};
    for (const char* v : kVision)
        if (rest.rfind(v, 0) == 0) return true;
    return false;
}

bool experts_module(const std::string& m) {
    for (size_t s = 0;;) {
        const size_t d = m.find('.', s);
        if (m.compare(s, d == std::string::npos ? std::string::npos : d - s, "experts") == 0) return true;
        if (d == std::string::npos) return false;
        s = d + 1;
    }
}

/// A module name with its expert numbers as N, for a message.
std::string without_numbers(const std::string& m) {
    std::string out;
    for (size_t i = 0; i < m.size();) {
        if (m[i] >= '0' && m[i] <= '9' && (i == 0 || m[i - 1] == '.')) {
            out += 'N';
            while (i < m.size() && m[i] >= '0' && m[i] <= '9') ++i;
        } else {
            out += m[i++];
        }
    }
    return out;
}

struct Half {
    const StTensor* t = nullptr;
};

struct Slot {
    Pair pair;
    std::string key;        // PEFT's name of the module, for the patterns
    Half a, b;
};

}  // namespace

void read_peft(const std::string& st, const std::string& config_path, const Names& names, const Names::Family& fam, Adapter& out) {
    const Config c = config(config_path);
    const std::string file = base_name(st);
    uint64_t file_bytes = 0;
    if (!platform::file_size(st, file_bytes)) refuse("no such file: " + st);
    Fd fd(st);
    const StHeader h = safetensors_header(fd.get(), file_bytes, file);

    std::map<std::string, Slot> slots;    // by module, the checkpoint's name after its root
    std::map<std::string, std::string> owner;   // a module's lora_A or lora_B -> the tensor that holds it
    for (const StTensor& t : h.tensors) {
        const Name n = split_name(t.name, file);
        std::string key = n.module;
        if (key.rfind("base_model.model.", 0) == 0) key = key.substr(17);
        std::string m = key;
        if (m.size() > 7 && m.compare(m.size() - 7, 7, ".weight") == 0) m.resize(m.size() - 7);   // a LoRA on the parameter
        std::string rest = m;
        for (const auto& r : names.roots())
            if (!r.empty() && m.rfind(r, 0) == 0) { rest = m.substr(r.size()); break; }

        if (vision_root(rest)) {
            out.asides.push_back({Aside::Kind::Vision, rest, -1});
            continue;
        }
        Pair p;
        const Names::Entry* e = nullptr;
        size_t pos = 0;
        bool drafter = false;
        if (rest.rfind("mtp.layers.", 0) == 0) { drafter = true; pos = 11; }
        else if (rest.rfind("layers.", 0) == 0) { pos = 7; }
        if (pos) {
            int layer = 0;
            if (!parse_layer(rest, pos, layer)) refuse(file + ": the tensor " + shown(t.name) + " has no layer number Lapilli reads");
            const std::string mod = rest.substr(pos);
            if (experts_module(mod)) {
                out.asides.push_back({Aside::Kind::Experts, without_numbers(mod), layer});
                continue;
            }
            const auto it = fam.layer.find(mod);
            if (it == fam.layer.end())
                refuse("Lapilli does not know the matrix " + shown(mod) + " of this model family (" + shown(t.name) + ")");
            e = &it->second;
            p.layer = layer;
            const std::string blk = drafter ? "mtp." : "blk." + std::to_string(layer) + ".";
            if (!e->gguf.empty()) p.target = blk + e->gguf + ".weight";
            for (const auto& s : e->split) p.split.push_back(blk + s + ".weight");
            if (p.target.empty()) p.target = blk + mod;   // a split matrix: named for messages only
        } else {
            const auto it = fam.global.find(rest);
            if (it == fam.global.end()) {
                if (rest == "embed_tokens" || rest == "embed" || rest == "tok_embeddings")
                    refuse("this adapter changes token embeddings (" + shown(t.name) + "): merge it into the model, then convert the model");
                refuse("Lapilli does not know the matrix " + shown(rest) + " of this model family (" + shown(t.name) + ")");
            }
            e = &it->second;
            p.target = e->gguf + ".weight";
        }
        p.order = e->order;
        p.drafter = drafter;
        p.from = key;
        const std::string id = rest;   // one module, however the file spells its root, suffix or parameter
        auto ins = owner.emplace(id + (n.is_a ? "A" : "B"), t.name);
        if (!ins.second) refuse(file + ": " + shown(ins.first->second) + " and " + shown(t.name) + " are the same matrix");
        Slot& s = slots[id];
        if (s.pair.target.empty()) {
            s.pair = std::move(p);
            s.key = key;
        }
        (n.is_a ? s.a : s.b).t = &t;
    }

    // Every pair whole, its shapes and its rank checked; then the values, read in the file's order and fingerprinted.
    out.fingerprint = fnv1a(c.text.data(), c.text.size());
    out.fingerprint = fnv1a(h.raw.data(), h.raw.size(), out.fingerprint);
    struct Read {
        const StTensor* t;
        std::vector<float>* dst;
    };
    std::vector<Read> reads;
    for (auto& [id, s] : slots) {
        const std::string who = shown(s.key);
        if (!s.a.t || !s.b.t) refuse(file + ": " + who + " has " + (s.a.t ? "lora_A but no lora_B" : "lora_B but no lora_A"));
        const StTensor& A = *s.a.t;
        const StTensor& B = *s.b.t;
        if (A.shape.size() != 2 || B.shape.size() != 2) refuse(file + ": " + who + " is not two matrices (lora_A, lora_B)");
        const uint64_t rank = A.shape[0];
        if (B.shape[1] != rank)
            refuse(file + ": " + who + ": lora_A has rank " + std::to_string(rank) + " and lora_B " + std::to_string(B.shape[1]));
        if (rank == 0 || A.shape[1] == 0 || B.shape[0] == 0) refuse(file + ": " + who + " has an empty matrix");
        if (rank > (uint64_t) kMaxRank)
            refuse("rank " + std::to_string(rank) + " at " + shown(s.pair.target) + ", the most is " + std::to_string(kMaxRank));
        const double r = pick(c.ranks, s.key, c.r);
        if ((double) rank != r)
            refuse(file + ": " + who + " has rank " + std::to_string(rank) + ", adapter_config.json says " + std::to_string((int64_t) r));
        for (const StTensor* t : {&A, &B})
            if (dtype_type(t->dtype) < 0)
                refuse(file + ": " + shown(t->name) + " is stored as " + shown(t->dtype) +
                       ", which Lapilli does not read in an adapter (F32, F16, BF16)");
        const double alpha = pick(c.alphas, s.key, c.alpha);
        const double scale = c.rslora ? alpha / std::sqrt((double) rank) : alpha / (double) rank;
        s.pair.rank = (int) rank;
        s.pair.k = (int64_t) A.shape[1];
        s.pair.n = (int64_t) B.shape[0];
        s.pair.scale = (float) scale;
        if (!std::isfinite(s.pair.scale)) refuse(file + ": the scale of " + who + " is not a finite number");
        s.pair.a.resize((size_t) (rank * A.shape[1]));
        s.pair.b.resize((size_t) (rank * B.shape[0]));
        reads.push_back({&A, &s.pair.a});
        reads.push_back({&B, &s.pair.b});
    }
    std::sort(reads.begin(), reads.end(), [](const Read& x, const Read& y) { return x.t->begin < y.t->begin; });
    std::vector<uint8_t> buf;
    for (const Read& r : reads) {
        const uint64_t n = r.t->end - r.t->begin;
        buf.resize((size_t) n);
        read_at(fd.get(), h.data_start + r.t->begin, buf.data(), n, file);
        out.fingerprint = fnv1a(buf.data(), n, out.fingerprint);
        decode(buf.data(), dtype_type(r.t->dtype), r.dst->size(), r.dst->data(), file + ": " + shown(r.t->name));
    }
    for (auto& [id, s] : slots) out.pairs.push_back(std::move(s.pair));
    std::stable_sort(out.pairs.begin(), out.pairs.end(), [](const Pair& x, const Pair& y) { return x.layer < y.layer; });
}

}  // namespace basalt::lora::detail
