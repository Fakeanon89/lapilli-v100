// src/lora/gguf.cpp - a GGUF adapter, as llama.cpp's convert_lora_to_gguf.py writes them and llama.cpp reads them
// (src/llama-adapter.cpp): general.type "adapter", adapter.type "lora", adapter.lora.alpha, and for every matrix W of
// the model a pair W.lora_a (GGUF shape [k, rank]: rank rows of k values) and W.lora_b ([rank, n]: n rows of rank values).
// The scale is llama.cpp's: alpha / rank, or 1 when alpha is 0.
//
// The file's layout is checked as llama.cpp's GGUF reader checks it: every tensor begins where the one before it ends,
// padded to the file's alignment, and holds its shape's bytes inside the file.
#include "readers.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <map>

namespace basalt::lora::detail {

namespace {

const std::string* text(const GgufFile& g, const char* key) {
    const MetaValue* v = g.get(key);
    return v && v->type == MetaType::STRING ? &v->s : nullptr;
}

struct Half {
    const TensorInfo* a = nullptr;
    const TensorInfo* b = nullptr;
};

void copy_view(const uint8_t* src, uint64_t n, std::vector<uint8_t>& dst, const std::string& file) {
    dst.resize((size_t) n);
    if (n != 0 && !platform::copy_mapped(dst.data(), src, (size_t) n)) refuse(file + " cannot be read");
}

}  // namespace

void read_gguf(const std::string& path, const Names::Family& fam, const std::string& family, Adapter& out) {
    const std::string file = base_name(path);
    std::unique_ptr<GgufFile> gp;
    try {
        gp = std::make_unique<GgufFile>(path);
    } catch (const std::exception& e) {
        refuse(file + " is not a valid GGUF file: " + shown(e.what()));   // its message may hold a name from the file
    }
    const GgufFile& g = *gp;
    const std::string* type = text(g, "general.type");
    if (!type) refuse(file + " is not an adapter: it has no general.type");
    if (*type != "adapter") refuse(file + " is a " + shown(*type) + ", not an adapter (general.type)");
    const std::string* kind = text(g, "adapter.type");
    if (!kind || *kind != "lora") refuse(file + " is not a LoRA adapter (adapter.type " + (kind ? shown(*kind) : std::string("missing")) + ")");
    const std::string* arch = text(g, "general.architecture");
    if (!arch) refuse(file + " does not say which model it is made for (general.architecture)");
    if (std::find(fam.archs.begin(), fam.archs.end(), *arch) == fam.archs.end())
        refuse(file + " is made for " + shown(*arch) + ", this model is " + family);
    if (g.get("adapter.alora.invocation_tokens"))
        refuse("this adapter uses aLoRA, which Lapilli does not run. Merge it into the model, then convert the model");
    float alpha = 0.0f;
    if (const MetaValue* a = g.get("adapter.lora.alpha")) {
        if (!a->is_num()) refuse(file + ": adapter.lora.alpha is not a number");
        alpha = (float) a->num();
        if (!std::isfinite(alpha)) refuse(file + ": adapter.lora.alpha is not a finite number");
    }
    out.arch = *arch;

    // the layout: each tensor where the one before it ends, padded to the alignment, inside the file
    const uint64_t align = g.alignment();
    const uint64_t room = g.file_size() - g.data_start();
    uint64_t at = 0;
    for (const TensorInfo& t : g.tensors()) {
        const uint64_t bytes = tensor_payload_bytes(t);
        if (bytes == 0) refuse(file + ": " + shown(t.name) + " has a type or a shape Lapilli does not read (" + t.type_name() + ")");
        if (t.offset != at) refuse(file + ": " + shown(t.name) + " is not where the tensor before it ends");
        if (t.offset > room || bytes > room - t.offset)
            refuse(file + " is cut short: " + shown(t.name) + " ends past the end of the file");
        at = t.offset + (bytes + align - 1) / align * align;
    }

    // the pairs
    std::map<std::string, Half> halves;
    for (const TensorInfo& t : g.tensors()) {
        const std::string& n = t.name;
        const bool is_a = n.size() > 7 && n.compare(n.size() - 7, 7, ".lora_a") == 0;
        const bool is_b = n.size() > 7 && n.compare(n.size() - 7, 7, ".lora_b") == 0;
        if (!is_a && !is_b) {
            if (n.size() > 12 && n.compare(n.size() - 12, 12, "_norm.weight") == 0)
                refuse(file + ": " + shown(n) + " is a whole vector, not a low-rank pair: Lapilli does not apply it");
            refuse(file + ": " + shown(n) + " is not a low-rank pair (lora_a, lora_b)");
        }
        Half& h = halves[n.substr(0, n.size() - 7)];
        (is_a ? h.a : h.b) = &t;
    }
    std::vector<std::pair<const TensorInfo*, std::vector<float>*>> reads;
    out.pairs.reserve(halves.size());
    for (const auto& [base, h] : halves) {
        if (!h.a || !h.b) refuse(file + ": " + shown(base) + " has " + (h.a ? "lora_a but no lora_b" : "lora_b but no lora_a"));
        if (base == "token_embd.weight")
            refuse("this adapter changes token embeddings (token_embd.weight): merge it into the model, then convert the model");
        int layer = -1;
        std::string rest = base;
        if (base.rfind("blk.", 0) == 0) {
            size_t p = 4;
            while (p < base.size() && base[p] >= '0' && base[p] <= '9') ++p;
            if (p == 4 || p > 9 || p >= base.size() || base[p] != '.') refuse(file + ": " + shown(base) + " has no layer number Lapilli reads");
            layer = std::stoi(base.substr(4, p - 4));
            rest = base.substr(p + 1);
        }
        std::string name = rest.size() > 7 && rest.compare(rest.size() - 7, 7, ".weight") == 0 ? rest.substr(0, rest.size() - 7) : rest;
        if (name.find("_exps") != std::string::npos) {
            out.asides.push_back({Aside::Kind::Experts, name, layer});
            continue;
        }
        Pair p;
        p.layer = layer;
        p.from = base;
        p.drafter = name.rfind("nextn.", 0) == 0;   // llama.cpp's next-n (MTP) layer
        if (const auto r = fam.rename.find(name); r != fam.rename.end()) name = r->second;
        const std::string blk = layer >= 0 ? "blk." + std::to_string(layer) + "." : "";
        p.target = blk + name + ".weight";
        if (const auto f = fam.fused.find(name); f != fam.fused.end())
            for (const auto& part : f->second) p.split.push_back(blk + part + ".weight");
        const TensorInfo& A = *h.a;
        const TensorInfo& B = *h.b;
        if (A.shape.size() != 2 || B.shape.size() != 2) refuse(file + ": " + shown(base) + " is not two matrices (lora_a, lora_b)");
        if (A.shape[1] != B.shape[0])
            refuse(file + ": " + shown(base) + ": lora_a has rank " + std::to_string(A.shape[1]) + " and lora_b " + std::to_string(B.shape[0]));
        const uint64_t rank = A.shape[1];   // not 0, nor any other size: the layout's check refused a tensor without values
        if (rank > (uint64_t) kMaxRank)
            refuse("rank " + std::to_string(rank) + " at " + shown(p.target) + ", the most is " + std::to_string(kMaxRank));
        for (const TensorInfo* t : {&A, &B})
            if (t->type != 0 && t->type != 1 && t->type != 30 && t->type != 8)
                refuse(file + ": " + shown(t->name) + " is stored as " + t->type_name() +
                       "; an adapter is read in F32, F16, BF16 or Q8_0");
        p.rank = (int) rank;
        p.k = (int64_t) A.shape[0];
        p.n = (int64_t) B.shape[1];
        p.scale = alpha != 0.0f ? alpha / (float) rank : 1.0f;
        out.pairs.push_back(std::move(p));
        Pair& q = out.pairs.back();
        q.a.resize((size_t) (rank * A.shape[0]));
        q.b.resize((size_t) (rank * B.shape[1]));
        reads.push_back({&A, &q.a});
        reads.push_back({&B, &q.b});
    }

    // the values, in the file's order, fingerprinted after the header
    std::vector<uint8_t> buf;
    {
        auto m = platform::MappedFile::open_ro(path, nullptr, platform::MapOptions{0, g.data_start(), false});
        if (!m) refuse(file + " cannot be read");
        copy_view(m->data(), g.data_start(), buf, file);
        out.fingerprint = fnv1a(buf.data(), buf.size());
    }
    std::sort(reads.begin(), reads.end(), [](const auto& x, const auto& y) { return x.first->offset < y.first->offset; });
    for (const auto& [t, dst] : reads) {
        const uint64_t n = tensor_payload_bytes(*t);
        copy_view(g.tensor_data(*t), n, buf, file);
        out.fingerprint = fnv1a(buf.data(), n, out.fingerprint);
        decode(buf.data(), (int) t->type, dst->size(), dst->data(), file + ": " + shown(t->name));
    }
    std::stable_sort(out.pairs.begin(), out.pairs.end(), [](const Pair& x, const Pair& y) { return x.layer < y.layer; });
}

}  // namespace basalt::lora::detail
