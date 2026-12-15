// src/models/gemma4/lora.cpp - (Lapilli) Gemma 4's adapters: every matrix of a layer but the routed experts (lora.hpp).
#include "lora.hpp"

#include "basalt/lora/adapter.hpp"
#include "basalt/lora/pack.hpp"
#include "models/gemma4/pack.hpp"

#include <algorithm>
#include <cstdlib>

namespace basalt::models::gemma4 {

namespace L = basalt::kernels::lora;

LoraScratch::~LoraScratch() {
    if (mix) cudaFree(mix);
    if (mix_h) cudaFreeHost(mix_h);
    if (h) cudaFree(h);
}

bool LoraScratch::ready(int rows_needed, int hr_needed, std::string& err) {
    if (rows_needed <= rows && hr_needed <= hr && mix != nullptr) return true;
    const int R = std::max(rows, rows_needed), H = std::max(hr, hr_needed);
    if (mix) cudaFree(mix);
    if (mix_h) cudaFreeHost(mix_h);
    if (h) cudaFree(h);
    mix = nullptr, mix_h = nullptr, h = nullptr, rows = 0, hr = 0;
    if (cudaMalloc((void**) &mix, (size_t) R * sizeof(L::Mix)) != cudaSuccess ||
        cudaMallocHost((void**) &mix_h, (size_t) R * sizeof(L::Mix)) != cudaSuccess ||
        cudaMalloc((void**) &h, (size_t) R * L::kMixed * (size_t) std::max(H, 8) * sizeof(float)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "lora: the card has no room for the adapters' scratch";
        return false;
    }
    rows = R;
    hr = std::max(H, 8);
    return true;
}

namespace {

// A site's matrix after blk.N.: its group and its place among the group's outputs.
struct SiteOf {
    const char* name;
    LoraGroup group;
    int out;
};
constexpr SiteOf kSites[] = {{"attn_q", LoraGroup::Qkv, 0},     {"attn_k", LoraGroup::Qkv, 1},       {"attn_v", LoraGroup::Qkv, 2},
                             {"attn_output", LoraGroup::O, 0},  {"ffn_gate", LoraGroup::GateUp, 0}, {"ffn_up", LoraGroup::GateUp, 1},
                             {"ffn_down", LoraGroup::Down, 0}};

uint64_t round256(uint64_t b) { return (b + 255) / 256 * 256; }

}  // namespace

Gemma4Lora::~Gemma4Lora() {
    for (Placed& p : at_) release(p);
}

void Gemma4Lora::release(Placed& p) {
    if (p.buf) cudaFree(p.buf);
    p = Placed{};
}

void Gemma4Lora::sites(const Geometry& g, basalt::lora::Model& out) {
    out.family = "gemma4";
    out.layers = g.n_layers;
    const int64_t E = g.n_embd, F = g.n_ff;
    for (int l = 0; l < g.n_layers; ++l) {
        const LayerShape s = g.shape(l);
        const int64_t qd = (int64_t) s.n_head * s.hd, kd = (int64_t) s.n_kv * s.hd;
        const std::string b = "blk." + std::to_string(l) + ".";
        out.sites.push_back({b + "attn_q.weight", E, qd});
        out.sites.push_back({b + "attn_k.weight", E, kd});
        if (!s.one) out.sites.push_back({b + "attn_v.weight", E, kd});   // values that are the keys: the k pair changes both
        out.sites.push_back({b + "attn_output.weight", qd, E});
        out.sites.push_back({b + "ffn_gate.weight", E, F});
        out.sites.push_back({b + "ffn_up.weight", E, F});
        out.sites.push_back({b + "ffn_down.weight", F, E});
    }
}

bool Gemma4Lora::load(int n, const basalt::lora::Fitted& f, const Geometry& g, std::string& err) {
    if (n < 0 || n >= L::kAdapters || at_[(size_t) n].on) {
        err = "lora: adapter " + std::to_string(n) + " cannot be placed there";
        return false;
    }
    // each table to its layer, group and output, packed in FP16
    struct Part {
        const basalt::lora::Table* t = nullptr;
        basalt::lora::Packed pk;
    };
    std::vector<std::array<std::array<Part, 3>, kLoraGroups>> parts((size_t) g.n_layers);
    for (const basalt::lora::Table& t : f.tables) {
        const int l = t.site.rfind("blk.", 0) == 0 ? std::atoi(t.site.c_str() + 4) : -1;
        const SiteOf* s = nullptr;
        for (const SiteOf& c : kSites)
            if (l >= 0 && l < g.n_layers && t.site == "blk." + std::to_string(l) + "." + c.name + ".weight") s = &c;
        if (s == nullptr || t.row0 != 0 || (s->group == LoraGroup::Qkv && s->out == 2 && g.shape(l).one) ||
            parts[(size_t) l][(size_t) s->group][(size_t) s->out].t != nullptr) {
            err = "lora: gemma4 takes no table on " + t.site;
            return false;
        }
        if (t.k % 8 != 0 || t.rank < 1) {   // the kernels read inputs eight at a time (kernels/lora.hpp)
            err = "lora: " + t.site + " reads " + std::to_string(t.k) + " values, which the LoRA kernels cannot take (a multiple of 8)";
            return false;
        }
        Part& p = parts[(size_t) l][(size_t) s->group][(size_t) s->out];
        p.t = &t;
        // each product's output is the layer's own (its scales applied in the product): nothing comes after it
        if (!basalt::lora::pack(t, 1.0, p.pk, err)) return false;
    }
    // one allocation: a layer's group's A stacked (rows padded to 8), then each output's B (columns padded to 8)
    uint64_t total = 0;
    for (const auto& layer : parts)
        for (const auto& group : layer) {
            uint64_t stack = 0, k = 0;
            for (const Part& p : group)
                if (p.t) {
                    stack += (uint64_t) (p.t->rank + 7) / 8 * 8;
                    k = (uint64_t) p.t->k;
                    total += round256(2 * (uint64_t) p.t->n * ((uint64_t) (p.t->rank + 7) / 8 * 8));
                }
            total += round256(2 * stack * k);
        }
    if (total == 0) {
        err = "lora: the adapter changes no matrix of this model";
        return false;
    }
    std::vector<uint8_t> image((size_t) total, 0);
    void* buf = nullptr;
    if (cudaMalloc(&buf, (size_t) total) != cudaSuccess) {
        (void) cudaGetLastError();
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const uint64_t mib = (total + (1u << 20) - 1) >> 20;   // the room kept is counted by the server, beside the others
        err = "lora: the adapter needs " + std::to_string(mib) + " MiB on the card, " + std::to_string(free_b >> 20) +
              " are free: start with a larger --lora-vram-mib";
        return false;
    }
    Placed p;
    p.buf = buf;
    p.layers.resize((size_t) g.n_layers);
    uint64_t at = 0;
    for (int l = 0; l < g.n_layers; ++l)
        for (int gi = 0; gi < kLoraGroups; ++gi) {
            const auto& group = parts[(size_t) l][(size_t) gi];
            Group& G = p.layers[(size_t) l].g[gi];
            int stack = 0;
            int64_t k = 0;
            for (const Part& q : group)
                if (q.t) stack += (q.t->rank + 7) / 8 * 8, k = q.t->k;
            if (stack == 0) continue;
            G.a = reinterpret_cast<const uint16_t*>(static_cast<uint8_t*>(buf) + at);
            G.rank = stack;
            int r0 = 0;
            for (int o = 0; o < 3; ++o) {   // A's rows of each output in order, its padding rows left at zero
                const Part& q = group[(size_t) o];
                if (!q.t) continue;
                std::copy(q.pk.a.begin(), q.pk.a.end(), reinterpret_cast<uint16_t*>(image.data() + at) + (size_t) r0 * (size_t) k);
                G.out[o].r0 = r0;
                G.out[o].rank = (q.t->rank + 7) / 8 * 8;
                G.out[o].unscale = q.pk.unscale;
                r0 += G.out[o].rank;
            }
            at += round256(2 * (uint64_t) stack * (uint64_t) k);
            for (int o = 0; o < 3; ++o) {   // each output's B, its rows padded with zero columns to the padded rank
                const Part& q = group[(size_t) o];
                if (!q.t) continue;
                const int r8 = G.out[o].rank;
                uint16_t* b = reinterpret_cast<uint16_t*>(image.data() + at);
                for (int64_t i = 0; i < q.t->n; ++i)
                    std::copy_n(q.pk.b.begin() + i * q.t->rank, q.t->rank, b + i * r8);
                G.out[o].b = reinterpret_cast<const uint16_t*>(static_cast<uint8_t*>(buf) + at);
                at += round256(2 * (uint64_t) q.t->n * (uint64_t) r8);
            }
        }
    if (cudaMemcpy(buf, image.data(), image.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        release(p);
        err = "lora: the adapter's tables did not reach the card";
        return false;
    }
    p.on = true;
    at_[(size_t) n] = std::move(p);
    ++gen_;
    any_ = true;
    return true;
}

bool Gemma4Lora::drop(int n, std::string& err) {
    if (!placed(n)) {
        err = "lora: no adapter " + std::to_string(n);
        return false;
    }
    cudaDeviceSynchronize();   // between requests: whatever read its tables is done
    release(at_[(size_t) n]);
    ++gen_;
    any_ = std::any_of(at_.begin(), at_.end(), [](const Placed& p) { return p.on; });
    return true;
}

int Gemma4Lora::hr() const {
    int r = 0;
    for (const Placed& p : at_)
        if (p.on)
            for (const Layer& ly : p.layers)
                for (const Group& G : ly.g) r = std::max(r, G.rank);
    return r;
}

uint8_t Gemma4Lora::mask(const L::Mix* mixes, int count) const {
    uint8_t m = 0;
    for (int i = 0; i < count; ++i)
        for (int s = 0; s < L::kMixed && mixes[i].who[s] >= 0; ++s)
            if (placed(mixes[i].who[s])) m = (uint8_t) (m | (1u << mixes[i].who[s]));
    return m;
}

void Gemma4Lora::apply(int l, LoraGroup grp, uint8_t mask, L::X form, const void* x, int64_t ldx, int k, int rows, const LoraScratch& s,
                       const LoraOut* outs, int nout, cudaStream_t st) const {
    L::Down d;
    L::Up u;
    for (int a = 0; a < L::kAdapters; ++a) {
        if (!((mask >> a) & 1u) || !at_[(size_t) a].on) continue;
        const Group& G = at_[(size_t) a].layers[(size_t) l].g[(int) grp];
        if (G.rank == 0) continue;
        const int i = d.n++;
        d.id[i] = u.id[i] = a;
        d.a[i] = G.a;
        d.rank[i] = G.rank;
        for (int o = 0; o < nout; ++o) {
            u.out[o].b[i] = G.out[o].b;
            u.out[o].rank[i] = G.out[o].rank;
            u.out[o].r0[i] = G.out[o].r0;
            u.out[o].unscale[i] = G.out[o].unscale;
        }
    }
    if (d.n == 0) return;
    u.n = d.n;
    u.nout = nout;
    for (int o = 0; o < nout; ++o) {
        u.out[o].y = outs[o].y;
        u.out[o].ldy = outs[o].ldy;
        u.out[o].n = outs[o].n;
    }
    L::down(d, form, x, ldx, k, rows, s.mix, s.h, s.hr, st);
    L::up(u, rows, s.mix, s.h, s.hr, st);
}

}  // namespace basalt::models::gemma4
