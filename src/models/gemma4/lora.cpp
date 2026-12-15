// src/models/gemma4/lora.cpp - (Lapilli) Gemma 4's adapters: the attention's output of each layer (lora.hpp).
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

Gemma4Lora::~Gemma4Lora() {
    for (Placed& p : at_) release(p);
}

void Gemma4Lora::release(Placed& p) {
    for (void* b : p.bufs) cudaFree(b);
    p = Placed{};
}

void Gemma4Lora::sites(const Geometry& g, basalt::lora::Model& out) {
    out.family = "gemma4";
    out.layers = g.n_layers;
    for (int l = 0; l < g.n_layers; ++l) {
        const LayerShape s = g.shape(l);
        out.sites.push_back({"blk." + std::to_string(l) + ".attn_output.weight", (int64_t) s.n_head * s.hd, (int64_t) g.n_embd});
    }
}

bool Gemma4Lora::load(int n, const basalt::lora::Fitted& f, const Geometry& g, std::string& err) {
    if (n < 0 || n >= L::kAdapters || at_[(size_t) n].on) {
        err = "lora: adapter " + std::to_string(n) + " cannot be placed there";
        return false;
    }
    Placed p;
    p.layers.resize((size_t) g.n_layers);
    uint64_t want = 0;
    for (const basalt::lora::Table& t : f.tables) want += (uint64_t) ((t.rank + 7) / 8 * 8) * (uint64_t) (t.k + t.n) * 2;
    for (const basalt::lora::Table& t : f.tables) {
        const int l = t.site.rfind("blk.", 0) == 0 ? std::atoi(t.site.c_str() + 4) : -1;
        if (l < 0 || l >= g.n_layers || t.site != "blk." + std::to_string(l) + ".attn_output.weight" || t.row0 != 0 ||
            p.layers[(size_t) l].rank != 0) {
            release(p);
            err = "lora: gemma4 takes no table on " + t.site;
            return false;
        }
        basalt::lora::Packed pk;
        if (!basalt::lora::pack(t, 1.0, pk, err)) {   // the o product's output is the layer's own: nothing applied after it
            release(p);
            return false;
        }
        const int r8 = (t.rank + 7) / 8 * 8;
        std::vector<uint16_t> a((size_t) r8 * (size_t) t.k, 0), b((size_t) t.n * (size_t) r8, 0);   // zero rows of A, columns of B
        std::copy(pk.a.begin(), pk.a.end(), a.begin());
        for (int64_t i = 0; i < t.n; ++i)
            std::copy_n(pk.b.begin() + i * t.rank, t.rank, b.begin() + i * r8);
        Layer& ly = p.layers[(size_t) l];
        void* da = nullptr;
        void* db = nullptr;
        bool ok = cudaMalloc(&da, a.size() * 2) == cudaSuccess;
        if (ok) p.bufs.push_back(da);
        ok = ok && cudaMalloc(&db, b.size() * 2) == cudaSuccess;
        if (ok) p.bufs.push_back(db);
        ok = ok && cudaMemcpy(da, a.data(), a.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(db, b.data(), b.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            release(p);
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            const uint64_t mib = (want + (1u << 20) - 1) >> 20;
            err = "lora: the adapter needs " + std::to_string(mib) + " MiB on the card, " + std::to_string(free_b >> 20) +
                  " are free: start with --lora-vram-mib " + std::to_string(mib);
            return false;
        }
        ly.a = static_cast<uint16_t*>(da);
        ly.b = static_cast<uint16_t*>(db);
        ly.rank = r8;
        ly.unscale = pk.unscale;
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
            for (const Layer& ly : p.layers) r = std::max(r, ly.rank);
    return r;
}

uint8_t Gemma4Lora::mask(const L::Mix* mixes, int count) const {
    uint8_t m = 0;
    for (int i = 0; i < count; ++i)
        for (int s = 0; s < L::kMixed && mixes[i].who[s] >= 0; ++s)
            if (placed(mixes[i].who[s])) m = (uint8_t) (m | (1u << mixes[i].who[s]));
    return m;
}

void Gemma4Lora::apply_o(int l, uint8_t mask, L::X form, const void* x, int64_t ldx, int k, int rows, const LoraScratch& s, float* y,
                         int64_t ldy, int n, cudaStream_t st) const {
    L::Down d;
    L::Up u;
    for (int a = 0; a < L::kAdapters; ++a) {
        if (!((mask >> a) & 1u) || !at_[(size_t) a].on) continue;
        const Layer& ly = at_[(size_t) a].layers[(size_t) l];
        if (ly.rank == 0) continue;
        const int i = d.n++;
        d.id[i] = u.id[i] = a;
        d.a[i] = ly.a;
        d.rank[i] = ly.rank;
        u.out[0].b[i] = ly.b;
        u.out[0].rank[i] = ly.rank;
        u.out[0].r0[i] = 0;
        u.out[0].unscale[i] = ly.unscale;
    }
    if (d.n == 0) return;
    u.n = d.n;
    u.nout = 1;
    u.out[0].y = y;
    u.out[0].ldy = ldy;
    u.out[0].n = n;
    L::down(d, form, x, ldx, k, rows, s.mix, s.h, s.hr, st);
    L::up(u, rows, s.mix, s.h, s.hr, st);
}

}  // namespace basalt::models::gemma4
