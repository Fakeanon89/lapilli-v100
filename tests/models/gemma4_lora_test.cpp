// tests/models/gemma4_lora_test.cpp - (Lapilli) Gemma 4's adapters (src/models/gemma4/lora.hpp): tables placed from an
// adapter's FP32 pairs on every matrix of a layer but the experts, each group's outputs changed as FP64 says, the rows and
// outputs the adapters leave alone untouched, what cannot be placed refused. GPU, synthetic, no model.
//
//     gemma4_lora_test
//
// Two layers of a Gemma 4 26B's shapes: a window layer (q 4,096, k and v 2,048) and a full one whose values are its keys
// (q 8,192, k 1,024, no v); 2,816 values a row, a dense MLP of 2,112 (rows 2,304 apart, as the pack pads them). Three
// adapters: 0 changes every matrix (ranks 4 to 12, padded to 8 or 16), 3 a few (k without q, gate without up, down), 5 is
// 0 with B doubled. For each layer and group (q k v, o, gate up, down), checked:
//   - each row of a window (BF16 inputs, as the decode windows give them) against FP64 from the adapters' own FP32 pairs at
//     the row's forces: every value within FP16's rounding of A and B and FP32's sums, and what they add within 1% in norm;
//     a prompt chunk's FP32 inputs of the same values: the same bits;
//   - each row alone: the same bits as in the window (rule "C");
//   - a row without adapters, and an output none of a row's adapters changes: its bits untouched (a write of zero would
//     turn a -0 into +0), and so are the columns past a row's values and the inputs past k (NaN there would spread);
//   - adapter 5 at force 1 and adapter 0 at force 2 on the same input: the same bits;
// and the places: the sites (no v where the values are the keys), a v there refused, a width the kernels cannot read
// refused, adapter 0 dropped (the generation moves, the mask leaves it out), a place taken, a drop of an empty place.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/lora/adapter.hpp"
#include "models/gemma4/lora.hpp"
#include "models/gemma4/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace L = basalt::kernels::lora;
namespace G = basalt::models::gemma4;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

basalt::lora::Table pair(const std::string& site, int64_t k, int64_t n, int rank, float scale, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-0.05f, 0.05f);
    basalt::lora::Table t;
    t.site = site;
    t.n = n, t.k = k, t.rank = rank, t.scale = scale;
    t.a.resize((size_t) rank * (size_t) k);
    t.b.resize((size_t) n * (size_t) rank);
    for (float& v : t.a) v = u(rng);
    for (float& v : t.b) v = u(rng);
    t.from = site;
    return t;
}

L::Mix mix_of(std::initializer_list<std::pair<int, float>> m) {
    L::Mix x;
    for (int s = 0; s < L::kMixed; ++s) x.who[s] = -1, x.scale[s] = 0.0f;
    int s = 0;
    for (const auto& [who, force] : m) x.who[s] = (int8_t) who, x.scale[s++] = force;
    return x;
}

const basalt::lora::Table* table_of(const basalt::lora::Fitted* f, const std::string& site) {
    if (f == nullptr) return nullptr;
    for (const basalt::lora::Table& t : f->tables)
        if (t.site == site) return &t;
    return nullptr;
}

std::string layer_site(int l, const char* name) { return "blk." + std::to_string(l) + "." + name + ".weight"; }

}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        std::printf("SKIP no CUDA device\n");
        return 77;
    }
    G::Geometry g;
    g.n_layers = 2, g.n_embd = 2816, g.n_head = 16, g.hd_swa = 256, g.hd_full = 512, g.n_kv_swa = 8, g.n_kv_full = 2, g.n_ff = 2112;
    g.k_eq_v = true;
    g.swa = {true, false};
    const int E = g.n_embd, NFF = g.n_ff, F = 2304;   // the MLP's rows as the pack pads them

    basalt::lora::Model sites;
    G::Gemma4Lora::sites(g, sites);
    {
        std::vector<std::string> names;
        for (const auto& s : sites.sites) names.push_back(s.name);
        const std::vector<std::string> want = {"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_output.weight",
                                               "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.1.attn_q.weight",
                                               "blk.1.attn_k.weight", "blk.1.attn_output.weight", "blk.1.ffn_gate.weight", "blk.1.ffn_up.weight",
                                               "blk.1.ffn_down.weight"};
        check(sites.family == "gemma4" && sites.layers == 2 && names == want, "the sites: every matrix but the experts, no v where the values are the keys");
        check(sites.sites[1].n == 2048 && sites.sites[8].n == 1024 && sites.sites[9].k == 8192 && sites.sites[6].k == NFF &&
                  sites.sites[4].n == NFF,
              "the sites' sizes");
    }

    std::mt19937 rng(20261215);
    // each site's shape: k inputs, n outputs
    auto shape = [&](const std::string& site, int64_t& k, int64_t& n) {
        for (const auto& s : sites.sites)
            if (s.name == site) k = s.k, n = s.n;
    };
    basalt::lora::Fitted f0, f3, f5;
    const int ranks0[] = {12, 8, 4, 12, 8, 6, 10};   // q, k, v, o, gate, up, down
    const char* names[] = {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"};
    for (int l = 0; l < 2; ++l)
        for (int i = 0; i < 7; ++i) {
            if (l == 1 && i == 2) continue;   // no v on the full layer
            int64_t k = 0, n = 0;
            shape(layer_site(l, names[i]), k, n);
            f0.tables.push_back(pair(layer_site(l, names[i]), k, n, ranks0[i], 16.0f / (float) ranks0[i], rng));
        }
    for (const auto& [l, i, r] : {std::tuple<int, int, int>{1, 1, 8}, {0, 4, 8}, {1, 6, 16}, {0, 3, 8}}) {   // k, gate, down, o
        int64_t k = 0, n = 0;
        shape(layer_site(l, names[i]), k, n);
        f3.tables.push_back(pair(layer_site(l, names[i]), k, n, r, 2.0f, rng));
    }
    f5 = f0;
    for (basalt::lora::Table& t : f5.tables)
        for (float& v : t.b) v *= 2.0f;

    G::Gemma4Lora lora;
    std::string err;
    check(!lora.any() && lora.hr() == 0, "nothing placed at first");
    check(lora.load(0, f0, g, err), "adapter 0 placed: " + err);
    check(lora.load(3, f3, g, err), "adapter 3 placed: " + err);
    check(lora.load(5, f5, g, err), "adapter 5 placed: " + err);
    check(lora.any() && lora.hr() == 16 + 8 + 8, "h as wide as the widest stack (q 16, k 8, v 8)");
    const uint64_t gen = lora.generation();

    const std::vector<L::Mix> mixes = {mix_of({}), mix_of({{0, 1.0f}}), mix_of({{3, 0.5f}}), mix_of({{0, -2.0f}, {3, 1.0f}}),
                                       mix_of({{0, 0.25f}}), mix_of({{5, 1.0f}}), mix_of({{0, 2.0f}}),
                                       mix_of({{0, 1.0f}, {3, -1.0f}, {5, 0.5f}}), mix_of({}), mix_of({{3, 2.0f}}),
                                       mix_of({{0, -0.5f}, {5, -0.25f}})};
    const int rows = (int) mixes.size();
    const basalt::lora::Fitted* fitted[8] = {&f0, nullptr, nullptr, &f3, nullptr, &f5, nullptr, nullptr};
    G::LoraScratch s, one;
    check(s.ready(rows, lora.hr(), err) && one.ready(1, lora.hr(), err), "the scratch: " + err);
    cudaMemcpy(s.mix, mixes.data(), mixes.size() * sizeof(L::Mix), cudaMemcpyHostToDevice);
    const uint8_t mask = lora.mask(mixes.data(), rows);
    check(mask == ((1u << 0) | (1u << 3) | (1u << 5)), "the window's mask: adapters 0, 3 and 5");
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    const float nan = std::numeric_limits<float>::quiet_NaN();

    struct GroupCase {
        G::LoraGroup grp;
        const char* what;
        std::vector<const char*> outs;
    };
    const GroupCase groups[] = {{G::LoraGroup::Qkv, "q k v", {"attn_q", "attn_k", "attn_v"}},
                                {G::LoraGroup::O, "o", {"attn_output"}},
                                {G::LoraGroup::GateUp, "gate up", {"ffn_gate", "ffn_up"}},
                                {G::LoraGroup::Down, "down", {"ffn_down"}}};
    for (int l = 0; l < 2; ++l)
        for (const GroupCase& gc : groups) {
            const std::string where = "layer " + std::to_string(l) + ", " + gc.what;
            std::vector<std::string> out_sites;
            for (const char* o : gc.outs)
                if (!(l == 1 && std::string(o) == "attn_v")) out_sites.push_back(layer_site(l, o));
            const int nout = (int) out_sites.size();
            int64_t k = 0, n0 = 0;
            shape(out_sites[0], k, n0);
            const int64_t ldx = gc.grp == G::LoraGroup::Down ? F : k;
            // inputs: BF16 values, NaN past k; outputs: random, -0 where nothing may change them, NaN past n
            std::vector<uint16_t> x16((size_t) rows * (size_t) ldx);
            std::vector<float> x32(x16.size());
            std::uniform_real_distribution<float> ux(-2.0f, 2.0f), uy(-1.0f, 1.0f);
            for (int t = 0; t < rows; ++t)
                for (int64_t q = 0; q < ldx; ++q) {
                    const size_t at = (size_t) t * (size_t) ldx + (size_t) q;
                    x16[at] = q < k ? basalt::kernels::bf16_from_f32(ux(rng)) : (uint16_t) 0x7FC0;
                    x32[at] = q < k ? basalt::kernels::f32_from_bf16(x16[at]) : nan;
                }
            std::copy_n(x16.begin() + 6 * ldx, ldx, x16.begin() + 5 * ldx);   // rows 5 and 6: one input, adapter 5 at 1, 0 at 2
            std::copy_n(x32.begin() + 6 * ldx, ldx, x32.begin() + 5 * ldx);
            struct OutBuf {
                int64_t n = 0, ldy = 0;
                std::vector<float> y0, win, chunk, alone;
                float* dev = nullptr;
            };
            std::vector<OutBuf> ob((size_t) nout);
            std::vector<std::vector<bool>> changes((size_t) nout, std::vector<bool>((size_t) rows, false));
            for (int o = 0; o < nout; ++o) {
                int64_t kk = 0;
                shape(out_sites[(size_t) o], kk, ob[(size_t) o].n);
                ob[(size_t) o].ldy = gc.grp == G::LoraGroup::GateUp ? F : ob[(size_t) o].n;
                for (int t = 0; t < rows; ++t)
                    for (int sl = 0; sl < L::kMixed && mixes[(size_t) t].who[sl] >= 0; ++sl)
                        if (table_of(fitted[mixes[(size_t) t].who[sl]], out_sites[(size_t) o])) changes[(size_t) o][(size_t) t] = true;
                auto& y0 = ob[(size_t) o].y0;
                y0.assign((size_t) rows * (size_t) ob[(size_t) o].ldy, nan);
                for (int t = 0; t < rows; ++t)
                    for (int64_t i = 0; i < ob[(size_t) o].n; ++i)
                        y0[(size_t) t * (size_t) ob[(size_t) o].ldy + (size_t) i] = changes[(size_t) o][(size_t) t] ? uy(rng) : -0.0f;
                std::copy_n(y0.begin() + 6 * ob[(size_t) o].ldy, ob[(size_t) o].ldy, y0.begin() + 5 * ob[(size_t) o].ldy);
                cudaMalloc((void**) &ob[(size_t) o].dev, y0.size() * 4);
            }
            void* dx16 = nullptr;
            void* dx32 = nullptr;
            cudaMalloc(&dx16, x16.size() * 2);
            cudaMalloc(&dx32, x32.size() * 4);
            cudaMemcpy(dx16, x16.data(), x16.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dx32, x32.data(), x32.size() * 4, cudaMemcpyHostToDevice);
            auto run = [&](L::X form, const void* x, int nrows, int row0, const G::LoraScratch& sc, std::vector<float> OutBuf::*into) {
                std::vector<G::LoraOut> outs((size_t) nout);
                for (int o = 0; o < nout; ++o) {
                    OutBuf& b = ob[(size_t) o];
                    const size_t off = (size_t) row0 * (size_t) b.ldy;
                    cudaMemcpy(b.dev, b.y0.data() + off, (size_t) nrows * (size_t) b.ldy * 4, cudaMemcpyHostToDevice);
                    outs[(size_t) o] = {b.dev, b.ldy, (int) b.n};
                }
                const size_t xoff = (size_t) row0 * (size_t) ldx * (form == L::X::F32 ? 4 : 2);
                lora.apply(l, gc.grp, lora.mask(mixes.data() + row0, nrows), form, static_cast<const uint8_t*>(x) + xoff, ldx, (int) k, nrows, sc,
                           outs.data(), nout, st);
                cudaStreamSynchronize(st);
                for (int o = 0; o < nout; ++o) {
                    OutBuf& b = ob[(size_t) o];
                    auto& dst = b.*into;
                    if (dst.empty()) dst.assign(b.y0.size(), 0.0f);
                    cudaMemcpy(dst.data() + (size_t) row0 * (size_t) b.ldy, b.dev, (size_t) nrows * (size_t) b.ldy * 4, cudaMemcpyDeviceToHost);
                }
            };
            run(L::X::BF16, dx16, rows, 0, s, &OutBuf::win);
            run(L::X::F32, dx32, rows, 0, s, &OutBuf::chunk);
            for (int t = 0; t < rows; ++t) {
                cudaMemcpy(one.mix, &mixes[(size_t) t], sizeof(L::Mix), cudaMemcpyHostToDevice);
                run(L::X::BF16, dx16, 1, t, one, &OutBuf::alone);
            }
            long near = 0, untouched = 0, same_alone = 0, same_chunk = 0, cells = 0;
            double worst = 0;
            for (int o = 0; o < nout; ++o) {
                const OutBuf& b = ob[(size_t) o];
                for (int t = 0; t < rows; ++t) {
                    const L::Mix& m = mixes[(size_t) t];
                    std::vector<double> want((size_t) b.n), bound((size_t) b.n, 0.0);
                    for (int64_t i = 0; i < b.n; ++i) want[(size_t) i] = b.y0[(size_t) t * (size_t) b.ldy + (size_t) i];
                    for (int sl = 0; sl < L::kMixed && m.who[sl] >= 0; ++sl) {
                        const basalt::lora::Table* tb = table_of(fitted[m.who[sl]], out_sites[(size_t) o]);
                        if (tb == nullptr) continue;
                        std::vector<double> ax((size_t) tb->rank, 0.0), aabs((size_t) tb->rank, 0.0);
                        for (int j = 0; j < tb->rank; ++j)
                            for (int64_t q = 0; q < k; ++q) {
                                const double p = (double) tb->a[(size_t) j * (size_t) k + (size_t) q] * x32[(size_t) t * (size_t) ldx + (size_t) q];
                                ax[(size_t) j] += p;
                                aabs[(size_t) j] += std::fabs(p);
                            }
                        for (int64_t i = 0; i < b.n; ++i)
                            for (int j = 0; j < tb->rank; ++j) {
                                const double bj = (double) tb->b[(size_t) i * (size_t) tb->rank + (size_t) j] * tb->scale * m.scale[sl];
                                want[(size_t) i] += bj * ax[(size_t) j];
                                bound[(size_t) i] += std::fabs(bj) * aabs[(size_t) j];
                            }
                    }
                    bool row_chunk = true, row_alone = true, row_same = true, row_near = true;
                    double d2 = 0, w2 = 0;
                    for (int64_t i = 0; i < b.ldy; ++i) {
                        const size_t at = (size_t) t * (size_t) b.ldy + (size_t) i;
                        row_chunk = row_chunk && bits(b.win[at]) == bits(b.chunk[at]);
                        row_alone = row_alone && bits(b.win[at]) == bits(b.alone[at]);
                        if (i >= b.n) {   // past the row's values: never written
                            check(bits(b.win[at]) == bits(b.y0[at]), where + ": a column past the values was written");
                            continue;
                        }
                        row_same = row_same && bits(b.win[at]) == bits(b.y0[at]);
                        const double e = std::fabs((double) b.win[at] - want[(size_t) i]);
                        const double lim = 2e-3 * bound[(size_t) i] + 1e-6 * std::fabs(want[(size_t) i]) + 1e-30;
                        if (!(e <= lim)) row_near = false;
                        if (bound[(size_t) i] > 0 && e / lim > worst) worst = e / lim;
                        const double added = (double) b.win[at] - b.y0[at], added_want = want[(size_t) i] - b.y0[at];
                        d2 += (added - added_want) * (added - added_want);
                        w2 += added_want * added_want;
                    }
                    ++cells;
                    same_chunk += row_chunk, same_alone += row_alone;
                    const std::string who = where + ", " + out_sites[(size_t) o] + ", row " + std::to_string(t);
                    if (!changes[(size_t) o][(size_t) t]) {
                        untouched += row_same;
                        check(row_same, who + ": no adapter of its changes this output, yet its bits moved");
                    } else {
                        if (!(d2 <= 1e-4 * w2)) row_near = false;
                        near += row_near;
                        check(row_near, who + ": off FP64 beyond FP16's rounding");
                        check(!row_same, who + ": its adapters changed nothing");
                    }
                    check(row_chunk, who + ": FP32 inputs and BF16 ones of the same values differ");
                    check(row_alone, who + ": alone it differs from its window");
                }
                bool twice = true;
                for (int64_t i = 0; i < b.ldy; ++i)
                    twice = twice && bits(b.win[(size_t) 5 * (size_t) b.ldy + (size_t) i]) == bits(b.win[(size_t) 6 * (size_t) b.ldy + (size_t) i]);
                check(twice, where + ", " + out_sites[(size_t) o] + ": adapter 5 at 1 and adapter 0 at 2 differ");
            }
            std::printf("%-15s %ld rows of outputs: %ld near FP64 (worst %.3f of the bound), %ld untouched, %ld as alone, %ld as a chunk\n",
                        where.c_str(), cells, near, worst, untouched, same_alone, same_chunk);
            for (OutBuf& b : ob) cudaFree(b.dev);
            cudaFree(dx16);
            cudaFree(dx32);
        }

    // what cannot be placed
    basalt::lora::Fitted v_on_keys, narrow;
    v_on_keys.tables = {pair("blk.1.attn_v.weight", E, 1024, 8, 1.0f, rng)};
    narrow.tables = {pair("blk.0.attn_q.weight", 2812, 4096, 8, 1.0f, rng)};
    check(!lora.load(3, f3, g, err) && err.find("cannot be placed") != std::string::npos, "a place taken refused: " + err);
    check(!lora.load(6, v_on_keys, g, err) && err.find("blk.1.attn_v.weight") != std::string::npos,
          "a v where the values are the keys refused: " + err);
    check(!lora.load(6, narrow, g, err) && err.find("multiple of 8") != std::string::npos, "a width the kernels cannot read refused: " + err);
    check(!lora.placed(6) && lora.generation() == gen, "a refused adapter leaves nothing behind");
    check(lora.drop(0, err) && !lora.placed(0) && lora.generation() > gen, "adapter 0 dropped: " + err);
    check(lora.mask(&mixes[3], 1) == (1u << 3), "the mask leaves a dropped adapter out");
    check(!lora.drop(0, err) && err.find("no adapter 0") != std::string::npos, "a drop of an empty place refused: " + err);
    check(lora.drop(3, err) && lora.drop(5, err) && !lora.any() && lora.hr() == 0, "all dropped: nothing placed");

    cudaStreamDestroy(st);
    std::printf(failures ? "gemma4_lora_test: %d failures\n" : "gemma4_lora_test: ok\n", failures);
    return failures ? 1 : 0;
}
