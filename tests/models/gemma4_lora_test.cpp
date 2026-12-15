// tests/models/gemma4_lora_test.cpp - (Lapilli) Gemma 4's adapters (src/models/gemma4/lora.hpp): tables placed from an
// adapter's FP32 pairs, the attention's output of a window and of a prompt chunk changed as FP64 says, the rows the adapters
// leave alone untouched, what cannot be placed refused. GPU, synthetic, no model.
//
//     gemma4_lora_test
//
// Two layers of a Gemma 4 26B's shapes (a window layer's 4,096 inputs, a full layer's 8,192; 2,816 outputs) and three
// adapters: 0 changes both layers (rank 12, padded to 16), 3 only the full one (rank 8), 5 is 0 with B doubled. Checked:
//   - each row of a window (BF16 inputs, as the decode windows give them) against FP64 from the adapter's own FP32 pairs at
//     the row's forces: every value within FP16's rounding of A and B and FP32's sums (relative to the sum of magnitudes),
//     and what the adapters add within 1% of FP64's (in norm); a prompt chunk's (FP32 inputs of the same values): the same
//     bits;
//   - each row alone: the same bits as in the window (rule "C");
//   - a row without adapters, and a layer none of a row's adapters changes: the row's bits untouched (a write of zero would
//     turn its -0 into +0);
//   - adapter 5 at force 1 and adapter 0 at force 2 on the same input: the same bits;
//   - adapter 0 dropped: the generation moves and the mask leaves it out; a place taken, a table on another matrix and a
//     drop of an empty place: refused.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/lora/adapter.hpp"
#include "models/gemma4/lora.hpp"
#include "models/gemma4/pack.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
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

basalt::lora::Table pair(int layer, int k, int n, int rank, float scale, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-0.05f, 0.05f);
    basalt::lora::Table t;
    t.site = "blk." + std::to_string(layer) + ".attn_output.weight";
    t.n = n, t.k = k, t.rank = rank, t.scale = scale;
    t.a.resize((size_t) rank * k);
    t.b.resize((size_t) n * rank);
    for (float& v : t.a) v = u(rng);
    for (float& v : t.b) v = u(rng);
    t.from = t.site;
    return t;
}

L::Mix mix_of(std::initializer_list<std::pair<int, float>> m) {
    L::Mix x;
    for (int s = 0; s < L::kMixed; ++s) x.who[s] = -1, x.scale[s] = 0.0f;
    int s = 0;
    for (const auto& [who, force] : m) x.who[s] = (int8_t) who, x.scale[s++] = force;
    return x;
}

}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        std::printf("SKIP no CUDA device\n");
        return 77;
    }
    G::Geometry g;
    g.n_layers = 2, g.n_embd = 2816, g.n_head = 16, g.hd_swa = 256, g.hd_full = 512, g.n_kv_swa = 8, g.n_kv_full = 2;
    g.swa = {true, false};
    const int E = g.n_embd, K[2] = {g.n_head * g.hd_swa, g.n_head * g.hd_full}, KMAX = K[1];

    basalt::lora::Model sites;
    G::Gemma4Lora::sites(g, sites);
    check(sites.family == "gemma4" && sites.layers == 2 && sites.sites.size() == 2 && sites.sites[0].k == K[0] &&
              sites.sites[1].k == K[1] && sites.sites[1].n == E,
          "the sites: the attention's output of each layer");

    std::mt19937 rng(20261215);
    basalt::lora::Fitted f0, f3, f5;
    f0.tables = {pair(0, K[0], E, 12, 16.0f / 12, rng), pair(1, K[1], E, 12, 16.0f / 12, rng)};
    f3.tables = {pair(1, K[1], E, 8, 2.0f, rng)};
    f5 = f0;
    for (basalt::lora::Table& t : f5.tables)
        for (float& v : t.b) v *= 2.0f;

    G::Gemma4Lora lora;
    std::string err;
    check(!lora.any() && lora.hr() == 0, "nothing placed at first");
    check(lora.load(0, f0, g, err), "adapter 0 placed: " + err);
    check(lora.load(3, f3, g, err), "adapter 3 placed: " + err);
    check(lora.load(5, f5, g, err), "adapter 5 placed: " + err);
    check(lora.any() && lora.hr() == 16, "h as wide as the widest padded rank (16)");
    const uint64_t gen = lora.generation();

    // the rows: their mixes, inputs (BF16 values) and outputs (rows without adapters at -0)
    const std::vector<L::Mix> mixes = {mix_of({}), mix_of({{0, 1.0f}}), mix_of({{3, 0.5f}}), mix_of({{0, -2.0f}, {3, 1.0f}}),
                                       mix_of({{0, 0.25f}}), mix_of({{5, 1.0f}}), mix_of({{0, 2.0f}}), mix_of({{0, 1.0f}, {3, -1.0f}, {5, 0.5f}}),
                                       mix_of({}), mix_of({{3, 2.0f}}), mix_of({{0, -0.5f}, {5, -0.25f}})};
    const int rows = (int) mixes.size();
    std::uniform_real_distribution<float> ux(-2.0f, 2.0f), uy(-1.0f, 1.0f);
    std::vector<uint16_t> x16((size_t) rows * KMAX);
    std::vector<float> x32((size_t) rows * KMAX), y0((size_t) rows * E);
    for (size_t i = 0; i < x16.size(); ++i) {
        x16[i] = basalt::kernels::bf16_from_f32(ux(rng));
        x32[i] = basalt::kernels::f32_from_bf16(x16[i]);
    }
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < E; ++i) y0[(size_t) t * E + i] = mixes[(size_t) t].who[0] < 0 ? -0.0f : uy(rng);
    // rows 5 and 6 read the same input from the same output: adapter 5 at 1, adapter 0 at 2
    std::copy_n(x16.begin() + 6 * KMAX, KMAX, x16.begin() + 5 * KMAX);
    std::copy_n(x32.begin() + 6 * KMAX, KMAX, x32.begin() + 5 * KMAX);
    std::copy_n(y0.begin() + 6 * E, E, y0.begin() + 5 * E);

    G::LoraScratch s, one;
    check(s.ready(rows, lora.hr(), err) && one.ready(1, lora.hr(), err), "the scratch: " + err);
    cudaMemcpy(s.mix, mixes.data(), mixes.size() * sizeof(L::Mix), cudaMemcpyHostToDevice);
    const uint8_t mask = lora.mask(mixes.data(), rows);
    check(mask == ((1u << 0) | (1u << 3) | (1u << 5)), "the window's mask: adapters 0, 3 and 5");

    void* dx16 = nullptr;
    void* dx32 = nullptr;
    float* dy = nullptr;
    cudaMalloc(&dx16, x16.size() * 2);
    cudaMalloc(&dx32, x32.size() * 4);
    cudaMalloc((void**) &dy, y0.size() * 4);
    cudaMemcpy(dx16, x16.data(), x16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dx32, x32.data(), x32.size() * 4, cudaMemcpyHostToDevice);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    const basalt::lora::Fitted* fitted[8] = {&f0, nullptr, nullptr, &f3, nullptr, &f5, nullptr, nullptr};
    for (int l = 0; l < 2; ++l) {
        const int k = K[l];
        std::vector<float> win((size_t) rows * E), chunk((size_t) rows * E), alone((size_t) rows * E);
        cudaMemcpy(dy, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice);
        lora.apply_o(l, mask, L::X::BF16, dx16, KMAX, k, rows, s, dy, E, E, st);
        cudaMemcpy(win.data(), dy, win.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(dy, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice);
        lora.apply_o(l, mask, L::X::F32, dx32, KMAX, k, rows, s, dy, E, E, st);
        cudaMemcpy(chunk.data(), dy, chunk.size() * 4, cudaMemcpyDeviceToHost);
        for (int t = 0; t < rows; ++t) {   // each row alone, at the start of its own window
            cudaMemcpy(one.mix, &mixes[(size_t) t], sizeof(L::Mix), cudaMemcpyHostToDevice);
            cudaMemcpy(dy, y0.data() + (size_t) t * E, (size_t) E * 4, cudaMemcpyHostToDevice);
            lora.apply_o(l, lora.mask(&mixes[(size_t) t], 1), L::X::BF16, static_cast<uint16_t*>(dx16) + (size_t) t * KMAX, KMAX, k, 1, one, dy, E, E, st);
            cudaMemcpy(alone.data() + (size_t) t * E, dy, (size_t) E * 4, cudaMemcpyDeviceToHost);
        }
        cudaStreamSynchronize(st);
        long same_forms = 0, same_alone = 0, untouched = 0, near = 0, worst_row = -1;
        double worst = 0;
        for (int t = 0; t < rows; ++t) {
            const L::Mix& m = mixes[(size_t) t];
            bool changes = false;   // does one of the row's adapters change layer l?
            for (int sl = 0; sl < L::kMixed && m.who[sl] >= 0; ++sl)
                for (const basalt::lora::Table& tb : fitted[m.who[sl]]->tables)
                    changes = changes || tb.site == "blk." + std::to_string(l) + ".attn_output.weight";
            std::vector<double> want((size_t) E), bound((size_t) E, 0.0);
            for (int i = 0; i < E; ++i) want[(size_t) i] = y0[(size_t) t * E + i];
            for (int sl = 0; sl < L::kMixed && m.who[sl] >= 0; ++sl)
                for (const basalt::lora::Table& tb : fitted[m.who[sl]]->tables) {
                    if (tb.site != "blk." + std::to_string(l) + ".attn_output.weight") continue;
                    std::vector<double> ax((size_t) tb.rank), aabs((size_t) tb.rank);
                    for (int j = 0; j < tb.rank; ++j)
                        for (int q = 0; q < k; ++q) {
                            const double p = (double) tb.a[(size_t) j * k + q] * x32[(size_t) t * KMAX + q];
                            ax[(size_t) j] += p;
                            aabs[(size_t) j] += std::fabs(p);
                        }
                    for (int i = 0; i < E; ++i)
                        for (int j = 0; j < tb.rank; ++j) {
                            const double bj = (double) tb.b[(size_t) i * tb.rank + j] * tb.scale * m.scale[sl];
                            want[(size_t) i] += bj * ax[(size_t) j];
                            bound[(size_t) i] += std::fabs(bj) * aabs[(size_t) j];
                        }
                }
            bool row_forms = true, row_alone = true, row_same = true, row_near = true;
            double d2 = 0, w2 = 0;   // what the adapters add: its distance to FP64's, and FP64's size
            for (int i = 0; i < E; ++i) {
                const size_t at = (size_t) t * E + i;
                row_forms = row_forms && bits(win[at]) == bits(chunk[at]);
                row_alone = row_alone && bits(win[at]) == bits(alone[at]);
                row_same = row_same && bits(win[at]) == bits(y0[at]);
                const double e = std::fabs((double) win[at] - want[(size_t) i]);
                const double b = 2e-3 * bound[(size_t) i] + 1e-6 * std::fabs(want[(size_t) i]) + 1e-30;
                const double added = (double) win[at] - y0[at], added_want = want[(size_t) i] - y0[at];
                d2 += (added - added_want) * (added - added_want);
                w2 += added_want * added_want;
                if (e > b) row_near = false;
                if (bound[(size_t) i] > 0 && e / b > worst) worst = e / b, worst_row = t;
            }
            same_forms += row_forms, same_alone += row_alone;
            if (changes && !(d2 <= 1e-4 * w2)) {
                row_near = false;
                std::printf("layer %d, row %d: what the adapters add is %.4f off FP64's, in norm\n", l, t, std::sqrt(d2 / (w2 + 1e-300)));
            }
            if (!changes) {
                untouched += row_same;
                check(row_same, "layer " + std::to_string(l) + ", row " + std::to_string(t) + ": no adapter of its changes the layer, yet its bits moved");
            } else {
                near += row_near;
                check(row_near, "layer " + std::to_string(l) + ", row " + std::to_string(t) + ": off FP64 beyond FP16's rounding");
                check(!row_same, "layer " + std::to_string(l) + ", row " + std::to_string(t) + ": its adapters changed nothing");
            }
            check(row_forms, "layer " + std::to_string(l) + ", row " + std::to_string(t) + ": a chunk's FP32 inputs and a window's BF16 ones of the same values differ");
            check(row_alone, "layer " + std::to_string(l) + ", row " + std::to_string(t) + ": alone it differs from its window");
        }
        bool twice = true;
        for (int i = 0; i < E; ++i) twice = twice && bits(win[(size_t) 5 * E + i]) == bits(win[(size_t) 6 * E + i]);
        check(twice, "layer " + std::to_string(l) + ": adapter 5 at 1 and adapter 0 at 2 differ");
        std::printf("layer %d (%d inputs): %d rows, %ld near FP64 (worst %.3f of the bound, row %ld), %ld untouched, %ld as alone, %ld "
                    "as a chunk, 5 at 1 = 0 at 2: %s\n",
                    l, k, rows, near, worst, worst_row, untouched, same_alone, same_forms, twice ? "yes" : "no");
    }

    // placing and dropping
    basalt::lora::Fitted other;
    other.tables = {pair(0, K[0], E, 8, 1.0f, rng)};
    other.tables[0].site = "blk.0.attn_q.weight";
    check(!lora.load(3, f3, g, err) && err.find("cannot be placed") != std::string::npos, "a place taken refused: " + err);
    check(!lora.load(6, other, g, err) && err.find("blk.0.attn_q.weight") != std::string::npos, "a table on another matrix refused: " + err);
    check(!lora.placed(6) && lora.generation() == gen, "a refused adapter leaves nothing behind");
    check(lora.drop(0, err) && !lora.placed(0) && lora.generation() > gen, "adapter 0 dropped: " + err);
    check(lora.mask(&mixes[3], 1) == (1u << 3), "the mask leaves a dropped adapter out");
    check(!lora.drop(0, err) && err.find("no adapter 0") != std::string::npos, "a drop of an empty place refused: " + err);
    check(lora.drop(3, err) && lora.drop(5, err) && !lora.any() && lora.hr() == 0, "all dropped: nothing placed");

    cudaFree(dx16);
    cudaFree(dx32);
    cudaFree(dy);
    cudaStreamDestroy(st);
    std::printf(failures ? "gemma4_lora_test: %d failures\n" : "gemma4_lora_test: ok\n", failures);
    return failures ? 1 : 0;
}
