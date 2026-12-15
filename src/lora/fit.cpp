// src/lora/fit.cpp - an adapter's pairs put on a model's matrices.
//
// A pair goes to the site of its name. A PEFT pair of the recurrence has its value heads put in the pack's order (the
// rule of tools/convert/model_sections.py, gdn_block_source); a pair fused in the file (llama.cpp's attn_qkv_gate,
// ssm_beta_alpha; the checkpoint's fused indexer projection) is split by rows, its A shared, and the ranks a part's B
// does not use (llama.cpp's fused pairs are block-diagonal) left out. Sizes are the model's; anything else is refused.
#include "basalt/lora/adapter.hpp"

#include "common.hpp"

#include <algorithm>
#include <map>
#include <set>

namespace basalt::lora {

namespace {

using detail::refuse;
using detail::shown;

/// For each of the pack's value heads, the checkpoint's: (j % k) * (v / k) + j / k.
std::vector<int> head_source(int v_heads, int k_heads) {
    std::vector<int> s((size_t) v_heads);
    for (int j = 0; j < v_heads; ++j) s[(size_t) j] = (j % k_heads) * (v_heads / k_heads) + j / k_heads;
    return s;
}

/// Rows [first, first + heads x width) of the row-major n x rank `b`, put in the pack's head order.
void reorder_rows(std::vector<float>& b, int rank, int64_t first, const std::vector<int>& src, int width) {
    const size_t row = (size_t) rank, span = src.size() * (size_t) width;
    const std::vector<float> old(b.begin() + (ptrdiff_t) (first * rank), b.begin() + (ptrdiff_t) ((first + (int64_t) span) * rank));
    for (size_t j = 0; j < src.size(); ++j)
        for (int d = 0; d < width; ++d)
            std::copy_n(old.begin() + (ptrdiff_t) (((size_t) src[j] * (size_t) width + (size_t) d) * row), row,
                        b.begin() + (ptrdiff_t) (((size_t) first + j * (size_t) width + (size_t) d) * row));
}

/// The columns of the row-major rank x k `a`, put in the pack's head order.
void reorder_cols(std::vector<float>& a, int rank, int64_t k, const std::vector<int>& src, int width) {
    std::vector<float> old(a);
    for (int r = 0; r < rank; ++r)
        for (size_t j = 0; j < src.size(); ++j)
            std::copy_n(old.begin() + (ptrdiff_t) ((size_t) r * (size_t) k + (size_t) src[j] * (size_t) width), width,
                        a.begin() + (ptrdiff_t) ((size_t) r * (size_t) k + j * (size_t) width));
}

/// A split part's table without the ranks its B does not use (all of them kept when it uses none).
void drop_unused_ranks(Table& t) {
    std::vector<int> keep;
    for (int j = 0; j < t.rank; ++j) {
        bool used = false;
        for (int64_t o = 0; o < t.n && !used; ++o) used = t.b[(size_t) (o * t.rank + j)] != 0.0f;
        if (used) keep.push_back(j);
    }
    if (keep.empty() || (int) keep.size() == t.rank) return;
    const int r = (int) keep.size();
    std::vector<float> a((size_t) r * (size_t) t.k), b((size_t) t.n * (size_t) r);
    for (int i = 0; i < r; ++i)
        std::copy_n(t.a.begin() + (ptrdiff_t) ((size_t) keep[(size_t) i] * (size_t) t.k), t.k, a.begin() + (ptrdiff_t) ((size_t) i * (size_t) t.k));
    for (int64_t o = 0; o < t.n; ++o)
        for (int i = 0; i < r; ++i) b[(size_t) (o * r + i)] = t.b[(size_t) (o * t.rank + keep[(size_t) i])];
    t.a = std::move(a);
    t.b = std::move(b);
    t.rank = r;
}

[[noreturn]] void absent(const std::string& name, int layer, const Model& m) {
    if (layer >= m.layers) refuse(name + " is not in this model (" + std::to_string(m.layers) + " layers)");
    refuse(name + " is not a matrix of this model that an adapter can change");
}

void check_k(const Pair& p, const Site& s) {
    if (p.k != s.k)
        refuse(s.name + " reads " + std::to_string(p.k) + " values, this model's matrix " + std::to_string(s.k));
}

std::vector<int> heads(const Model& m, const std::string& name) {
    if (m.gdn_v_heads <= 0 || m.gdn_k_heads <= 0 || m.gdn_v_heads % m.gdn_k_heads || m.gdn_v_dim <= 0 || m.gdn_k_dim <= 0)
        refuse(name + " needs the recurrence's head order, which this model does not give");
    return head_source(m.gdn_v_heads, m.gdn_k_heads);
}

}  // namespace

bool fit(const Adapter& ad, const Model& m, bool text_only, Fitted& out, std::string& err) {
    out = Fitted{};
    try {
        const std::string file = detail::base_name(ad.path);
        std::map<std::string, const Site*> sites;
        for (const Site& s : m.sites) sites[s.name] = &s;

        std::set<std::string> experts, vision;
        std::set<int> expert_layers;
        for (const Aside& x : ad.asides) {
            if (x.kind == Aside::Kind::Experts) { experts.insert(x.name); expert_layers.insert(x.layer); }
            else vision.insert(x.name);
        }
        if (!experts.empty()) {
            std::string list;
            for (const auto& e : experts) list += (list.empty() ? "" : ", ") + shown(e);
            refuse("this adapter changes the routed experts (" + list + ", " + std::to_string(expert_layers.size()) +
                   (expert_layers.size() == 1 ? " layer" : " layers") + "): not supported on this model yet");
        }
        if (!vision.empty()) {
            if (!text_only)
                refuse("this adapter also changes the vision tower (" + shown(*vision.begin()) +
                       "): start with --lora-text-only to apply its text part alone");
            out.notes.push_back("lora: " + file + ": the vision tower's " + std::to_string(vision.size()) +
                                " matrices are left out (--lora-text-only)");
        }

        size_t drafter_left = 0;
        for (const Pair& p : ad.pairs) {
            const bool split = !p.split.empty();
            if (p.drafter && (split || !sites.count(p.target))) { ++drafter_left; continue; }
            if (split) {
                int64_t rows = 0;
                std::string list;
                for (const auto& part : p.split) {
                    const auto it = sites.find(part);
                    if (it == sites.end()) absent(part, p.layer, m);
                    rows += it->second->n;
                    list += (list.empty() ? "" : " + ") + part;
                }
                if (rows != p.n)
                    refuse(shown(p.from) + " writes " + std::to_string(p.n) + " values, this model's " + list + " " + std::to_string(rows));
                int64_t at = 0;
                for (const auto& part : p.split) {
                    const Site& s = *sites[part];
                    check_k(p, s);
                    Table t;
                    t.site = s.name;
                    t.row0 = 0;
                    t.n = s.n;
                    t.k = s.k;
                    t.rank = p.rank;
                    t.scale = p.scale;
                    t.a = p.a;
                    t.b.assign(p.b.begin() + (ptrdiff_t) (at * p.rank), p.b.begin() + (ptrdiff_t) ((at + s.n) * p.rank));
                    t.from = p.from;
                    drop_unused_ranks(t);
                    out.tables.push_back(std::move(t));
                    at += s.n;
                }
                continue;
            }
            const auto it = sites.find(p.target);
            if (it == sites.end()) absent(p.target, p.layer, m);
            const Site& s = *it->second;
            check_k(p, s);
            Table t;
            t.site = s.name;
            t.k = s.k;
            t.rank = p.rank;
            t.scale = p.scale;
            t.a = p.a;
            t.b = p.b;
            t.from = p.from;
            t.n = p.n;
            if (p.order == Order::PartQ || p.order == Order::PartK || p.order == Order::PartV) {
                const std::vector<int> src = heads(m, s.name);
                const int64_t q = (int64_t) m.gdn_k_heads * m.gdn_k_dim, v = (int64_t) m.gdn_v_heads * m.gdn_v_dim;
                if (s.n != 2 * q + v)
                    refuse(s.name + " is not the recurrence's q, k and v rows (" + std::to_string(s.n) + " values)");
                const int64_t want = p.order == Order::PartV ? v : q;
                t.row0 = p.order == Order::PartQ ? 0 : p.order == Order::PartK ? q : 2 * q;
                if (p.n != want)
                    refuse(shown(p.from) + " writes " + std::to_string(p.n) + " values, this model's part of " + s.name + " " +
                           std::to_string(want));
                if (p.order == Order::PartV) reorder_rows(t.b, t.rank, 0, src, m.gdn_v_dim);
            } else {
                if (p.n != s.n)
                    refuse(s.name + " writes " + std::to_string(p.n) + " values, this model's matrix " + std::to_string(s.n));
                if (p.order == Order::VRows) {
                    const std::vector<int> src = heads(m, s.name);
                    const int64_t first = 2 * (int64_t) m.gdn_k_heads * m.gdn_k_dim;
                    if (s.n != first + (int64_t) m.gdn_v_heads * m.gdn_v_dim)
                        refuse(s.name + " is not the recurrence's q, k and v rows (" + std::to_string(s.n) + " values)");
                    reorder_rows(t.b, t.rank, first, src, m.gdn_v_dim);
                } else if (p.order == Order::ZRows || p.order == Order::Heads) {
                    const std::vector<int> src = heads(m, s.name);
                    const int width = p.order == Order::ZRows ? m.gdn_v_dim : 1;
                    if (s.n != (int64_t) m.gdn_v_heads * width)
                        refuse(s.name + " does not hold a row block per value head (" + std::to_string(s.n) + " values)");
                    reorder_rows(t.b, t.rank, 0, src, width);
                } else if (p.order == Order::VCols) {
                    const std::vector<int> src = heads(m, s.name);
                    if (s.k != (int64_t) m.gdn_v_heads * m.gdn_v_dim)
                        refuse(s.name + " does not read a column block per value head (" + std::to_string(s.k) + " values)");
                    reorder_cols(t.a, t.rank, t.k, src, m.gdn_v_dim);
                }
            }
            out.tables.push_back(std::move(t));
        }
        if (drafter_left)
            out.notes.push_back("lora: " + file + ": the drafter's " + std::to_string(drafter_left) +
                                " matrices are left out: they change how often drafts are kept, not the answer");

        std::sort(out.tables.begin(), out.tables.end(),
                  [](const Table& x, const Table& y) { return x.site != y.site ? x.site < y.site : x.row0 < y.row0; });
        for (size_t i = 1; i < out.tables.size(); ++i) {
            const Table& a = out.tables[i - 1];
            const Table& b = out.tables[i];
            if (a.site == b.site && a.row0 + a.n > b.row0)
                refuse(b.site + " is changed twice by this adapter (" + shown(a.from) + ", " + shown(b.from) + ")");
        }
        if (out.tables.empty()) refuse(file + " changes no matrix of this model");
        return true;
    } catch (const detail::Refusal& r) {
        err = r.what();
    } catch (const std::exception& e) {
        err = "lora: " + shown(e.what());
    }
    out = Fitted{};
    return false;
}

}  // namespace basalt::lora
