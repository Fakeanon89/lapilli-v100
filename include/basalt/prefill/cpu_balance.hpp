// include/basalt/prefill/cpu_balance.hpp - (Lapilli) which experts of a prompt layer the CPU computes, of those that lie in RAM.
//
// While a chunk is read, an expert no card holds costs either side something: the link carries its weights to the card whatever the
// rows it has, the CPU computes its rows where the weights are. The CPU takes the experts with the fewest rows, as many as it
// computes while the link carries the others: both then end at about the same moment. The costs are measured once, on the
// model's own experts, and rounded (cpu_costs): from then on the choice follows the routing alone, not each layer's timing, for
// the CPU and the card round an expert differently.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::prefill {

/// Where the costs are not known: the share of those experts the CPU takes, the ones of few rows.
inline constexpr double kCpuShare = 0.6;

/// Times in microseconds.
struct CpuCosts {
    double blob = 0;              ///< an expert's weights over the link; 0: the costs are not known
    double pass = 0;              ///< on the CPU, an expert of few rows: one pass over its weights
    double expert = 0, row = 0;   ///< and one of many: expert + row * rows
    double back = 0;              ///< a row's result over the link
    double start = 0;             ///< a layer's activations on their way to the CPU
    double link_start = 0;        ///< the link's first expert leaves behind the second card's activations, its last one is still to be computed
    bool known() const { return blob > 0; }
    double cpu(int32_t rows) const { return std::max(pass, expert + row * rows); }
};

/// The costs from what was measured: an expert of one row on the CPU and one of eight (`us1`, `us8`), its weights' and a row's
/// result's bytes, the link's speed. The CPU's two are rounded to an eighth of an octave, so that a start finds what the one
/// before found, but for a value near an edge.
inline CpuCosts cpu_costs(double blob_bytes, double row_bytes, double link_gbps, double us1, double us8) {
    if (!(blob_bytes > 0 && link_gbps > 0 && us1 > 0 && us8 > 0)) return {};
    const auto step = [](double x) { return std::exp2(std::round(std::log2(x) * 8) / 8); };
    CpuCosts c;
    c.blob = blob_bytes / link_gbps / 1000;
    c.back = row_bytes / link_gbps / 1000;
    c.pass = step(us1);
    c.row = step(us8 / 8);
    c.start = 600;
    c.link_start = 800;   // (Lapilli) on two V100s 400 to 1,600 read alike, prompts of 230 to 1,100 tokens
    return c;
}

/// How many experts the CPU takes of those in RAM with `rows` rows each (fewest first), the link having `link_us` to carry
/// besides: as long as it ends with the link, its rows back on the card. `beside`: the link works behind other work of the card, so
/// the card waits for neither; the CPU then takes them as long as the link would have been at all of them, its start not counted.
inline size_t cpu_takes(const CpuCosts& c, const std::vector<int32_t>& rows, double link_us, bool beside = false) {
    double cpu = c.start, link = link_us + c.blob * (double) rows.size() + (beside ? 0 : c.link_start);
    size_t n = 0;
    for (; n < rows.size(); ++n) {
        cpu += c.cpu(rows[n]) + c.back * rows[n];
        if (!beside) link -= c.blob;
        if (cpu > link) break;
    }
    return n;
}

}  // namespace basalt::prefill
