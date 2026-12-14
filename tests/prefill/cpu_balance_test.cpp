// tests/prefill/cpu_balance_test.cpp - (Lapilli) the CPU's part of a prompt layer's experts (cpu_balance.hpp).
#include "basalt/prefill/cpu_balance.hpp"

#include <cstdio>
#include <random>

using basalt::prefill::CpuCosts;
using basalt::prefill::cpu_takes;

int main() {
    int fails = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) { ++fails; std::printf("FAIL %s\n", what); }
    };
    const CpuCosts c{300, 48, 10, 9, 1, 800, 100};
    check(!CpuCosts{}.known(), "no costs are no costs");
    check(cpu_takes(c, {}, 0) == 0, "no expert, none taken");
    check(cpu_takes(c, {1}, 0) == 0, "a lone expert crosses sooner than the CPU starts");
    check(cpu_takes(c, {1, 1}, 5000) == 2, "a busy link leaves the CPU all of them");
    check(cpu_takes(c, {1000}, 900) == 0, "an expert of very many rows crosses");
    check(cpu_takes(c, std::vector<int32_t>(40, 3), 0, true) == 40 && cpu_takes(c, std::vector<int32_t>(40, 3), 0) < 36, "beside: all of few rows");
    {   // the costs from a measure: its own order of size, and the same ones for two measures a few hundredths apart
        const CpuCosts a = basalt::prefill::cpu_costs(3.07e6, 10240, 10.0, 50.0, 82.0), b = basalt::prefill::cpu_costs(3.07e6, 10240, 10.0, 49.2, 83.1);
        check(a.known() && a.blob > 306 && a.blob < 308 && a.back > 1.0 && a.back < 1.1, "the link's costs");
        check(a.pass > 47 && a.pass < 53 && a.row > 9.4 && a.row < 11.2, "the CPU's costs");
        check(a.pass == b.pass && a.row == b.row, "two measures, the same costs");
        check(a.start > 0 && a.link_start > a.start, "the link starts behind the CPU");
        check(!basalt::prefill::cpu_costs(3e6, 10240, 0, 48, 82).known() && !basalt::prefill::cpu_costs(3e6, 10240, 10, 0, 82).known(), "nothing measured");
    }
    std::mt19937 rng(3);
    for (int it = 0; it < 2000; ++it) {
        std::vector<int32_t> rows((size_t) (rng() % 120));
        for (auto& r : rows) r = 1 + (int32_t) (rng() % (1 + rng() % 300));
        std::sort(rows.begin(), rows.end());
        const double other = (double) (rng() % 9000);
        const size_t n = cpu_takes(c, rows, other);
        const auto sides = [&](size_t k) {
            double cpu = c.start, link = other + c.link_start;
            for (size_t i = 0; i < rows.size(); ++i)
                if (i < k) cpu += c.cpu(rows[i]) + c.back * rows[i];
                else link += c.blob;
            return std::pair<double, double>{cpu, link};
        };
        const auto at = sides(n);
        check(n == 0 || at.first <= at.second + 1e-6, "the CPU ends first");
        if (n < rows.size()) {
            const auto one = sides(n + 1);
            check(one.first > one.second - 1e-6, "one more and it would not");
        }
        check(cpu_takes(c, rows, other, true) >= n, "beside other work the CPU takes no fewer");
        if (n < rows.size() && n > 0) {   // a busier link never leaves the CPU less
            check(cpu_takes(c, rows, other + 500) >= n, "monotone in the link's load");
        }
    }
    std::printf("cpu_balance_test: %d failures\n", fails);
    return fails != 0;
}
