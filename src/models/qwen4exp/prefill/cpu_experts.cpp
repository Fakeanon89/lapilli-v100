#include "experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <future>
#include <cstdlib>   // std::getenv

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::Group::cpu_download() {
    if (cpu_maybe) {
        const size_t want = (size_t) T * N;
        if (m.cpu_x_n < want) {
            // a page-locked buffer of this size under host memory pressure: the watchdog names it here, not the layer
            core::progress_at("reading the prompt (batched): the CPU share's activations, page-locked at layer", l, p0);
            if (m.cpu_s != nullptr) cudaStreamSynchronize(m.cpu_s);
            if (m.cpu_x) cudaFreeHost(m.cpu_x);
            m.cpu_x = nullptr;
            m.cpu_x_n = 0;
            if (cudaHostAlloc((void**) &m.cpu_x, want * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                err = "prefill: cannot allocate the CPU experts' activations";
                return false;
            }
            m.cpu_x_n = want;
        }
        if (m.cpu_s == nullptr) {
            if (cudaStreamCreateWithFlags(&m.cpu_s, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&m.cpu_ev_in, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&m.cpu_ev_x, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreate(&m.cpu_gev[0]) != cudaSuccess ||
                cudaEventCreate(&m.cpu_gev[1]) != cudaSuccess) {
                err = "prefill: cannot create the CPU experts' stream or events";
                return false;
            }
        }
        cudaEventRecord(m.cpu_ev_in, m.cs);
        cudaStreamWaitEvent(m.cpu_s, m.cpu_ev_in, 0);
        cudaMemcpyAsync(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, m.cpu_s);
        cudaEventRecord(m.cpu_ev_x, m.cpu_s);
        core::progress_at("reading the prompt (batched): layer", l, p0);
    }
    return true;
}

// BASALT_CPU_X_LATE, read once: see experts.hpp
bool cpu_late_on() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_CPU_X_LATE");
        return !(e != nullptr && e[0] == '0');
    }();
    return on;
}

// at the routing read: only the point the activations are ready at (the copy itself waits for the CPU's experts)
bool Prefill::Run::Chunk::Experts::Group::cpu_mark() {
    if (cpu_maybe) {
        if (m.cpu_s == nullptr) {
            cudaStreamCreateWithFlags(&m.cpu_s, cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&m.cpu_ev_in, cudaEventDisableTiming);
            cudaEventCreateWithFlags(&m.cpu_ev_x, cudaEventDisableTiming);
            cudaEventCreate(&m.cpu_gev[0]);
            cudaEventCreate(&m.cpu_gev[1]);
        }
        cudaEventRecord(m.cpu_ev_in, m.cs);
    }
    return true;
}

// once the CPU's experts are known and the peer's activations are on their way: the layer's activations, if the CPU takes any
// (Lapilli) - those of its experts' tokens alone, when the tables are in mapped memory: a kernel writes them where the CPU reads
bool Prefill::Run::Chunk::Experts::Group::cpu_download_late() {
    if (cpu_maybe && rows_cpu > 0) {
        int64_t few = 0;
        if (grp_mapped) {
            int32_t* const list = m.grp_host + m.grp_need;
            m.cpu_at.assign((size_t) T, -1);
            for (int64_t r = T * K - rows_cpu; r < T * K; ++r) {   // the CPU's rows are the last ones (group)
                const int32_t tk = src_h[(size_t) r];
                if (m.cpu_at[(size_t) tk] >= 0) continue;
                m.cpu_at[(size_t) tk] = (int32_t) few;
                list[few++] = tk;
            }
        }
        const size_t want = (size_t) (grp_mapped ? few : T) * N;
        if (m.cpu_x_n < want) {
            if (m.cpu_s) cudaStreamSynchronize(m.cpu_s);
            if (m.cpu_x) cudaFreeHost(m.cpu_x);
            m.cpu_x = nullptr;
            m.cpu_x_n = 0;
            const size_t cap = std::min((size_t) T * N, grp_mapped ? want * 2 : want);   // headroom: few reallocations
            if (cudaHostAlloc((void**) &m.cpu_x, cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                err = "prefill: cannot allocate the CPU experts' activations";
                return false;
            }
            m.cpu_x_n = cap;
        }
        if (!chunk.laned) cudaStreamWaitEvent(m.cpu_s, m.cpu_ev_in, 0);   // a lane's are ready: its routing came behind them
        if (grp_mapped) {
            kernels::rows_to_mapped(m.cpu_x, m.mixed, m.grp_dev + m.grp_need, few, N, m.cpu_s);
        } else {
            if (peer_now && ppc != nullptr && ppc->share) ppc->share->wait_activations(m.cpu_s);
            cudaMemcpyAsync(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, m.cpu_s);
        }
        cudaEventRecord(m.cpu_ev_x, m.cpu_s);
    }
    return true;
}

void Prefill::Run::Chunk::Experts::Group::cpu_select() {
    if (cpu_maybe) {
        // Experts outside the VRAM cache with a host copy and few rows go to the CPU, fewest rows first, up to the
        // share at which the CPU and the GPU's streaming end together.  "Outside" is the cache's own table, not
        // the residency of this read: the slots a read lends, and which lent experts keep a RAM copy, follow its
        // loan (its chunk, the K/V mode's staging), and the CPU rounds an expert differently from the GPU.
        // (Lapilli) By cost, when it is known (cpu_balance.hpp), and then of any number of rows: the layer waits for the link and
        // for the CPU.  Of a chunk in two lanes, those of few rows only: the link works while the main card computes the other
        // lane, and every row the CPU gives back takes that card a moment.
        // What the link has to carry is then told by where each expert lies at this read, not by the table: the adaptive tier has
        // moved some since the cache was filled.  One that came in is no work for the link, nor is one copied ahead; one that
        // left, or whose slot this read borrowed, has its copy in RAM like the others.  By the table, a layer's link looked
        // busy with 4 to 12 experts more than it had, and the CPU took what the link would have carried sooner.
        const CpuCosts& costs = m.cpu_costs;
        const int32_t most = costs.known() && !chunk.laned ? INT32_MAX : basalt::kernels::cpu::MAXT;
        const bool ahead = costs.known() && ahead_n > 0 && m.ahead_layer[l & 1] == l;
        const int32_t* const here = costs.known() && m.host_res ? m.host_res + (size_t) l * m.g->n_expert : nullptr;
        double link_us = 0;
        std::vector<std::pair<int32_t, int32_t>> cand;   // (rows, expert)
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            const int32_t c = m.cnt[(size_t) e];
            if (c == 0 || (here ? here[e] >= 0 : m.cache && m.cache->slot_of(l, e) >= 0) || (!on_peer.empty() && on_peer[(size_t) e]) ||
                (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)))
                continue;
            ++n_stream;
            if (ahead && m.ahead_slot[l & 1][(size_t) e] >= 0) continue;
            int fd = -1;
            uint64_t fo = 0;
            if (c <= most && (m.src->pinned(l, e) || !m.src->file_extent(l, e, fd, fo)))
                cand.emplace_back(c, e);
            else link_us += costs.blob;
        }
        std::sort(cand.begin(), cand.end());
        size_t take = std::min(cand.size(), (size_t) std::llround(m.cpu_share_now * (double) n_stream));
        if (costs.known()) {
            std::vector<int32_t> rows;
            for (const auto& c : cand) rows.push_back(c.first);
            take = cpu_takes(costs, rows, link_us, chunk.laned);
        }
        if (take > 0) {
            on_cpu.assign((size_t) m.g->n_expert, 0);
            for (size_t i = 0; i < take; ++i) {
                on_cpu[(size_t) cand[i].second] = 1;
                rows_cpu += cand[i].first;
            }
            n_cpu = (int64_t) take;
            rows_local -= rows_cpu;
        }
    }
}

bool Prefill::Run::Chunk::Experts::Group::cpu_start() {
    // unweighted rows land in Dm's row order, so the combine weights them like any other row
    if (rows_cpu > 0) {
        const size_t want = (size_t) rows_cpu * N;
        if (m.cpu_rows_n < want) {
            // same as the activations above: the name goes on the page-locked allocation, not on the layer
            core::progress_at("reading the prompt (batched): the CPU share's rows, page-locked at layer", l, p0);
            if (m.cs != nullptr) cudaStreamSynchronize(m.cs);
            if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
            m.cpu_rows = nullptr;
            m.cpu_rows_n = 0;
            const size_t cap = want * 2;   // headroom: few reallocations
            if (cudaHostAlloc((void**) &m.cpu_rows, cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                err = "prefill: cannot allocate the CPU experts' rows";
                return false;
            }
            m.cpu_rows_n = cap;
            core::progress_at("reading the prompt (batched): layer", l, p0);
        }
        const int64_t r0c = T * K - rows_cpu;
        const basalt::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
        namespace kc = basalt::kernels::cpu;
        const bool q2 = kc::q2_native_kernels(cf.gu_type);
        if (q2 && m.cpu_actq.size() < (size_t) T) m.cpu_actq.resize((size_t) T);
        const size_t act_stride = kc::native_act_stride();   // an EXL3 layer's activation is its floats
        if (!q2 && m.cpu_nact.size() < (size_t) T * act_stride) m.cpu_nact.resize((size_t) T * act_stride);
        // the jobs are built here: the source's blob() is not for two threads at once
        const bool packed = grp_mapped && (cpu_late_on() || chunk.laned);   // cpu_download_late's rows: cpu_at's order
        m.cpu_need.assign((size_t) T, 0);   // the tokens the CPU's experts read
        m.cpu_toks.clear();
        m.cpu_jobs.clear();
        const bool per_exp = lay.has_per_expert(l);
        auto per_fmts = std::make_shared<std::vector<kc::NativeFmt>>();
        if (per_exp) per_fmts->reserve((size_t) m.g->n_expert);
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            if (!on_cpu[(size_t) e]) continue;
            const uint8_t* const blob = m.src->blob(l, e);
            if (blob == nullptr) { err = "prefill: expert source has no blob"; return false; }
            const kc::NativeFmt* fmt = nullptr;   // a pack with a format per expert (experts.layout v8)
            if (per_exp) {
                kc::NativeFmt ef;
                std::string ferr;
                if (!kc::native_fmt(lay.gu_type(l, e), lay.d_type(l, e), cf.n_embd, cf.n_ff, ef, ferr, cf.swiglu_limit, lay.up_type(l, e))) {
                    err = "prefill: " + ferr;
                    return false;
                }
                per_fmts->push_back(ef);
                fmt = &per_fmts->back();
            }
            for (int32_t done = 0; done < m.cnt[(size_t) e];) {   // (Lapilli) more rows than a job takes: the next jobs are the same expert's
                kc::ExpertJobMulti j;
                j.blob = blob;
                j.fmt = fmt;
                j.nt = std::min<int32_t>(kc::MAXT, m.cnt[(size_t) e] - done);
                for (int r = 0; r < j.nt; ++r) {
                    const int64_t pr = (int64_t) m.off[(size_t) e] + done + r;
                    const int32_t tk = src_h[(size_t) pr];
                    if (m.cpu_need[(size_t) tk] == 0) m.cpu_toks.push_back(tk);
                    m.cpu_need[(size_t) tk] = 1;
                    if (q2) j.act[r] = &m.cpu_actq[(size_t) tk];
                    else j.nact[r] = m.cpu_nact.data() + (size_t) tk * act_stride;
                    j.out[r] = m.cpu_rows + (size_t) (pr - r0c) * N;
                }
                done += j.nt;
                m.cpu_jobs.push_back(j);
            }
        }
        cpu_fut = std::async(std::launch::async, [&m = m, &cf, &cpu_ms = cpu_ms, q2, T = T, &owner = owner, act_stride, packed, per_fmts]() -> bool {
            const core::OnDevice od(m.device);
            const auto t0 = Clock::now();
            if (cudaEventSynchronize(m.cpu_ev_x) != cudaSuccess) return false;   // the activations are on the host (or the read fails: finish)
            constexpr size_t kPer = 4;   // (Lapilli) quantized on the pool's threads, a few tokens a task: one took 0.2 to 0.5 ms a layer
            owner.cpu_pool_->run_tasks([&](int i) {
                for (size_t k = (size_t) i * kPer, end = std::min(m.cpu_toks.size(), k + kPer); k < end; ++k) {
                    const size_t t = (size_t) m.cpu_toks[k];
                    const float* const x = m.cpu_x + (packed ? (size_t) m.cpu_at[t] : t) * N;
                    if (q2) kc::act_quant_any(x, (int) N, m.cpu_actq[t]);
                    else kc::native_quant_act(cf, x, m.cpu_nact.data() + t * act_stride);
                }
            }, (int) ((m.cpu_toks.size() + kPer - 1) / kPer));
            owner.cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
            cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return true;
        });
    }
    return true;
}

}  // namespace basalt::prefill
