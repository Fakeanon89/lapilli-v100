// src/models/qwen4exp/prefill/expert_v70.cpp - (Lapilli, V100) a layer's experts on Volta's own tensor cores (moe_v70.hpp), their
// matrices read where they lie. The resident ones run first while the others' blobs land in the ring's slots, then those that are
// there already (the other lane brought them, or they were copied ahead), as many a launch as it takes; then the others, up to
// MMQ_GROUP a launch, as they land. A launch's slots are given back once it has read them.
#include "experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include <algorithm>

namespace basalt::prefill {
using namespace detail;

// the open launch, if any: `vg` and the slots it holds (those the routing skipped among them)
void Prefill::Run::Chunk::Experts::Group::launch_v70() {
    if (stream_all && gg_nslots > 0) cudaStreamWaitEvent(m.cs, m.copied[gg_slots[gg_nslots - 1]], 0);   // in order: the last copy covers the others
    v70::experts(vg, (const uint16_t*) m.Xq, m.src_dev, (uint16_t*) m.H, m.Dm, m.cs);
    vg.n = 0;
    if (gg_nslots == 0) return;
    const int rel = gg_slots[gg_nslots - 1];
    cudaEventRecord(m.used[rel], m.cs);
    for (int i = 0; i < gg_nslots; ++i) {
        m.used_of[gg_slots[i]] = rel;
        if (chunk.laned) free_slot(gg_slots[i]);
    }
    gg_nslots = 0;
}

bool Prefill::Run::Chunk::Experts::Group::walk_v70() {
    if (cpu_maybe) cudaEventRecord(m.cpu_gev[0], m.cs);
    const auto& f = lay.fmt[(size_t) l];
    vg = v70::Group{};
    vg.gu_type = mmq_gt;
    vg.up_type = mmq_ut;
    vg.d_type = mmq_dt;
    vg.embd = (int) N;
    vg.ff = (int) FF;
    vg.up_at = f.up_off;
    vg.down_at = f.down_off;
    vg.tail_at = f.tail ? f.bytes - f.tail : 0;
    const auto add = [&](size_t j, const uint8_t* b) {
        core::progress_beat();   // as compute(): one expert is progress
        const size_t e = (size_t) order[j];
        vg.add(b, m.off[e], m.cnt[e]);
    };
    const auto resident = [&](int32_t e) { return m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0; };
    std::vector<size_t> far;   // the experts whose blobs come through the ring
    for (size_t j = 0; j < order.size(); ++j)
        if (!resident(order[j])) far.push_back(j);

    // a slot is copied into again only after the launch that read it: `ahead` copies past the expert at hand, as in walk()
    constexpr size_t ahead = STAGE - MMQ_GROUP;
    size_t staged = 0, here = 0;   // the first `here` of `far` are in their slots
    if (chunk.laned) {   // (Lapilli) first the experts the other lane brought, read where they are
        std::vector<int> held(far.size(), -1);
        for (int sl = 0; sl < m.ring; ++sl) {
            if (m.slot_key[sl] < 0 || m.slot_key[sl] / m.g->n_expert != l) continue;
            const int32_t e = (int32_t) (m.slot_key[sl] % m.g->n_expert);
            for (size_t i = 0; i < far.size(); ++i)
                if (order[far[i]] == e) { held[i] = sl; break; }
        }
        std::vector<size_t> first, then;
        for (size_t i = 0; i < far.size(); ++i) {
            if (held[i] >= 0) {
                stage_of[far[i]] = held[i];
                keep_slot(held[i]);
            }
            (held[i] >= 0 ? first : then).push_back(far[i]);
        }
        staged = here = first.size();
        first.insert(first.end(), then.begin(), then.end());
        far.swap(first);
    } else if (!stream_all && ahead_n > 0 && m.ahead_layer[l & 1] == l) {   // (Lapilli) first those copied ahead of the routing
        here = (size_t) (std::stable_partition(far.begin(), far.end(), [&](size_t j) { return m.ahead_slot[l & 1][(size_t) order[j]] >= 0; }) - far.begin());
    }
    // a lane's copies all leave as long as slots are free, the others' up to `ahead` past the expert at hand
    const auto stage_to = [&](size_t upto) {
        while (staged < far.size() && (chunk.laned ? m.slots_kept < m.ring : staged < upto))
            if (!stage_one(far[staged++])) return false;
        return true;
    };
    if (!stream_all && !stage_to(ahead)) return false;

    for (size_t j = 0; j < order.size(); ++j) {
        if (!resident(order[j])) continue;
        ++owner.stats_.experts_resident;
        add(j, resident_blob(j));
        if (vg.n == v70::kMaxExperts) launch_v70();
    }
    if (vg.n > 0) launch_v70();

    if (!stream_all) {
        for (size_t i = 0; i < far.size(); ++i) {
            if (chunk.laned && staged == i && gg_nslots > 0) launch_v70();   // every slot is held: this launch frees its own
            if (!stage_to(i + ahead)) return false;
            const int sl = stage_of[far[i]];
            cudaStreamWaitEvent(m.cs, m.copied[sl], 0);
            add(far[i], m.stage_dev[sl]);
            gg_slots[gg_nslots++] = sl;
            if (gg_nslots == (i < here ? v70::kMaxExperts : MMQ_GROUP) || i + 1 == here) launch_v70();
        }
        if (gg_nslots > 0) launch_v70();
        return true;
    }
    size_t i = 0;
    const size_t kend = seq_start[(size_t) l + 1];
    for (size_t k = seq_start[(size_t) l]; k < kend; ++k) {
        const int sl = (int) (k % (size_t) m.ring);
        wait_issued(k);
        if (i < far.size() && order[far[i]] == seq[k].e) add(far[i++], m.stage_dev[sl]);
        gg_slots[gg_nslots++] = sl;   // a blob the routing did not pick only gives its slot back, with the launch's
        if (gg_nslots == MMQ_GROUP || k + 1 == kend) {
            launch_v70();
            consumed = k + 1;
            give_back(consumed);
        }
    }
    if (i != far.size()) { err = "prefill: an expert is neither resident, streamed nor on the peer"; return false; }
    return true;
}

}  // namespace basalt::prefill
