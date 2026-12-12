// src/models/qwen4exp/serve/commands.cpp - the protocol commands that reach Flash-Next's tiers.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "session.hpp"
#include "basalt/model/batch_check.hpp"
#include "basalt/vision/ffmpeg_api.hpp"
#include "../../../program/tokenizer/unicode_flags.hpp"
#include "../../../program/cli/tokens.hpp"

namespace basalt::models::qwen4exp::serve {

int64_t Engine::gpu_slots() const {
    int64_t n = xcache.slots();
    for (const auto& st : stages) n += st->cache.slots();
    if (peer.valid()) n += peer.cache().slots();
    for (const auto& xpe : xpeers)
        if (xpe->valid()) n += xpe->cache().slots();
    return n;
}

// the experts each card holds: the main card's cache, each layer split stage's, each tier card's
std::vector<basalt::model::ModelSession::CardExperts> Engine::cards_experts() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    std::vector<basalt::model::ModelSession::CardExperts> out{{dev, (int64_t) xcache.slots(), (uint64_t) xcache.mapped_bytes()}};
    for (const auto& st : stages) out.push_back({st->dev, (int64_t) st->cache.slots(), (uint64_t) st->cache.mapped_bytes()});
    if (peer.valid()) out.push_back({peer.device(), (int64_t) peer.cache().slots(), (uint64_t) peer.cache().mapped_bytes()});
    for (const auto& xpe : xpeers)
        if (xpe->valid()) out.push_back({xpe->device(), (int64_t) xpe->cache().slots(), (uint64_t) xpe->cache().mapped_bytes()});
    return out;
}

basalt::program::serve::LookupCounts Engine::lookup_counts() {
    const basalt::core::ExpertDispatch& d = drive.d;   // DONE's counts (done_counts)
    return {d.cache_hits, d.cache_hits + d.cache_admitted + d.cache_refused, d.offload_entries, src.file_reads()};
}

// ---- the server's expert map (STATS, src/program/serve/console_stats.hpp; Lapilli) ----
// Where (layer, expert) is computed now, as the map draws it (core::ExpertHome): a slot of the stage that owns the layer
// (host_res: GPU 0, or another card in a layer split), then a peer card, then RAM (the arena holds every expert; the
// mmap source its complement and top-up), else the pack file - report_expert_tiers' order.  Never the ExpertCache tables:
// they are filled at start only.  On the windows' thread, between rounds (see engine.hpp).
uint8_t Engine::map_home(int64_t layer, int64_t expert) const {
    using basalt::core::ExpertHome;
    const size_t i = (size_t) (layer * g.n_expert + expert);
    if (i < host_res.size() && host_res[i] >= 0)
        return (uint8_t) (multi_gpu && stage_of && stage_of(layer) > 0 ? ExpertHome::Peer : ExpertHome::Vram);
    if (peer.valid() && peer.has(layer, expert)) return (uint8_t) ExpertHome::Peer;
    for (const auto& xpe : xpeers)
        if (xpe->valid() && xpe->has(layer, expert)) return (uint8_t) ExpertHome::Peer;
    if (srcp != nullptr && srcp != &src) return (uint8_t) ExpertHome::Ram;   // the arena: every expert in RAM
    if (srcp == &src && src.complement_ready() && src.has_resident(layer, expert)) return (uint8_t) ExpertHome::Ram;
    return (uint8_t) ExpertHome::File;
}

// The map's tiers for the server (serve/engine/console.py expert_tiers): each card keeps one pool for every layer, so the
// tiers are given in all - GPU 0 as its places (the cache's live slots, free ones too) and their MiB, the others as the
// experts they hold now and those experts' MiB - with the map's rows.  Printed once the tiers are final (init_memory)
// and with each map the server takes after that, when they changed (the adaptive tier and the elastic VRAM move them).
// `homes`: the whole map's (expert_map's, layer by layer), else each expert's home is read here.
void Engine::map_tiers_info(const std::vector<uint8_t>* homes) {
    const int64_t L = g.n_layers, NE = g.n_expert;
    if (L <= 0 || NE <= 0) return;
    int64_t n[4] = {0, 0, 0, 0};
    uint64_t b[4] = {0, 0, 0, 0};
    for (int64_t l = 0; l < L; ++l) {
        const auto& lay = basalt::kernels::cpu::expert_layout();
        for (int64_t e = 0; e < NE; ++e) {
            const uint8_t h = homes != nullptr ? (*homes)[(size_t) (l * NE + e)] : map_home(l, e);
            ++n[h];
            b[h] += lay.blob_size(l, e);
        }
    }
    char facts[320];
    std::snprintf(facts, sizeof facts,
                  "INFO expert_tiers_total=main/%lld/%lld,peer/%lld/%lld,ram/%lld/%lld,file/%lld/%lld expert_layers=%lld "
                  "experts_per_layer=%lld\n",
                  (long long) xcache.slots(), (long long) (xcache.bytes() >> 20), (long long) n[1], (long long) (b[1] >> 20),
                  (long long) n[2], (long long) (b[2] >> 20), (long long) n[3], (long long) (b[3] >> 20), (long long) L,
                  (long long) NE);
    if (map_tiers_sent_ == facts) return;
    map_tiers_sent_ = facts;
    std::fputs(facts, stdout);
    std::fflush(stdout);
}

// The server's expert map: every expert, its home now and its decode lookups since the last call, counted from the first one
// (the server's STATS).  Two counts add up: the dispatch's single per-entry decision (expert_dispatch.cpp; a prompt's part
// read through windows is not counted, read_windows) and, for the windows a zero-doorbell stage plans on its card (one
// holding every expert of its layers), the plan kernels' own tally, which the dispatch never sees.
bool Engine::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const int64_t L = g.n_layers, NE = g.n_expert;
    if (L <= 0 || NE <= 0) return false;
    if (!map_tally_.is_open()) {
        map_tally_.open((int) L, (int) NE);
        drive.d.map = &map_tally_;
    }
    total = map_tally_.total();
    std::vector<uint8_t> pair_home((size_t) total);
    size_t i = 0;
    for (int64_t l = 0; l < L; ++l)
        for (int64_t e = 0; e < NE; ++e) pair_home[i++] = map_home(l, e);
    std::vector<uint32_t> lookups;
    map_tally_.take(lookups);
    if (basalt::core::route_tally_read(total, tally_now_)) {
        if (tally_prev_.size() == tally_now_.size()) {
            for (size_t p = 0; p < tally_now_.size() && p < lookups.size(); ++p)
                lookups[p] += tally_now_[p] - tally_prev_[p];   // wraps as the counts do
        }
        tally_prev_.swap(tally_now_);
    }
    map_tiers_info(&pair_home);
    basalt::core::expert_map_send(pair_home, lookups, homes, routed);
    return true;
}


basalt::model::Result Engine::probe_env(basalt::program::ProbeEnv& penv) {
    ba_join();
    penv.pool = &pool;
    penv.ram_blob = [this](int64_t l, int64_t e) { return srcp->resident_blob(l, e); };
    if (const basalt::kernels::cpu::ExpertLayout& lay = basalt::kernels::cpu::expert_layout(); lay.native) penv.fmt = lay.fmt;
    penv.peer_device = peer.valid() ? peer.device() : -1;
    penv.peer_path = basalt::models::qwen4exp::make_probe_peer_path();
    penv.n_layers = g.n_layers;
    penv.n_expert = g.n_expert;
    return {};
}

bool Engine::sleep_cache(bool down, int64_t& slots_now, std::string& verr) {
    // Every peer card's tier goes too.  SLEEP then drops the RAM copy's registration with the driver (a process
    // checkpoint would map the copy into every context again on restore), once every card is idle: nothing queued
    // may still read the copy, and an error a card holds fails the SLEEP here instead of the WAKE after it.  WAKE
    // registers the copy again while all caches refill from the ranges already back.  A tier or a registration
    // that cannot come back fails WAKE: the server then starts the engine again.
    if (!finish_loan_return(true, verr)) return false;
    std::string reply, uerr;
    const auto tp = Clock::now();
    const bool repin = !down && src.complement_unpinned();
    std::function<bool(const void*, uint64_t)> ready;
    if (repin) {
        src.repin_start(4);
        ready = [this](const void* p, uint64_t n) { return src.repin_wait(p, n); };
    }
    std::vector<basalt::core::PeerExperts*> all_peers;
    if (peer.valid()) all_peers.push_back(&peer);
    for (auto& xpe : xpeers)
        if (xpe && xpe->valid()) all_peers.push_back(xpe.get());
    std::vector<uint8_t> peer_ok(all_peers.size(), 1);
    std::vector<std::string> perrs(all_peers.size());
    for (size_t i = 0; i < all_peers.size(); ++i)
        peer_ok[i] = (uint8_t) (down ? all_peers[i]->sleep(perrs[i]) : all_peers[i]->wake(perrs[i], ready));
    bool any_slept = false;
    if (down)
        for (size_t i = 0; i < all_peers.size(); ++i) any_slept = any_slept || peer_ok[i] != 0;
    vram_command(down ? "VRAM " + std::to_string(1ll << 30) : std::string("VRAM"), verr, true, &reply);
    // after vram_command: its shrink step clears the error string on a path it does not fail on, so a
    // refusal said before it would be wiped before the gates below see it
    if (down && o.diag_sleep_refuse && verr.empty())
        verr = "diag: the sleep is refused after the peer tiers slept";
    if (repin) {
        if (!src.repin_finish(uerr) && verr.empty()) verr = "WAKE: " + uerr;
        basalt::log::info("basalt serve", "WAKE: the RAM copy registered again beside the caches' refill "
                          "in %.0f ms", std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    if (down && verr.empty() && cards_idle("SLEEP", verr) && src.complement_ready()) {
        const auto tu = Clock::now();
        if (src.unpin_complement(uerr))
            basalt::log::info("basalt serve", "SLEEP: the RAM copy's registration dropped in %.0f ms",
                              std::chrono::duration<double, std::milli>(Clock::now() - tu).count());
        else
            basalt::log::info("basalt serve", "SLEEP: the RAM copy stays registered (%s)", uerr.c_str());
    }
    bool any_peer_fail = false;
    for (size_t i = 0; i < all_peers.size(); ++i) {
        if (!down && peer_ok[i] && !all_peers[i]->wake_wait(perrs[i])) peer_ok[i] = 0;
        if (!peer_ok[i]) {
            any_peer_fail = true;
            if (!down) {
                if (verr.empty()) verr = "WAKE: the peer card's tier could not come back (" + perrs[i] + ")";
            } else {
                basalt::log::warn("basalt serve", "SLEEP: the peer tier on CUDA%d stays as it is (%s)",
                                  all_peers[i]->device(), perrs[i].c_str());
            }
        }
    }
    if (down && !verr.empty() && any_slept) {
        // the sleep was refused after the peer tiers slept: the server does not suspend the process, so no WAKE
        // command follows, and the tiers would stay asleep with their VRAM given back for the rest of the run
        bool undo_ok = true;
        for (size_t i = 0; i < all_peers.size(); ++i) {
            if (!peer_ok[i]) continue;
            std::string uerr;
            if (all_peers[i]->wake(uerr, nullptr)) (void) all_peers[i]->wake_wait(uerr);
            if (!uerr.empty()) {
                undo_ok = false;
                basalt::log::error("basalt serve", "SLEEP: the peer tier on CUDA%d could not come back after the"
                                                   " refusal (%s)", all_peers[i]->device(), uerr.c_str());
            }
        }
        if (undo_ok)
            basalt::log::warn("basalt serve", "SLEEP: %s; the peer tier is back", verr.c_str());
    } else if (down && !verr.empty())
        basalt::log::warn("basalt serve", "SLEEP: %s", verr.c_str());
    if (!all_peers.empty() && !any_peer_fail && !(down && !verr.empty())) {
        basalt::log::info("basalt serve", "%s: the peer tier%s %s; %.0f ms with the main cache",
                          (down ? "SLEEP" : "WAKE"), all_peers.size() > 1 ? "s" : "",
                          down ? "gave VRAM back" : "is back",
                          std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    vram_line_ = reply;
    slots_now = gpu_slots();
    return verr.empty();
}

bool Engine::vram_reserve(int64_t mib, int64_t& slots_now, std::string& e) {
    const bool ok = vram_command(mib < 0 ? std::string("VRAM") : "VRAM " + std::to_string(mib), e, false, &vram_line_);
    slots_now = gpu_slots();
    return ok;
}

Engine::~Engine() {
    loan_return_.join();
    ba_join();
    {
        const basalt::core::OnDevice on0(0);
        if (adapt_stream != nullptr) (void) cudaStreamSynchronize(adapt_stream);
        (void) cudaDeviceSynchronize();
        loan_card_.reset();
        if (adapt_ev != nullptr) { cudaEventDestroy(adapt_ev); adapt_ev = nullptr; }
        if (p2p_ev != nullptr) { cudaEventDestroy(p2p_ev); p2p_ev = nullptr; }
        if (adapt_stream != nullptr) { cudaStreamDestroy(adapt_stream); adapt_stream = nullptr; }
        if (xq_pin != nullptr) { cudaFreeHost(xq_pin); xq_pin = nullptr; }
    }
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        (void) cudaDeviceSynchronize();
    }
    if (rows_host_ != nullptr) cudaFreeHost(rows_host_);   // after the streams: (Lapilli) the last stage's stream copies into it, the drafter's reads it
    for (PfPart& p : pf_parts) {   // a read beside the decoding slots that ended with its own memory still held
        if (p.own == nullptr) continue;
        const basalt::core::OnDevice on(p.dev);
        (void) cudaDeviceSynchronize();
        cudaFree(p.own);
        p.own = nullptr;
        p.own_bytes = 0;
    }
    for (float* hh : hand_hosts)
        if (hh != nullptr) cudaFreeHost(hh);
    hand_hosts.clear();
    if (hb_host != nullptr) { cudaFreeHost(hb_host); hb_host = nullptr; }
    if (d_hist != nullptr) {
        const basalt::core::OnDevice on_h(hist_dev >= 0 ? hist_dev : 0);
        cudaFree(d_hist);
        d_hist = nullptr;
        if (d_hist_b != nullptr) cudaFree(d_hist_b);
        d_hist_b = nullptr;
    }
    for (auto& [d, p] : fixed_res_d) {
        if (p == nullptr) continue;
        const basalt::core::OnDevice on(d);
        cudaFree(p);
    }
    fixed_res_d.clear();
}

void Engine::at_exit() {
    std::string e;
    (void) finish_loan_return(true, e);
    ba_join();
    apply_pending(true);
    (void) xq_drain();
    for (int st = 0; st < std::max(n_stages, 1); ++st)
        for (const std::string& r : stage_ver(st).route_report()) basalt::log::info("basalt serve", "%s", r.c_str());
    save_profile("exit");   // QUIT, or the server closed stdin
}

// what the server's Monitor tab shows (the server skips unknown lines until READY): the engine's own INFO words
std::string Engine::info_words() {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    // "Experts in VRAM" is every stage's cache, not one card's.  The caches hold disjoint pairs, so they add.
    const int64_t slots_primary = (int64_t) xcache.slots();
    const int64_t mib_primary = (int64_t) (xcache.bytes() >> 20);
    const int64_t slots_all = gpu_slots();
    int64_t mib_all = mib_primary;
    for (const auto& st : stages) mib_all += (int64_t) (st->cache.bytes() >> 20);
    char line[1200];
    std::snprintf(line, sizeof line,
                  "kv=%s kv_resident=%lld expert_slots=%lld expert_cache_mib=%lld "
                  "expert_slots_primary=%lld expert_cache_primary_mib=%lld spec=%d "
                  "vram_free_mib=%lld cvec=%s arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                  "conversation_cache_mib=%lld conversation_cache_slots=%d "
                  "conversation_cache_min_free_mib=%lld conversation_cache_min_tokens=%d tail_role_token=%lld vram_elastic=%d "
                  "ram_experts_mib=%lld ",
                  o.kv.c_str(),
                  (long long) (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1
                                   ? ss.qsa_states[ss.qsa_primary()].n_slots * 4 : 0),
                  (long long) slots_all, (long long) mib_all,
                  (long long) slots_primary, (long long) mib_primary,
                  o.spec,
                  (long long) (free_b >> 20), cvec_summary.c_str(),
                  (long long) ((o.mmap_experts ? src.resident_bytes() : basalt::kernels::cpu::expert_layout().total) >> 20),
                  pool.workers(), o.pcie_frac,
                  (long long) o.conversation_cache_mib, o.conversation_cache_slots,
                  (long long) o.conversation_cache_min_free_mib, o.conversation_cache_min_tokens, (long long) o.tail_role_token,
                  o.vram_elastic && xcache.segmented() ? 1 : 0,
                  // the experts held in RAM: the pinned copy, or the arena of all of them; none when the file's pages are read
                  (long long) ((srcp == &src ? (src.complement_ready() ? src.resident_bytes() : 0)
                                             : basalt::kernels::cpu::expert_layout().total) >> 20));
    return line + kv_room_info;
}

// The engine's start: what loaded stays where it is; the verifier, the prompt path, the tiers and the slots' sessions are made
// here, and the shared server takes over (it says READY once the sessions are prepared).
int Engine::init() {
    (void) home_dev();   // capture CUDA0 here, on the engine's own thread, before a stage's OnDevice can make the first call
    if (const int code = init_prompt()) return code;
    if (const int code = init_verify()) return code;
    if (const int code = init_tiers()) return code;
    if (const int code = init_memory()) return code;
    if (const int code = capture_windows()) return code;
    return init_slots();   // (it reads what the tiers and the windows set: the adaptive tier, the window width)
}

int run(Context& context) {
    Engine engine(context);
    if (const int code = engine.init()) return code;
    return engine.serve();
}

}  // namespace basalt::models::qwen4exp::serve
