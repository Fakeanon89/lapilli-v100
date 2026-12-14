#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/diag.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    Run run(*this, tokens, n, pos0, err);
    return run.execute();
}

// the run's chunks; (Lapilli) with two lanes, chunks of two halves as even as they come, the last one whole when it is short
void Prefill::Run::cut() {
    const bool in_pairs = m.lanes == 2 && first_stage && owner.next_ == nullptr && LB == 0 && LE == g.n_layers && m.src != nullptr &&
                          m.host_res != nullptr && m.cache != nullptr &&
                          m.grp_host != nullptr;   // without the mapped tables (init) both halves would group in the same host ones
    for (int64_t at = 0; at < n;) {
        const int64_t left = n - at;
        if (in_pairs && (left >= lanes_min() || left > most)) {   // (more than a lane's buffers hold: two halves however few)
            const int64_t both = std::min(left, 2 * most), first = (both + 1) / 2;
            cuts.push_back({at, first, true});
            cuts.push_back({at + first, both - first, false});
            at += both;
            continue;
        }
        const int64_t len = std::min(at == 0 && head > 0 ? head : most, left);
        cuts.push_back({at, len, false});
        at += len;
    }
}

bool Prefill::Run::execute() {
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    owner.rows_in_place_ = false;
    if (m.hist_on && !rows_in_place) m.hist_tokens += n;   // a kept chunk's tokens counted in the run that kept it
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    cut();
    for (size_t i = 0; i < cuts.size(); ++i) {
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        if (cuts[i].lead) {
            if (!pair(cuts[i].at, cuts[i + 1].at)) return false;
            ++i;
            continue;
        }
        m.use_lane(0);
        Chunk chunk(*this, cuts[i].at);
        if (!chunk.execute()) return false;
        const int flow = chunk.finish();
        if (flow < 0) return false;
        if (flow > 0) break;
    }
    return finish();
}

bool Prefill::Run::finish() {
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    static const bool tp_check = basalt::core::exp_flag("qsa_two_pass_check", 0) != 0 &&
                                 basalt::core::exp_flag("qsa_select_3x", 0) == 0;
    if (tp_check) log_two_pass_counts(m.cs);
    owner.stats_.ms_total += ms_since(t_start);
    return true;
}

// (Lapilli) Two chunks through the layers together, the second a step behind the first. A step: the experts of the layer before,
// whose routing has reached the host since, then the layer's attention half and its routing. While one lane's step runs on the
// main card, the other's routing is read and grouped, its experts' blobs land, the CPU and the second card compute theirs: what a
// layer used to wait for. Each chunk's work is issued as if it were alone and in the same order, so its results are the ones it
// has alone; the attention of the second reads the state the first left at that layer, as it does one chunk after the other.
bool Prefill::Run::pair(int64_t a, int64_t b) {
    if (steps(a, b)) {
        m.use_lane(0);
        return true;
    }
    (void) cudaStreamSynchronize(m.cs);   // nothing of either lane still runs when the buffers go back
    (void) cudaStreamSynchronize(m.copy);
    m.use_lane(0);
    return false;
}

bool Prefill::Run::steps(int64_t a, int64_t b) {
    Chunk first(*this, a, true), second(*this, b, true);
    Chunk* const c[2] = {&first, &second};
    for (int i = 0; i < 2; ++i) {
        m.use_lane(i);
        core::progress_at("reading the prompt (batched): preparing the chunk from token", c[i]->p0);
        ++owner.stats_.chunks;
        if (!c[i]->inputs() || !c[i]->start_stream()) return false;
    }
    m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
    for (int k = 0; k < m.ring; ++k) {   // the experts' homes may have changed since the last read
        m.slot_key[k] = -1;
        m.slot_kept[k] = false;
    }
    m.slots_kept = 0;
    for (int64_t l = LB; l <= LE; ++l) {
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        for (int i = 0; i < 2; ++i) {
            m.use_lane(i);
            if (l > LB && !c[i]->from_routing(l - 1)) return false;
            if (l < LE && !c[i]->to_routing(l)) return false;
        }
    }
    for (int i = 0; i < 2; ++i) {
        m.use_lane(i);
        if (c[i]->finish() < 0) return false;
    }
    return true;
}

bool Prefill::Run::Chunk::execute() {
    core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);
    ++owner.stats_.chunks;
    if (!inputs()) return false;
    if (!start_stream()) return false;
    m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
    for (int64_t l = LB; l < LE; ++l) {
        if (!layer(l)) return false;
    }
    return true;
}

}  // namespace basalt::prefill
