#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/log.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::finish() {
    if (cpu_fut.valid()) {   // CPU share: its rows into Dm's tail
        cudaEventRecord(m.cpu_gev[1], m.cs);   // after the GPU's expert work
        if (!cpu_fut.get()) {
            if (peer_now) {
                std::string jerr;
                (void) ppc->share->join(m.cs, jerr);
                peer_now = false;
            }
            err = "prefill: the activations of the CPU's experts did not reach the host";
            return false;
        }
        // (Lapilli) read by a kernel: a copy would queue behind the expert blobs the copy engine already holds
        kernels::copy_from_mapped(m.Dm + (size_t) (T * K - rows_cpu) * N, m.cpu_rows, rows_cpu * N, m.cs);
        owner.stats_.experts_cpu += n_cpu;
        owner.stats_.cpu_share = m.cpu_share_now;
    }
    if (peer_now && !ppc->share->join(m.cs, err)) return false;   // multi-GPU: the peer's rows are in Dm
    if (!(l == 0 && ple_on)) copy_ahead(l + 1);   // layer 1's upload of its PLE rows goes first
    if (peer_now && peer_sum)   // (Lapilli) the peer's rows are its sums, already in bo
        moe_combine_peer(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, peer_sum_row0, peer_sum_row0 + peer_sum_rows, m.cs);
    else
        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, m.cs);
    return true;
}

}  // namespace basalt::prefill
