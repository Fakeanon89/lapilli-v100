// src/models/qwen4exp/serve/loan_return.hpp - the experts a prompt read lent, copied back beside the first windows.
//
// (Lapilli) The thread and the bookkeeping of upstream's return (#1767), apart from the engine and good for a peer card.
// The thread queues the copies in batches, the most-used experts first, and keeps kLoanBatchesAhead of them on the card: the
// link never waits for the thread, and another copy towards the card waits behind those few experts at most.  Only the
// serving thread makes an expert resident, between two windows and once its batch has landed, so no window reads a slot that
// is being written.  Until then the expert is a miss: the CPU computes it from its RAM copy, which the queued copy reads too.
// Nothing may give that RAM copy's place away meanwhile: `reserves` and `claim` keep the rounds of both cards off the experts
// that are coming back.  Host only: the card is behind LoanCopies, so the tests run all of it.
#pragma once

#include "loan_moves.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// The batches of a return queued on the card at once: one that copies, one behind it.
inline constexpr size_t kLoanBatchesAhead = 2;

/// The card's side of a return: copies and marks, in order on one stream.  The return's thread queues and waits; `landed`
/// and `wait` may be asked from the serving thread at the same time, for a batch already marked.
class LoanCopies {
public:
    virtual ~LoanCopies() = default;
    /// The return's thread takes the card, before anything else.
    virtual bool attach(std::string& err) = 0;
    virtual bool copy(const LentEntry& entry, const uint8_t* blob, std::string& err) = 0;
    /// A mark behind everything queued so far: batch `batch` has landed once the card has passed it.
    virtual bool mark(size_t batch, std::string& err) = 0;
    virtual LoanEvent landed(size_t batch, std::string& err) = 0;
    virtual bool wait(size_t batch, std::string& err) = 0;
    /// Waits for everything queued, copies without a mark too (after an error).
    virtual void drain() = 0;
};

class LoanReturn {
public:
    LoanReturn() = default;
    ~LoanReturn() { join(); }
    LoanReturn(const LoanReturn&) = delete;
    LoanReturn& operator=(const LoanReturn&) = delete;

    /// Brings `entries` back in this order, each from its RAM copy in `blobs`, over `copies`, which outlives the return.
    /// `n_experts`: the residency table's entries.  False: nothing was queued and the loan is still out.
    bool start(std::vector<LentEntry> entries, std::vector<const uint8_t*> blobs, size_t n_experts, LoanCopies& copies);

    bool active() const { return state_.active(); }
    size_t size() const { return state_.entries.size(); }
    size_t batches() const { return (size() + kLoanReturnBatch - 1) / kLoanReturnBatch; }

    /// Whether `expert` belongs to the return under way: a round of the main card neither brings it in nor sends it away.
    bool reserves(size_t expert) const { return state_.reserves(expert); }
    const std::vector<uint8_t>& reserved() const { return state_.protected_experts; }   ///< by expert; empty without a return
    /// Writes the slots of the experts still to come back into `residency`, a copy of the table made for a peer card's
    /// round: they are the main card's already.  Taken for misses, the round would bring some in, and their places in RAM
    /// would go to other experts while the return's copies still read them.
    void claim(std::vector<int32_t>& residency) const;

    /// Between two windows, on the serving thread: the experts whose batch has landed become resident in `residency`.  The
    /// first `least` batches are waited for, and none from `most` on is taken.  Returns how many experts came back once the
    /// return is over - all of them, or those that landed before a copy failed (`error`) - and nothing while it goes on.
    std::optional<size_t> take(size_t least, size_t most, std::vector<int32_t>& residency);
    /// What stopped the return that `take` ended; empty: every expert is back.
    const std::string& error() const { return error_; }

    /// Waits for the thread, which ends once nothing it queued still writes a slot.
    void join();

private:
    struct Share;
    void copy_all(const std::vector<const uint8_t*>& blobs);

    LoanReturnState state_;
    LoanCopies* copies_ = nullptr;
    std::thread worker_;
    std::string error_;   // the serving thread's
    std::mutex mu_;       // what the thread tells the serving thread
    std::condition_variable told_;
    size_t marked_ = 0;   // the batches queued with their mark
    bool done_ = false;   // the thread queues nothing more
    std::string copy_error_;
};

}  // namespace basalt::models::qwen4exp::serve
