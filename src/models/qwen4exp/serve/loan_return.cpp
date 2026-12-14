// src/models/qwen4exp/serve/loan_return.cpp - see loan_return.hpp.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "loan_return.hpp"

#include <algorithm>
#include <system_error>
#include <utility>

namespace basalt::models::qwen4exp::serve {

// What the state machine (LoanReturnState::finish) asks of the copies, within the share of one `take`.
struct LoanReturn::Share {
    LoanReturn& r;
    size_t least, most;

    bool failed() const {
        if (!r.error_.empty()) return true;
        std::lock_guard<std::mutex> lock(r.mu_);
        return r.done_ && !r.copy_error_.empty();
    }

    LoanEvent query(size_t batch) {
        if (batch >= most) return LoanEvent::Pending;
        const bool wait = batch < least;
        {
            std::unique_lock<std::mutex> lock(r.mu_);
            if (wait) r.told_.wait(lock, [&] { return r.marked_ > batch || r.done_; });
            if (r.marked_ <= batch) return r.done_ ? LoanEvent::Failed : LoanEvent::Pending;
        }
        const LoanEvent status = !wait ? r.copies_->landed(batch, r.error_)
                                 : r.copies_->wait(batch, r.error_) ? LoanEvent::Landed : LoanEvent::Failed;
        if (status == LoanEvent::Landed && batch + 1 == r.batches()) join();   // the thread reads the entries this batch ends
        return status;
    }

    void join() { r.join(); }
};

bool LoanReturn::start(std::vector<LentEntry> entries, std::vector<const uint8_t*> blobs, size_t n_experts,
                       LoanCopies& copies) {
    if (active() || entries.empty() || blobs.size() != entries.size()) return false;
    join();
    copies_ = &copies;
    error_.clear();
    copy_error_.clear();
    marked_ = 0;
    done_ = false;
    state_.begin(std::move(entries), n_experts);
    try {
        worker_ = std::thread([this, from = std::move(blobs)] { copy_all(from); });
    } catch (const std::system_error&) {
        state_.clear();
        return false;
    }
    return true;
}

void LoanReturn::copy_all(const std::vector<const uint8_t*>& blobs) {
    const std::vector<LentEntry>& entries = state_.entries;   // not changed before the thread is joined
    std::string err;
    bool ok = copies_->attach(err);
    size_t batch = 0;
    for (size_t first = 0; ok && first < entries.size(); ++batch) {
        const size_t last = loan_return_batch_end(first, entries.size());
        for (; ok && first < last; ++first) ok = copies_->copy(entries[first], blobs[first], err);
        ok = ok && copies_->mark(batch, err);
        if (!ok) break;
        {
            std::lock_guard<std::mutex> lock(mu_);
            marked_ = batch + 1;
        }
        told_.notify_one();
        if (batch + 1 >= kLoanBatchesAhead) ok = copies_->wait(batch + 1 - kLoanBatchesAhead, err);
    }
    if (ok) ok = copies_->wait(batch - 1, err);
    if (!ok) copies_->drain();   // no copy may still run into a slot that the next read lends
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!ok) copy_error_ = err.empty() ? "a copy failed" : err;
        done_ = true;
    }
    told_.notify_one();
}

void LoanReturn::claim(std::vector<int32_t>& residency) const {
    publish_loan_return(state_.entries, state_.published, state_.entries.size(), residency);
}

std::optional<size_t> LoanReturn::take(size_t least, size_t most, std::vector<int32_t>& residency) {
    if (!active()) return std::nullopt;
    const size_t all = batches();
    Share share{*this, std::min(least, all), std::min(most, all)};
    // the windows' tables follow `residency` by themselves: nothing to upload here
    const std::optional<size_t> back = state_.finish(least >= all, share, residency, [] { return true; });
    if (back && error_.empty()) error_ = copy_error_;   // (the thread has ended)
    return back;
}

void LoanReturn::join() {
    if (worker_.joinable()) worker_.join();
}

}  // namespace basalt::models::qwen4exp::serve
