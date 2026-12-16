// Sums of many real terms with a running error (Neumaier's compensated sum), so that a long sum in single precision
// keeps the rounding of one addition and not of every one. No reassociation is allowed on this code (no -ffast-math).
#pragma once

#include <cmath>
#include <mutex>

#include "bolt/core/real.hpp"

namespace bolt {

    // The sum of the terms added; the rounding of each addition is kept in a second sum, and value() is the total.
    class CompensatedSum {
    public:
        void add(Real x) {
            const Real t = total_ + x;
            error_ += std::abs(total_) >= std::abs(x) ? (total_ - t) + x : (x - t) + total_;
            total_ = t;
        }
        void add(const CompensatedSum& other) {
            add(other.total_);
            error_ += other.error_;
        }
        CompensatedSum& operator+=(Real x) {
            add(x);
            return *this;
        }
        Real value() const { return total_ + error_; }

    private:
        Real total_ = 0, error_ = 0;
    };

    // A compensated sum that threads add to at once (a count kept for the report).
    class LockedSum {
    public:
        LockedSum& operator+=(Real x) {
            const std::lock_guard<std::mutex> lock(mutex_);
            sum_.add(x);
            return *this;
        }
        Real value() const {
            const std::lock_guard<std::mutex> lock(mutex_);
            return sum_.value();
        }

    private:
        mutable std::mutex mutex_;
        CompensatedSum sum_;
    };

}  // namespace bolt
