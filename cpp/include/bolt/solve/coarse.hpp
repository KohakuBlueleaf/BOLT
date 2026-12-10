// The coarse level of the two-level iteration (docs/implementation.md 6.1): one unknown for
// every position piece, the sum of u over its out-entries' squares. R sums an out-entry's
// value into its piece's unknown; P gives each square of a piece the same share of it
// (R P = I). Made once with the operators: the coarse rows R T (T = F H, out-entries to
// out-entries) and A_c = I - (R T) P, factored dense, a channel.
#pragma once

#include <vector>

#include "bolt/interface/interface.hpp"
#include "bolt/solve/solve.hpp"

namespace bolt {

    class Coarse {
    public:
        // F: rows out-entries, columns in-entries; H: rows in-entries, columns out-entries.
        Coarse(const Interface& itf, const Csr& F, const Csr& H);

        // e_c = A_c^-1 (R T) d, and u += P e_c.
        void correct(const std::vector<Colour>& d, std::vector<Colour>& u) const;

        int unknowns() const { return np_; }

    private:
        const Interface& itf_;
        int np_ = 0;
        // R T: rows pieces, columns out-entries.
        Csr RT_;
        // A_c's LU factors with partial pivoting, a channel: np x np row-major and the
        // pivots.
        std::vector<double> lu_[3];
        std::vector<int> pivot_[3];
    };

}  // namespace bolt
