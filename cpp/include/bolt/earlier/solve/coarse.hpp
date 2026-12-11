// The coarse level of the two-level iteration (docs/implementation.md 6.1): one unknown for
// every block of out position pieces (the pieces of one face whose grid cells lie in one
// b x b block of the face's grid), the sum of u over its out-entries. R sums an out-entry's
// value into its block's unknown; P gives each entry of a block the share of the block's
// measure that is its own (R P = I). Made once with the operators: the coarse rows R T
// (T = F H, out-entries to out-entries) and A_c = I - (R T) P, factored dense, a channel.
#pragma once

#include <vector>

#include "bolt/backend/interface/interface.hpp"
#include "bolt/earlier/solve/solve.hpp"

namespace bolt {

    // b = FACE_BLOCK: one unknown a face.
    constexpr int FACE_BLOCK = 0;

    // The block of each piece for the block size b, and the number of blocks.
    std::vector<int> coarse_blocks(const Interface& itf, int b, int* blocks);

    // The block size by the counts (6.1): the smallest power of two b for which the
    // factorisation's count n_c^3 / 3 (a channel) is not above eight applications of T
    // (`apply_count`, a channel); one unknown a face if no power of two below the largest
    // grid does. Its n_c in *unknowns.
    int coarse_block_size(const Interface& itf, Real apply_count, int* unknowns);

    class Coarse {
    public:
        // F: rows out-entries, columns in-entries; H: rows in-entries, columns out-entries;
        // b the block size (FACE_BLOCK: a face).
        Coarse(const Interface& itf, const Csr& F, const Csr& H, int b);

        // e_c = A_c^-1 (R T) d, and u += P e_c.
        void correct(const std::vector<Colour>& d, std::vector<Colour>& u) const;

        int unknowns() const { return nc_; }
        // The counts, a channel: the set-up's products that make R T = (R F) H (a nonzero
        // of F each for R F, then each nonzero of R F times the row of H it meets) and A_c
        // (a nonzero of R T each), without the
        // factorisation; and one correction (R T d, the two triangular solves, P e_c).
        Real build_count() const { return build_count_; }
        Real correction_count() const { return correction_count_; }

    private:
        const Interface& itf_;
        int nc_ = 0;
        Real build_count_ = 0.0, correction_count_ = 0.0;
        std::vector<int> block_;  // by piece
        // Each block's out-entries and the share of the block's measure each holds.
        std::vector<std::vector<int>> entries_;
        std::vector<std::vector<Real>> shares_;
        // R T: rows blocks, columns out-entries.
        Csr RT_;
        // A_c's LU factors with partial pivoting, a channel: nc x nc row-major and the
        // pivots.
        std::vector<Real> lu_[3];
        std::vector<int> pivot_[3];
    };

}  // namespace bolt
