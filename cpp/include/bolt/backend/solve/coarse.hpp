// The coarse level of the two-level iteration on unified cells (docs/implementation.md
// 6.1, 6.4): one unknown for every block of out position pieces, R sums an out-entry's
// value into its block, P gives each entry of a block the share of the block's measure
// that is its own (R P = I); and one unknown for every private set of a cell (the private
// unknowns belong to their cell's coarse space), R summing the set's unknowns and P giving
// each the share 1/count (R P = I). Made once with the operators: the coarse rows R T,
// T = F X (X puts H u on the in-entries and the private values through), made block by
// block as (R F) X, and A_c = I - (R T) P, factored dense, a channel.
//
// A block whose rows cannot be read (APPLY) has no row to sum. The rule (6.4): its
// contribution to A_c is made once by applying the cell's APPLY blocks to the columns of
// X P (one application of all APPLY blocks a coarse unknown), and its contribution to
// R T d at each correction by applying them to X d (one application a correction).
#pragma once

#include <vector>

#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/transport.hpp"

namespace bolt {

    // One unknown a face part: the block size when no power of two keeps the factor's
    // count below eight applications of T.
    constexpr int COARSE_FACE = 0;

    // The coarse block of each piece of the scene's faces for the block size b, and the
    // number of blocks (b = 1: the piece itself; COARSE_FACE: the pieces of one part of
    // a face; else the pieces of one part of a face whose grid cells lie in one b x b
    // block).
    std::vector<int> coarse_blocks(const AssembledScene& scene, int b, int* blocks);

    // The block size by the counts (6.1): the smallest power of two b for which the
    // factorisation's count n_c^3 / 3 (a channel; n_c the blocks and the private sets) is not above eight applications of T
    // (`apply_values`, the values one application touches); COARSE_FACE if none.
    int coarse_block_size(const AssembledScene& scene, Real apply_values, int* unknowns);

    class CoarseLevel {
    public:
        // Throws std::runtime_error when A_c is singular. `ops`, `scene` and `transport`
        // must outlive the object.
        // With a relation (relation.hpp) the operator is the loop's own T = F X with G in
        // F: the rows of the chosen cells' KEPT blocks are left out of R F and G's rows
        // are summed into the blocks of their out-entries (the relation must outlive
        // the object).
        CoarseLevel(const Operators& ops, const AssembledScene& scene,
                    const Transport& transport, int b,
                    const EntryRelation* relation = nullptr, const std::vector<char>* dark = nullptr);

        // u += P A_c^-1 (R T d), d the last plain round's change (by unknown).
        void correct(const std::vector<Colour>& d, std::vector<Colour>& u) const;

        int unknowns() const { return nc_; }
        // Counts of values touched, a channel: the set-up's products (without the
        // factorisation and the APPLY passes) and one correction (without the APPLY
        // pass); and the APPLY passes of the set-up.
        OpCount build_count() const { return build_count_; }
        OpCount correction_count() const { return correction_count_; }
        // The values of the coarse rows R T it holds (the factors of A_c are n_c^2 a channel).
        long row_values() const { return static_cast<long>(rt_.size()); }
        long apply_passes() const { return apply_passes_; }
        bool has_apply() const { return has_apply_; }

    private:
        const Operators& ops_;
        const EntryRelation* relation_ = nullptr;
        const AssembledScene& scene_;
        const Transport& transport_;
        int nc_ = 0;
        bool has_apply_ = false;
        OpCount build_count_ = 0, correction_count_ = 0;
        long apply_passes_ = 0;
        // By global unknown: its coarse unknown (-1 for an in-entry); by coarse unknown: its
        // out-entries (a block's) or private unknowns (a private set's) and the share of the
        // block's measure, or 1/count, each holds.
        std::vector<int> block_of_entry_;
        std::vector<Real> share_of_entry_;
        std::vector<std::vector<int>> entries_;
        // R T: rows coarse unknowns, columns unknowns (out-entries and private unknowns).
        SparseRows RT_;
        std::vector<Colour> rt_;  // R T's values, beside RT_.cols
        std::vector<Real> lu_[3];
        std::vector<int> pivot_[3];
    };

}  // namespace bolt
