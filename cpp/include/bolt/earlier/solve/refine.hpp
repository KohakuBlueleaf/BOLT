// Which leaves a cell splits (docs/implementation.md 6.3) and the loop build, solve, split:
// r(P) = sum_k D_pos(E_Pk) / sum_k Lbar(E_Pk) over the out-entries of piece P (the light the cell sends through P), the three
// channels summed in both sums; a leaf is split when one of its pieces has r > tau =
// (4/3) e T^2; a child whose r is not below 3/4 of its parent's is at an edge and its
// leaf is frozen.
#pragma once

#include <array>
#include <functional>
#include <vector>

#include "bolt/earlier/field/field_form.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/earlier/solve/entry_errors.hpp"
#include "bolt/earlier/solve/lamp_end.hpp"
#include "bolt/earlier/solve/solve.hpp"

namespace bolt {

    // r(P) for every piece; -1 for a piece through which no light leaves (sum_k Lbar = 0).
    std::vector<Real> piece_ratios(const Interface& itf, const Solution& s,
                                     const EntryErrors& ee);

    // A leaf frozen at an edge: the leaf (as a split request names it) and its ratio
    // r(child piece) / r(parent piece), the largest over its pieces, at least 3/4.
    struct FrozenLeaf {
        LeafSplit leaf;
        Real ratio = 0.0;
    };

    // One round of the loop, as printed: the interface's pieces and entries, F's values,
    // H's (the hand-over and the empty space's table), the solve's rounds; the leaves this
    // round split and froze; by cell, over its pieces through which light leaves: their
    // number, how many are above tau, and the median, 90th centile and largest r; and over
    // the children of the last round's splits: the median and 90th centile of r(child) /
    // r(parent) over the child pieces judged, the child leaves, those frozen and those
    // not frozen with no piece above tau (settled).
    struct RefineRound {
        int round = 0;
        std::size_t pieces = 0, F_values = 0, H_values = 0;
        int entries = 0, solve_rounds = 0, split = 0, frozen = 0;
        struct CellRatios {
            int lit = 0, above = 0;
            Real median = 0.0, p90 = 0.0, largest = 0.0;
            int judged = 0, children = 0, children_frozen = 0, children_settled = 0;
            Real ratio_median = 0.0, ratio_p90 = 0.0;
            // The same median over the children with a neighbour of a coarser leaf, and over
            // the others.
            int judged_coarser = 0;
            Real ratio_coarser = 0.0, ratio_level = 0.0;
        };
        std::vector<CellRatios> cells;
    };

    // The loop's result: the ordered splits, the frozen leaves, the rounds that split, and
    // the products of the last build and solve (made with exactly `splits`).
    struct Refinement {
        std::vector<LeafSplit> splits;
        std::vector<FrozenLeaf> frozen;
        int rounds = 0;
        Interface itf;
        FieldForm ff;
        Transport tr;
        LampEnd le;
        Solution s;
        EntryErrors ee;
    };

    // The loop of 6.3 from the uniform grid: build (interface, field form, hand-over and
    // table, lamp end), solve to numerics().solve_stop, entry errors, ratios; freeze the children at an
    // edge; split; until a round splits nothing or `rounds` rounds have split (the last
    // build and solve is then of all the splits). `report` is called after every solve.
    Refinement refine(const Scene& scene, int n, int K, int l_p, int l_d, int m, int q,
                      int lamp_p, int lamp_d, int env_p, int env_d, Real e, Real T,
                      int rounds, const std::function<void(const RefineRound&)>& report);

}  // namespace bolt
