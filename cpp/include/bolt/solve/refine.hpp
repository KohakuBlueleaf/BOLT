// Which leaves a cell splits (docs/implementation.md 6.3) and the loop build, solve, split:
// r(P) = sum_k D_pos(E_Pk) / sum_k Lbar(E_Pk) over the in-entries of piece P, the three
// channels summed in both sums; a leaf is split when one of its pieces has r > tau =
// (4/3) e T^2; a child whose r is not below 3/4 of its parent's is at an edge and its
// leaf is frozen.
#pragma once

#include <array>
#include <functional>
#include <vector>

#include "bolt/field/field_form.hpp"
#include "bolt/interface/interface.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/solve/entry_errors.hpp"
#include "bolt/solve/lamp_end.hpp"
#include "bolt/solve/solve.hpp"

namespace bolt {

    // r(P) for every piece; -1 for a piece through which no light enters (sum_k Lbar = 0).
    std::vector<double> piece_ratios(const Interface& itf, const Solution& s,
                                     const EntryErrors& ee);

    // A leaf frozen at an edge: the leaf (as a split request names it) and its ratio
    // r(child piece) / r(parent piece), the largest over its pieces, at least 3/4.
    struct FrozenLeaf {
        LeafSplit leaf;
        double ratio = 0.0;
    };

    // One round of the loop, as printed: the interface's pieces and entries, F's values,
    // H's (the hand-over and the empty space's table), the solve's rounds; the leaves this
    // round split and froze; by cell, over its pieces through which light enters: their
    // number, and the median, 90th centile and largest r.
    struct RefineRound {
        int round = 0;
        std::size_t pieces = 0, F_values = 0, H_values = 0;
        int entries = 0, solve_rounds = 0, split = 0, frozen = 0;
        struct CellRatios {
            int lit = 0, above = 0;
            double median = 0.0, p90 = 0.0, largest = 0.0;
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
    // table, lamp end), solve to 1e-12, entry errors, ratios; freeze the children at an
    // edge; split; until a round splits nothing or `rounds` rounds have split (the last
    // build and solve is then of all the splits). `report` is called after every solve.
    Refinement refine(const Scene& scene, int n, int K, int l_p, int l_d, int m, int q,
                      int lamp_p, int lamp_d, int env_p, int env_d, double e, double T,
                      int rounds, const std::function<void(const RefineRound&)>& report);

}  // namespace bolt
