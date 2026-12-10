// The empty space's table by geometry (docs/implementation.md 4): free passage between the
// regions' exposed parts, G[in-entry <- out-entry] and sink[out-entry], with
// sum_in G + sink = 1 for every out-entry (TAU), computed without a line.
#pragma once

#include <vector>

#include "bolt/interface/interface.hpp"

namespace bolt {

    struct EmptyTable {
        int q = 0;
        Triplets G;                // rows in-entries, columns out-entries on exposed parts
        std::vector<double> sink;  // by entry: the share of an out-entry that meets nothing
        // By entry: the share that lands on a receiving face where it has no entry (a shared
        // part, a blocked set, a dropped piece): nothing from the empty space can, so this
        // is rounding; reported, never added anywhere.
        std::vector<double> lost;
    };

    // The table with a q x q rule of directions in every square (midpoints in the square's
    // own coordinates, equal shares of its projected solid angle; the squares of the
    // emitting and of the receiving face each in that face's own frame and of its own cell's
    // K; a direction within 1e-12 of a receiving square's interior boundary shared equally
    // by the squares that meet there): for each direction the
    // out-entry's piece is partitioned exactly into the parts whose parallel projection
    // first meets each receiving face, and those by the receiving pieces.
    EmptyTable empty_table(const Interface& itf, int q);

    // The part of the computation for one out-piece and one direction d (d . normal > 0):
    // for each receiving in-entry, the share of the piece's area; and the shares to the
    // sink and lost. Exposed for the checks.
    struct Landing {
        std::vector<int> entries;
        std::vector<double> shares;
        double sink = 0.0, lost = 0.0;
    };
    Landing land(const Interface& itf, int piece, Vec3 d);

}  // namespace bolt
