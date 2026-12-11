// The transport between the cells (docs/implementation.md 3.2, 4, 6.4): T's first half, H,
// the light an out-entry sends on arriving as the in-field of another cell: the
// hand-over across the shared parts and the empty space's table, in one table by global
// entry, with the shares that go to no in-entry.
#pragma once

#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/core/colour.hpp"

namespace bolt {

    // A sparse matrix by rows (rows are all the global entries; an out-entry's row is
    // empty).
    struct SparseRows {
        std::vector<int> start, cols;
        std::vector<Real> vals;
        int rows() const { return start.empty() ? 0 : static_cast<int>(start.size()) - 1; }
    };

    struct Transport {
        // H[in-entry <- out-entry]: the hand-over's values and the table's.
        SparseRows H;
        // By global entry (nonzero on out-entries): the share the empty space's table
        // sends to the sink; and the share no in-entry and no sink takes, 1 less the
        // column's sum less the sink (rounding on a scene whose pieces all exist).
        std::vector<Real> sink, lost;
    };

    Transport make_transport(const AssembledScene& scene);

    // y on the in-entries' places = H x_out (the out-entries' places of x), zero
    // elsewhere in y; y is resized to x's size.
    void apply_transport(const Transport& transport, const std::vector<Colour>& x,
                         std::vector<Colour>& y);

    // The transpose of H by rows of out-entries (for the coarse level's columns).
    SparseRows transposed(const SparseRows& rows, int columns);

}  // namespace bolt
