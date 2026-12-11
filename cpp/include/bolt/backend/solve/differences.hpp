// What an entry cannot hold of the solved light (docs/implementation.md 6.2, 6.4): the
// first difference in position and the distance in direction of the lights an entry is
// made of, by global entry, as radiances. A once-after-solve service on the solution
// and the assembly's neighbours and transport; it reads no block of a cell's operator.
#pragma once

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/solve/solution.hpp"

namespace bolt {

    // Fills `d_pos` and `d_dir` of `solution` (by global entry, a channel each) from its
    // `u`, `xu` and `in_field`.
    //
    // OUT-ENTRIES. Lbar_e = u_e / measure. D_pos(e) is the largest |Lbar_n - Lbar_e| over
    // the entries n of the same direction square in the pieces that share an edge with
    // e's piece (the assembly's neighbours of the cell) except the pieces in one leaf
    // (a cut line inside a leaf is not an edge of the light), times 2 w_e / (w_e + w_n)
    // for leaves of widths w (powers of two of the leaf's level; 1 between equal
    // leaves). D_dir(e) = 0: an out-entry is ONE light, because a block of a unified
    // cell does not say which of its columns pass light unchanged (the part of a row
    // whose light keeps its radiance) and which scatter it; a cell that knows makes
    // the distance of its own passing lights a product (not built).
    //
    // IN-ENTRIES (through the hand-over and the empty space's table, H). The entry i is
    // made of the lights of the out-entries o handed to it, each of radiance L_o = u_o /
    // measure_o over the share phi_o = H[i,o] measure_o / measure_i of i's measure, and
    // of the rest of its measure (1 less their shares, at least 0), the sink's and the
    // lamp side's laid light, of radiance laid_i / (rest measure_i) (0 where nothing is
    // laid: the sink's light); then
    //     D_pos(i) = sum phi_o D_pos(o)
    //     D_dir(i) = sum phi_o (D_dir(o) + |L_o - Lbar_i|) + rest |L_rest - Lbar_i|
    // with Lbar_i = in_field_i / measure_i. Laid light on an entry with no rest of
    // measure is part of Lbar_i and of no light (counted in `laid_unplaced` if given).
    // The scatter of the estimate (D_scatter) is not made here: it needs the lamp side's
    // half-difference right-hand side.
    void make_differences(const AssembledScene& scene, FieldSolution& solution,
                          long* laid_unplaced = nullptr);

}  // namespace bolt
