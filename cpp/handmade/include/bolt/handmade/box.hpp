// A box region as unified geometry and the entries a plain assembly would give it: the
// geometry the hand-written cells stand on, so that the back end can be tested before
// any kind of the front end exists. No cell touches this box (no cut, no blocked set).
#pragma once

#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    // The box [-half, half] in the cell's frame. Face 2 a + 1 has the normal +e_a, face
    // 2 a the normal -e_a; the face's axes are the edges 2 half_(a+1) e_(a+1) and
    // 2 half_(a+2) e_(a+2) from its lowest corner, so (s, t) is [0, 1]^2 (the faces of
    // the minus sides are left-handed). One grid count n: the side of a grid cell is
    // the largest extent of any face over n, a face has max(1, round(extent / side))
    // cells along each axis. The cell's K squares.
    CellGeometry box_geometry(Vec3 half, int n, int K);

    // One piece per grid cell of every face (no leaves), in the order of the faces,
    // then the grid cell iu + nu iv; its group of K x K in-entries and of out-entries;
    // measures and neighbours.
    CellEntries box_entries(const CellGeometry& geometry);

}  // namespace bolt
