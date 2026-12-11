// The geometry of a unified cell from a convex region (private to frontend/medium): its
// faces in the frame whose origin is the region's centre and whose axes are the world's,
// each with its own axes, polygon and position grid; nothing is blocked.
#pragma once

#include "bolt/geometry/convex_region.hpp"
#include "bolt/unified/geometry.hpp"

namespace bolt {

    namespace medium_detail {

        // One grid count n: the side of a grid cell is the largest edge of any face's
        // bounding rectangle over n, and a face has max(1, round(edge / side)) cells
        // along each axis; the cell's K squares.
        CellGeometry region_geometry(const Region& region, int n, int K);

    }  // namespace medium_detail

}  // namespace bolt
