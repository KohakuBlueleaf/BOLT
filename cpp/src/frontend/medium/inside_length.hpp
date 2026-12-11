// The length of a straight segment that lies inside a cell's region (private to
// frontend/medium).
#pragma once

#include "bolt/unified/geometry.hpp"
#include "bolt/unified/ray_part.hpp"

namespace bolt {

    namespace medium_detail {

        // The whole segment (from its origin along its unit direction for its length,
        // infinite for a ray to infinity), however far outside the region it starts or
        // ends, clipped by the planes of the region's faces: the part inside. 0 for a
        // segment that misses the region, only ends on a face or runs in its plane.
        Real inside_length(const CellGeometry& geometry, const LineSegment& segment);

    }  // namespace medium_detail

}  // namespace bolt
