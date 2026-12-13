// Sets of polygons in a face's (s, t), as the assembly's stages and the hand-over use them.
// Private to backend/interface.
#pragma once

#include "bolt/geometry/plane.hpp"
#include "bolt/geometry/polygon.hpp"

namespace bolt {

    // A set in the coordinates of plane `from` carried to those of plane `to` (the same
    // plane): an affine map, counter-clockwise again.
    ConvexSet carry(const ConvexSet& s, const PlaneCoords& from, const PlaneCoords& to);

    // A set with its polygons joined where two share a whole edge and their union is convex
    // (a vertex within `canonical_collinear` of the line through its neighbours is on that
    // line and left out; a vertex farther inside the union than that makes it not convex);
    // the same area, fewer polygons. A class of the open support is cut by the footprints'
    // triangles and the grid, not by their edges: a triangulation is not geometry.
    ConvexSet merge_convex(ConvexSet s);

    // The bounding box of a set.
    void set_bounds(const ConvexSet& s, Vec2& lo, Vec2& hi);

    // The area of one unit of a face's (s, t): |eu| |ev|.
    inline Real face_scale(const PlaneCoords& pc) {
        return length(pc.eu) * length(pc.ev);
    }

    inline bool boxes_overlap(Vec2 alo, Vec2 ahi, Vec2 blo, Vec2 bhi) {
        return alo.x <= bhi.x && blo.x <= ahi.x && alo.y <= bhi.y && blo.y <= ahi.y;
    }

}  // namespace bolt
