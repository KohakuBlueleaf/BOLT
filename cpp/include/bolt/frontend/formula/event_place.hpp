// Where an event of the cell's content is (private to the frontends: the kind of cell that owns the handles
// says it, the formula kind reads it): the piece, the side, the point and the two normals of the surface
// event a handle names. The handle is the cell's own opaque record; this decodes it.
#pragma once

#include <functional>

#include "bolt/core/vec.hpp"
#include "bolt/unified/ray_part.hpp"

namespace bolt {

    struct EventPlace {
        // The index of the piece in the cell's pieces, whether the line met its back, the point (the cell's
        // frame) and the unit direction the line arrived along.
        int piece = -1;
        bool back = false;
        Vec3 point{}, along{};
        // The unit normal of the side met and the unit normal the law's cosine uses at the point
        // (the same vector for a flat surface); `shaded`: the law's normal comes from interpolated
        // normals or a normal map.
        Vec3 geometric_normal{}, law_normal{};
        bool shaded = false;
    };

    // True where the handle is the record of a surface event of the cell (false: a collision in a medium).
    using EventPlaceFn = std::function<bool(const Handle&, EventPlace*)>;

}  // namespace bolt
