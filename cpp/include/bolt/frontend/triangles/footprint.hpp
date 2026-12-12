// The in-plane footprint of a cell's faces (docs/implementation.md 3, open support; 5.1,
// geometry): where the cell's own triangles lie in a face's plane. This is the front end's
// side of the assembly: the owned pieces that lie in a face are the cell's surface there.
#pragma once

#include <vector>

#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // By face of `region`: the polygons (in the face's (s, t), within the face's polygon) of
    // the pieces the cell owns that lie in that face's plane (Piece::face), the surfaces
    // that look out of the cell and lie just inside it (section 2).
    std::vector<ConvexSet> footprints(const std::vector<Piece>& pieces, const Region& region);

}  // namespace bolt
