// The blocked set of a cell's faces (docs/implementation.md 3, open support; 5.1, geometry):
// where each face of a region lies inside the opaque content of the scene's closed meshes.
// This is the front end's side of the assembly: the meshes are sliced here, and the
// assembly takes the result as the cell's own.
#pragma once

#include <vector>

#include "bolt/geometry/slice.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // By face of `region`: the cross-section of the closed meshes by the face's plane
    // (blocked_set), in the face's (s, t), within the face's polygon.
    std::vector<ConvexSet> blocked_sets(const MeshIndex& meshes, const Region& region);
    // The same from the scene's triangles.
    std::vector<ConvexSet> blocked_sets(const Scene& scene, const Region& region);

}  // namespace bolt
