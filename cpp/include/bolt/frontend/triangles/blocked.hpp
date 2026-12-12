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

    // Where a face of a region lies inside a transmitting closed mesh (a glass body): the
    // mesh's cross-section by the face's plane in the face's (s, t), and the material that
    // gives the body its volume (the mesh's first transmitting triangle's).
    struct BodySection {
        ConvexSet section;
        int material = 0;
    };

    // By face of `region`, the sections of the transmitting closed meshes that reach the
    // face (a mesh wholly on one side of its plane is left out). A line that enters by the face
    // inside such a section is inside that body (its Beer-Lambert volume goes with it across
    // the cell).
    std::vector<std::vector<BodySection>> body_sections(const Scene& scene,
                                                        const MeshIndex& meshes,
                                                        const Region& region);

}  // namespace bolt
