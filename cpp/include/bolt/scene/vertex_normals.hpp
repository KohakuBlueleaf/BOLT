// Vertex normals for smooth shading (docs/implementation.md 13.4).
#pragma once

#include "bolt/scene/types.hpp"

namespace bolt {

    // Gives every triangle of closed mesh `mesh` a normal at each corner: the normalised sum
    // of the area-weighted face normals of the triangles of the mesh that share that corner's
    // position and whose own face normal makes an angle of at most `crease_degrees` with this
    // triangle's (a ball's all, a cylinder's side but not its caps at 60 degrees). A corner
    // of a triangle alone in its crease keeps the face normal. Positions are taken as equal
    // when their coordinates are.
    void smooth_shade(Scene& scene, int mesh, Real crease_degrees);

}  // namespace bolt
