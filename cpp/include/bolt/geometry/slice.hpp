// The slice of closed triangle meshes by a plane (docs/implementation.md 3, open support),
// in the plane's own coordinates (s, t): X = origin + s eu + t ev.
#pragma once

#include <vector>

#include "bolt/geometry/polygon.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // A plane with its own affine coordinates; eu, ev orthogonal, not necessarily unit.
    struct PlaneCoords {
        Vec3 origin, eu, ev;
        Vec2 coords(Vec3 x) const;
        Vec3 point(Vec2 st) const { return origin + st.x * eu + st.y * ev; }
        Vec3 unit_normal() const { return normalize(cross(eu, ev)); }
    };

    // The oriented section (interior on the left in (s, t)) of one closed mesh by the plane
    // moved by +0 (side > 0) or -0 (side < 0): a vertex within 1e-12 of the plane's extent is
    // on the plane and counts as below the +0 plane and above the -0 plane.
    std::vector<Segment> slice_mesh(const std::vector<Triangle>& triangles, int mesh,
                                    const PlaneCoords& plane, int side);

    // The blocked set of the plane: the points where the inside of a closed mesh lies on both
    // sides (the section at +0 intersected with the section at -0), as convex pieces in
    // (s, t), one mesh after another (two meshes' sets may overlap). A surface lying in the
    // plane blocks nothing.
    ConvexSet blocked_set(const std::vector<Triangle>& triangles, const PlaneCoords& plane);

    // The closed meshes of a triangle list, each its triangles (in their order) and its box
    // (widened by 1e-9 of its size: it only skips a mesh wholly on one side of a plane).
    struct MeshIndex {
        std::vector<int> meshes;
        std::vector<std::vector<Triangle>> triangles;
        std::vector<Vec3> lo, hi;
    };
    MeshIndex mesh_index(const std::vector<Triangle>& triangles);

    // blocked_set from the index: the same answer, a mesh whose box lies wholly on one side
    // of the plane (beyond its tolerance) not sliced.
    ConvexSet blocked_set(const MeshIndex& index, const PlaneCoords& plane);

}  // namespace bolt
