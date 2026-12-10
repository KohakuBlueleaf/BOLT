// The geometry of a unified cell (docs/implementation.md 5.1, 3): its region, a convex
// polyhedron given by its faces, and the cell's own bins on every face, all in the
// cell's own frame. The back end's assembly reads this and the placements and nothing
// else.
#pragma once

#include <array>
#include <vector>

#include "bolt/core/frame.hpp"
#include "bolt/geometry/polygon.hpp"

namespace bolt {

    // The placement of a cell (docs/implementation.md 5.1): the rigid motion that takes
    // the cell's own frame to the world. Geometry and operator are written in the
    // cell's own frame, so a cell moved as a whole keeps both.
    struct Placement {
        // The cell frame's three axes in the world: orthonormal and right-handed (a
        // rotation; no reflection).
        std::array<Vec3, 3> axis{Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0},
                                 Vec3{0.0, 0.0, 1.0}};
        // The world point of the cell frame's origin.
        Vec3 origin{};

        // A direction (or any vector) of the cell's frame, in the world, and back.
        Vec3 to_world_direction(Vec3 d) const {
            return d.x * axis[0] + d.y * axis[1] + d.z * axis[2];
        }
        Vec3 to_local_direction(Vec3 d) const {
            return {dot(d, axis[0]), dot(d, axis[1]), dot(d, axis[2])};
        }
        // A point of the cell's frame, in the world, and back.
        Vec3 to_world(Vec3 p) const { return origin + to_world_direction(p); }
        Vec3 to_local(Vec3 p) const { return to_local_direction(p - origin); }
    };

    // One leaf of a refined grid cell (section 3): at `level` the grid cell is cut into
    // 2^level x 2^level equal cells in the face's axes, (x, y) the leaf's place among
    // them.
    struct GridLeaf {
        int level = 0, x = 0, y = 0;
        bool operator==(const GridLeaf&) const = default;
    };

    // The cell's own position grid on one face.
    struct PositionGrid {
        // Grid cells along the face's first and second axis, over the bounding
        // rectangle of the face's polygon (counts, not lengths).
        int nu = 1, nv = 1;
        // By grid cell (iu + nu * iv): its leaves in depth-first order; empty when no
        // grid cell is split (every grid cell is its own one leaf).
        std::vector<std::vector<GridLeaf>> leaves;
    };

    // One face of the region, with the cell's own bins on it.
    struct FaceGeometry {
        // The face's own axes t1, t2 (unit, in the plane; their hand is not assumed)
        // and its outward unit normal m.
        Frame frame;
        // A point of the face's plane: the origin of its face coordinates.
        Vec3 origin{};
        // The face's planar convex polygon in its face coordinates (a, b) =
        // ((x - origin) . t1, (x - origin) . t2), counter-clockwise in (a, b).
        Polygon polygon;
        // The cell's own position grid on this face.
        PositionGrid grid;
        // The cell's own count of direction squares on this face: K x K squares.
        int K = 1;
        // Where the face lies inside the cell's own opaque content, as convex polygons
        // in the face coordinates (empty: nothing blocks).
        ConvexSet blocked;

        // The point of the cell's frame at face coordinates ab, and the face
        // coordinates of a point of the plane.
        Vec3 point(Vec2 ab) const { return origin + ab.x * frame.t1 + ab.y * frame.t2; }
        Vec2 coords(Vec3 x) const {
            return {dot(x - origin, frame.t1), dot(x - origin, frame.t2)};
        }
    };

    // The region: its faces, in the cell's own order (face index = position here).
    struct CellGeometry {
        std::vector<FaceGeometry> faces;
    };

}  // namespace bolt
