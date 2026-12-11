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

    // One face of the region, with the cell's own bins on it. Its face coordinates are
    // the program's one form (the PlaneCoords of the assembly): a point is origin + s
    // eu + t ev, with eu and ev two orthogonal in-plane vectors of any length (the
    // face's own two axes, specification 3.1; unit vectors give metric coordinates, a
    // box's full edges the [0, 1]^2 a box always had).
    struct FaceGeometry {
        // A point of the face's plane and the face's two axes (orthogonal, any length).
        Vec3 origin{};
        Vec3 eu{}, ev{};
        // The hand of (eu, ev, outward normal): +1 right-handed (the normal is the unit
        // vector of eu x ev), -1 left-handed (the normal is its opposite). Nothing may
        // depend on it (specification 1.1).
        int hand = 1;
        // The face's planar convex polygon in (s, t), counter-clockwise in (s, t).
        Polygon polygon;
        // The cell's own position grid on this face.
        PositionGrid grid;
        // Where the face lies inside the cell's own opaque content, as convex polygons
        // in (s, t) (empty: nothing blocks).
        ConvexSet blocked;
        // The regions of the face over which the cell's operator at this face is one thing
        // (section 3, pieces and what lies on both sides of the face): each a set of convex
        // polygons in (s, t) inside the face's polygon, the regions of overlapping no area.
        // What is left of the face is one more region (the complement). A piece never spans
        // the boundary of a region. Empty (the default): the face is one region. A region is
        // not removed from the open support (`blocked` is).
        std::vector<ConvexSet> regions;

        // The outward unit normal, and the face's frame (the unit vectors of eu and ev
        // and the normal): the frame of its direction squares.
        Vec3 normal() const {
            return static_cast<Real>(hand) * normalize(cross(eu, ev));
        }
        Frame frame() const { return {normalize(eu), normalize(ev), normal()}; }
        // The area of one unit of (s, t): |eu| |ev|.
        Real scale() const { return length(eu) * length(ev); }
        // The point of the cell's frame at face coordinates st, and the face
        // coordinates of a point of the plane.
        Vec3 point(Vec2 st) const { return origin + st.x * eu + st.y * ev; }
        Vec2 coords(Vec3 x) const {
            const Vec3 r = x - origin;
            return {dot(r, eu) / dot(eu, eu), dot(r, ev) / dot(ev, ev)};
        }
    };

    // The region: its faces, in the cell's own order (face index = position here), and
    // the cell's own count K of direction squares (K x K on every face of the cell).
    struct CellGeometry {
        std::vector<FaceGeometry> faces;
        int K = 1;

        // A cell with no face has no region of its own: it is the complement of the
        // other cells' regions (the empty space); it has no pieces and no entries.
        bool has_region() const { return !faces.empty(); }
    };

    // Where a line leaves the region.
    struct RayExit {
        // The distance along the line (negative by rounding when the point lies on the
        // face it leaves by), the face, its face coordinates and the point.
        Real distance = 0.0;
        int face = -1;
        Vec2 st;
        Vec3 point{};
    };

    // Where the line from the point o (inside the region or on its boundary) along d
    // leaves it: the face whose plane it reaches first moving outward; false if it
    // leaves by none. The exit point is computed on that face's plane.
    bool ray_exit(const CellGeometry& geometry, Vec3 o, Vec3 d, RayExit& out);

}  // namespace bolt
