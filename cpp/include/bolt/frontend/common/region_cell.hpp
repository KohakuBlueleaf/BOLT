// What the kinds that stand on a convex region share (frontend/analytic, emitter,
// table):
// a region as unified geometry in the cell's own frame, and the questions of geometry a
// ray part asks of it. Geometry alone: no material, no law of any cell.
#pragma once

#include "bolt/scene/types.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    // A region as a cell stands on it: the placement of its own frame (origin at the
    // region's centre, axes the box's own or the world's) and its geometry there.
    struct RegionCell {
        Placement placement;
        CellGeometry geometry;
    };

    // The region (a box or a convex polyhedron) as a RegionCell with n positions and K
    // x K
    // squares. A face's two axes are its bounding rectangle's; its grid cells are the
    // largest extent of any face over n (as for a box). Throws std::invalid_argument
    // for
    // counts below 1 and for box axes that are not right-handed.
    RegionCell region_cell(const Region& region, int n, int K);

    // The length of a straight segment inside the region's open interior (0 for one
    // that
    // only ends on a face, runs in its plane or misses the region).
    Real inside_length(const CellGeometry& geometry, const LineSegment& segment);

    // The region's scale: the largest extent of any face (what a distance is held
    // against), and the least length a segment must have inside the open region to
    // cross
    // it, numerics().region_corner_distance of that scale (a segment that only ends on
    // a
    // face, starts on one or grazes one has rounding's length inside, not a crossing).
    Real region_scale(const CellGeometry& geometry);
    bool crosses_interior(const CellGeometry& geometry, const LineSegment& segment);

    // Whether the point lies in the closed region.
    bool inside_closed(const CellGeometry& geometry, Vec3 p);

    // The segment a kernel gives for a connection from `origin`: along the direction
    // (or to
    // the point), its whole length, and the face and place where it leaves the region.
    LineSegment leaving_segment(const CellGeometry& geometry, Vec3 origin,
                                const Toward& toward);

    // A PASS from the point o (inside the region or on its boundary) along d with
    // weight w
    // to where it leaves the region, at `distance` plus the way; ENDED if it leaves by
    // no
    // face.
    Answer pass_to_exit(const CellGeometry& geometry, Vec3 o, Vec3 d, Colour w,
                        Real distance);

    // A point uniform in the convex polygon (face coordinates) from the number pair u:
    // a
    // fan of triangles chosen by u.x against the cumulative area (u.x rescaled inside),
    // then the area-preserving map of the unit square onto the triangle.
    Vec2 sample_polygon(const Polygon& polygon, Vec2 u);

    // A direction uniform on the unit sphere from the number pair u, and two unit
    // vectors
    // completing m to a frame.
    Vec3 uniform_sphere(Vec2 u);
    Frame frame_about(Vec3 m);

    // A real kept in the 64-bit words of a Handle, and back (the type's own size).
    std::uint64_t pack_real(Real r);
    Real unpack_real(std::uint64_t w);

}  // namespace bolt
