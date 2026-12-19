// Ownership (A4, docs/implementation.md 2): every triangle clipped by the regions, each
// piece owned by one cell; a surface in a face's plane belongs to the cell its front
// side looks out of.
#pragma once

#include <array>
#include <functional>
#include <vector>

#include "bolt/core/frame.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // A piece of one triangle owned by one cell, with its parent's frame and material.
    struct Piece {
        int triangle = -1;
        std::array<Vec3, 3> p;
        Frame frame;
        int material = 0;
        bool two_sided = false;
        int mesh = -1;
        // The plane the parent lies in: triangles of one plane share the number.
        int plane = -1;
        // The face of the region the piece lies in, looking out of it, or -1; its
        // corners in that face's two coordinates. The piece's `frame` and corner order
        // always agree (its front is the side its counter-clockwise normal looks out of):
        // the back of a two-sided surface that lies in a face is a piece of its own, its
        // corners 1 and 2 swapped, one-sided.
        int face = -1;
        std::array<Vec2, 3> st{};
        // A piece of a TWO-SIDED triangle lying in a face (face >= 0) whose other side (the side that faces this
        // cell's interior) is owned by the cell across: that side's piece is the neighbour's (section 2: a two-sided
        // surface in a face is two one-sided surfaces, one for each cell). A line that reaches the face from inside
        // meets nothing of this piece here: it leaves, and the cell across meets the side it owns at distance 0. False
        // for every other piece, and for a two-sided surface whose other side has no cell across (then the cell's own
        // answer for it is as for any back).
        bool back_across = false;
        Real area = 0.0;
    };

    struct Ownership {
        // The pieces of each region's cell, in the order of the scene's regions.
        std::vector<std::vector<Piece>> cells;
        // Per triangle: the area its pieces own, its own area, the area of slivers
        // dropped.
        std::vector<Real> owned_area, area, dropped_area;
        // The area of surface that no cell owns (strips of a triangle outside every
        // region, below UNOWNED_SHARE of it: more is refused by own_scene).
        Real unowned_area = 0.0;
    };

    // Refuses a scene the specification does not admit (std::invalid_argument, saying
    // why): an albedo outside [0, 1) in a channel (docs/implementation.md 1), or two
    // triangles of one plane facing the same way that overlap with a positive area (one
    // surface given twice, section 2).
    void refuse_invalid(const Scene& scene);

    // Refuses a scene with two regions whose interiors intersect in a positive volume
    // (std::invalid_argument naming both): every surface point has one owner, and two
    // intersecting volumes are not a legal framing. Regions that touch in a face are legal.
    void refuse_overlapping_regions(const Scene& scene);

    // The pieces of every triangle in every region, by exact clipping with the region's
    // planes (after refuse_overlapping_regions). Refuses (std::invalid_argument, naming the
    // triangle and the region face) a scene with a triangle of which more than
    // UNOWNED_SHARE (1e-3) of the area no cell owns: a surface in the empty space, or one
    // that lies in a region's face and looks INTO the region where no region lies across
    // (it belongs to the cell across, the empty space, which owns none: section 2, A3).
    // A two-sided surface lying in a face's plane is two one-sided surfaces: the
    // cell each side looks out of owns that side (a piece whose corners are turned over
    // where it is the back), after the clipping to the region.
    // `grouper`, when given, makes the plane numbers (plane_groups') elsewhere; where it returns false, the threads
    // here do.
    using PlaneGrouper = std::function<bool(const Scene&, std::vector<int>&)>;
    Ownership own_scene(const Scene& scene, const PlaneGrouper& grouper = {});

    // The plane number of every triangle: triangles whose corners lie in one plane (to
    // plane_group_distance of the scene's extent) share it.
    std::vector<int> plane_groups(const Scene& scene);

    // The face of region r whose plane holds the triangle p and that p looks out of, or
    // -1.
    int face_lying_in(const Region& r, const std::array<Vec3, 3>& p);
    // The same for region `region` of the scene, with the plane of the face it shares with the cell across (one plane
    // for both cells: they reach the same answer, which own_scene's classification is): what a caller that holds the
    // scene asks.
    int face_lying_in(const Scene& scene, int region, const std::array<Vec3, 3>& p);

    // How many cells own the point p of triangle i by the rules of section 2 (the owner
    // in *owner); -1 when p lies on a region's boundary that the triangle crosses (a
    // null set).
    int point_owner_count(const Scene& scene, int i, Vec3 p, int* owner);

}  // namespace bolt
