// Ownership (A4, docs/implementation.md 2): every triangle clipped by the regions, each
// piece owned by one cell; a surface in a face's plane belongs to the cell its front
// side looks out of.
#pragma once

#include <array>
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
        // corners in that face's two coordinates.
        int face = -1;
        std::array<Vec2, 3> st{};
        double area = 0.0;
    };

    struct Ownership {
        // The pieces of each region's cell, in the order of the scene's regions.
        std::vector<std::vector<Piece>> cells;
        // Per triangle: the area its pieces own, its own area, the area of slivers
        // dropped.
        std::vector<double> owned_area, area, dropped_area;
    };

    // The pieces of every triangle in every region, by exact clipping with the region's
    // planes. Throws std::runtime_error for a two-sided surface lying in a face's
    // plane.
    Ownership own_scene(const Scene& scene);

    // The plane number of every triangle: triangles whose corners lie in one plane (to
    // 1e-12 of the scene's extent) share it.
    std::vector<int> plane_groups(const Scene& scene);

    // The face of region r whose plane holds the triangle p and that p looks out of, or
    // -1.
    int face_lying_in(const Region& r, const std::array<Vec3, 3>& p);

    // How many cells own the point p of triangle i by the rules of section 2 (the owner
    // in *owner); -1 when p lies on a region's boundary that the triangle crosses (a
    // null set).
    int point_owner_count(const Scene& scene, int i, Vec3 p, int* owner);

}  // namespace bolt
