// Regions as convex polyhedra (docs/implementation.md 1.1): a region made from its
// faces, each face's polygon its plane clipped by the other planes; and helpers for the
// usual shapes. A box given as a box (scene/types.hpp) keeps every member it always
// had.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "bolt/scene/types.hpp"

namespace bolt {

    // The region of the faces `planes`: each face's polygon (its plane clipped by the
    // other planes: the corners where three planes meet that no plane leaves outside,
    // ordered counter-clockwise about the normal from the lowest then leftmost corner
    // in the face's own axes), its bounding rectangle in its own axes, the centre (the
    // mean of the corners). Throws std::invalid_argument, saying which: a normal or u
    // not a unit vector, a u not in its plane, a plane that leaves no polygon of
    // positive area, planes that enclose no volume (fewer than four, or faces that do
    // not close).
    Region make_region(const std::string& name, std::vector<RegionPlane> planes);

    // The six faces of a box in its order (face 2a + 1 along +axis[a], 2a along
    // -axis[a]), with its own axes (u = axis[(a + 1) % 3]).
    std::vector<RegionPlane> box_planes(const Region& box);

    // The prism over the convex polygon `base` (counter-clockwise about `up`, in a
    // plane across up) to the height `height` along up: the bottom face, the top face,
    // one face an edge (u along the edge).
    Region prism_region(const std::string& name, const std::vector<Vec3>& base, Vec3 up,
                        double height);

    // The box with planes cut off it: each cut a plane (outward unit normal, a point);
    // its u is the box's axis least along the normal, made orthogonal to it. With no
    // cut, the box's six faces as a general region.
    Region cut_box_region(const Region& box,
                          const std::vector<std::pair<Vec3, Vec3>>& cuts);

}  // namespace bolt
