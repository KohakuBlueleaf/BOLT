// Rays against regions: a region's local coordinates, its faces' two coordinates, where
// a ray leaves a region from inside and where it enters one from outside.
#pragma once

#include <array>
#include <utility>
#include <vector>

#include "bolt/geometry/convex_region.hpp"
#include "bolt/geometry/plane.hpp"
#include "bolt/geometry/polygon.hpp"

namespace bolt {

    using Local = std::array<Real, 3>;

    // The coordinates of p along the region's three axes, about its centre.
    Local region_local(const Region& r, Vec3 p);

    // The world point of local coordinates.
    Vec3 region_world(const Region& r, const Local& l);

    // The local components of a direction.
    Local region_local_direction(const Region& r, Vec3 d);

    // The two coordinates (s, t) in [0, 1]^2 of face f (as Region::face) of a local
    // point.
    Vec2 face_coords(const Region& r, int f, const Local& l);

    // The local point of face f at the face coordinates st: exactly on the face's
    // plane.
    Local face_local(const Region& r, int f, Vec2 st);

    // Where a ray, at a local point inside the region or on its boundary, leaves it.
    struct RegionExit {
        Real t = 0.0;
        int face = -1;
        Vec2 st;
        Local point{};
    };

    // The exit of the ray from local point lo along local direction ld: the face whose
    // plane it reaches first moving outward; the exit point lies exactly in that face's
    // plane.
    RegionExit region_exit(const Region& r, const Local& lo, const Local& ld);

    // Where a ray from outside first enters the region, for t > 0 strictly: false if it
    // does not (or only touches it).
    bool region_entry(const Region& r, Vec3 o, Vec3 d, RegionExit& entry);

    // True if p lies strictly inside the region (every plane at more than tol, a
    // length).
    bool region_contains_strictly(const Region& r, Vec3 p, Real tol);

    // The region's largest half-extent: the scale its tolerances are taken against.
    Real region_scale(const Region& r);

    // Per region and face: the (region, face) pairs whose face lies in the same plane
    // (to face_across_distance of the larger region's scale) with the opposite normal.
    using FacesAcross = std::vector<std::vector<std::vector<std::pair<int, int>>>>;
    FacesAcross faces_across(const std::vector<Region>& regions);

    // Face f's polygon in its own (s, t) (the coordinates of its bounding rectangle),
    // counter-clockwise there: the unit square for a box's face.
    Polygon face_polygon_st(const Region& r, int f);

    // True if the face coordinates st of face f lie on its polygon (closed): for a box
    // its whole rectangle, for a general region its polygon within the bounding
    // rectangle.
    bool face_holds(const Region& r, int f, Vec2 st);

    // The region on the other side of face f of region r at its point q: the first
    // region across whose coplanar face holds q (closed in its two coordinates), its
    // face and the coordinates there; -1 when none does (the empty space). *held counts
    // the faces that do.
    int region_across(const std::vector<Region>& regions, const FacesAcross& across, int r, int f, Vec3 q, int* face,
                      Vec2* st, int* held);

}  // namespace bolt
