// The primitive tests on a cell's content: a ray against a triangle, a point in a
// triangle of a face's two coordinates, and a triangle's own frame. Each test counts as
// a content access.
#pragma once

#include <array>

#include "bolt/core/frame.hpp"

namespace bolt {

    // The ray o + t d against the triangle p: true with t if it meets the closed
    // triangle at t > 0 strictly. The test is the plain one in doubles (Moller and
    // Trumbore).
    bool ray_triangle(Vec3 o, Vec3 d, const std::array<Vec3, 3>& p, double& t);

    // True if the point q lies in the closed triangle of the plane with corners c.
    bool point_in_triangle_2d(Vec2 q, const std::array<Vec2, 3>& c);

    // The triangle's frame: t1 along its first edge, m its counter-clockwise unit
    // normal, t2 = m x t1. A function of the triangle alone, so it moves with the
    // triangle.
    Frame triangle_frame(const std::array<Vec3, 3>& p);

    // The triangle's area.
    double triangle_area(const std::array<Vec3, 3>& p);

    // The direction of the square point u with density cos / pi about the frame's m, or
    // about -m (the frame (t1, -t2, -m)) for the back side: the concentric map.
    Vec3 lambert_direction(const Frame& f, bool back, Vec2 u);

    // The point of the triangle p seen from the point x, uniform in the solid angle the
    // triangle subtends at x, at the square point u: Arvo's area-preserving map of the
    // unit square onto a spherical triangle (u.x picks the sub-triangle of area u.x
    // times the whole, u.y the point along the arc from the third vertex), the
    // direction then carried to the triangle's plane. *omega is the solid angle (Van
    // Oosterom and Strackee). False, with *omega 0, when x is not strictly in front of
    // the triangle's front side: in its plane (an edge included: every direction to the
    // triangle then lies in the plane, a solid angle 0) or behind it.
    // *direction, when asked, is the unit direction from x to the point as the map made
    // it (better conditioned near x than the point's own coordinates).
    bool triangle_point_seen(const std::array<Vec3, 3>& p, Vec3 x, Vec2 u, Vec3* point,
                             double* omega, Vec3* direction = nullptr);

    // The point of the triangle at the square point (u, v), uniform in area.
    Vec3 triangle_point(const std::array<Vec3, 3>& p, double u, double v);

}  // namespace bolt
