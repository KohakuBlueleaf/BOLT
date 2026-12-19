// Polygons in a plane (docs/implementation.md 3): area, clipping, intersection, difference,
// the half-open point rule. A convex polygon is counter-clockwise; a region that is not
// convex is a list of convex polygons with disjoint interiors. No length is a parameter.
#pragma once

#include <vector>

#include "bolt/core/vec.hpp"

namespace bolt {

    using Polygon = std::vector<Vec2>;
    // A set of the plane as convex polygons with disjoint interiors.
    using ConvexSet = std::vector<Polygon>;

    // The half-plane n . (p - q) >= 0: q a point of its line, n its inward normal (computed
    // about q so that a plane far from the origin loses no digits).
    struct HalfPlane {
        Vec2 n, q;
        Real value(Vec2 p) const { return dot(n, p - q); }
        HalfPlane flipped() const { return {-1.0 * n, q}; }
    };

    // Signed area (shoelace about the first vertex): positive when counter-clockwise.
    Real signed_area(const Polygon& p);
    // Area of a polygon (absolute) and of a set (sum of its polygons).
    Real area(const Polygon& p);
    Real area(const ConvexSet& s);
    // The polygon counter-clockwise (reversed when its signed area is negative).
    Polygon counter_clockwise(Polygon p);
    // The polygon's own size: the longer side of its bounding box (tolerances scale by it).
    Real extent(const Polygon& p);
    void bounds(const Polygon& p, Vec2& lo, Vec2& hi);

    // The half-plane on the left of the directed edge a -> b (the inside of a CCW polygon).
    HalfPlane left_of(Vec2 a, Vec2 b);
    // The polygon with each run of vertices closer than 1e-14 of its extent merged into its
    // first (an edge that short has no direction but rounding); empty if under 3 remain.
    Polygon tidy(Polygon p);
    // Any polygon clipped to a half-plane (Sutherland-Hodgman, one plane), tidied.
    Polygon clip(const Polygon& p, const HalfPlane& h);
    // Any simple polygon clipped by a convex polygon (Sutherland-Hodgman); its area is the
    // area of the intersection.
    Polygon clip_by_convex(const Polygon& p, const Polygon& convex);
    // Convex polygon intersected with a convex polygon: a convex polygon (empty if none).
    Polygon intersect_convex(const Polygon& a, const Polygon& b);
    // Convex polygon minus a convex polygon: convex pieces whose areas sum to the difference;
    // a itself when the two overlap by under 1e-12 of a's area (touching along an edge).
    ConvexSet minus_convex(const Polygon& a, const Polygon& b);
    // Convex sets: intersection, and difference of a set by a set.
    ConvexSet intersect(const ConvexSet& a, const ConvexSet& b);
    ConvexSet minus(const ConvexSet& a, const ConvexSet& b);
    // A region bounded by oriented segments (interior on the left; non-zero winding) as
    // convex trapezoids, by slabs between the segments' end abscissae. The segments must not
    // cross except at end points.
    struct Segment {
        Vec2 a, b;
    };
    ConvexSet trapezoids(const Segment* first, const Segment* last);
    inline ConvexSet trapezoids(const std::vector<Segment>& segments) {
        return trapezoids(segments.data(), segments.data() + segments.size());
    }
    // Any simple polygon as convex pieces (its trapezoids).
    ConvexSet convex_pieces(const Polygon& p);
    // A convex polygon minus a set of simple polygons, as convex pieces.
    ConvexSet minus_polygons(const Polygon& a, const std::vector<Polygon>& holes);

    // A convex set in one canonical form, the same for the same set however it was cut:
    // vertices closer than 1e-12 of a polygon's extent merged; polygons under `drop_below`
    // of area left out; a vertex whose two edges make a sine
    // under 1e-12 (on a line with its neighbours) left out; each polygon counter-clockwise
    // and started at its vertex of least s + g t (g the golden ratio's conjugate, an
    // irrational slope); the polygons ordered by that key of their centroids.
    ConvexSet canonical(const ConvexSet& s, Real drop_below);
    // The key of the canonical first vertex: s + g t.
    Real canonical_key(Vec2 p);
    // The same key of a set's centroid (the polygons' areas as weights): the order of polygons
    // and of pieces that no vertex's rounding can change.
    Real centroid_key(const ConvexSet& s);

    // The connected components of a convex set: two polygons are in one component when they
    // share an edge of positive length (two edges on one line, to 1e-12 of the set's extent,
    // overlapping along it by more than 1e-12 of the set's extent); in the order of their
    // polygons' first appearance.
    std::vector<ConvexSet> components(const ConvexSet& s);

    // The half-open rule: p belongs to the convex polygon if it is inside, or on an edge that
    // the point p + (eps, eps * eta), eps >> eta > 0 infinitesimal, would put inside. A point
    // of a plane tiled by convex polygons with matching edges belongs to exactly one.
    bool holds_half_open(const Polygon& convex, Vec2 p);
    // The smallest signed distance from p to the polygon's edge lines over its extent:
    // positive inside, negative outside (to settle a point that rounding left on no tile).
    Real inside_margin(const Polygon& convex, Vec2 p);

}  // namespace bolt
