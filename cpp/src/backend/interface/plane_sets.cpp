#include "plane_sets.hpp"

#include <algorithm>
#include <cmath>

namespace bolt {

    // A set in the coordinates of plane `from` carried to those of plane `to` (the same
    // plane): an affine map, counter-clockwise again.
    ConvexSet carry(const ConvexSet& s, const PlaneCoords& from, const PlaneCoords& to) {
        ConvexSet out;
        out.reserve(s.size());
        for (const Polygon& p : s) {
            Polygon q;
            q.reserve(p.size());
            for (const Vec2 v : p) {
                q.push_back(to.coords(from.point(v)));
            }
            out.push_back(counter_clockwise(std::move(q)));
        }
        return out;
    }

    void set_bounds(const ConvexSet& s, Vec2& lo, Vec2& hi) {
        lo = {INFINITY, INFINITY};
        hi = {-INFINITY, -INFINITY};
        for (const Polygon& p : s) {
            Vec2 a, b;
            bounds(p, a, b);
            lo = {std::min(lo.x, a.x), std::min(lo.y, a.y)};
            hi = {std::max(hi.x, b.x), std::max(hi.y, b.y)};
        }
    }

}  // namespace bolt
