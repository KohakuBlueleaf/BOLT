#include "bolt/geometry/slice.hpp"

#include <algorithm>
#include <cmath>
#include <set>

namespace bolt {

    Vec2 PlaneCoords::coords(Vec3 x) const {
        const Vec3 r = x - origin;
        return {dot(r, eu) / dot(eu, eu), dot(r, ev) / dot(ev, ev)};
    }

    namespace {
        bool before(Vec3 a, Vec3 b) {
            if (a.x != b.x) {
                return a.x < b.x;
            }
            if (a.y != b.y) {
                return a.y < b.y;
            }
            return a.z < b.z;
        }
    }  // namespace

    std::vector<Segment> slice_mesh(const std::vector<Triangle>& triangles, int mesh,
                                    const PlaneCoords& plane, int side) {
        const Vec3 n = plane.unit_normal();
        const double tol = 1e-12 * std::max(length(plane.eu), length(plane.ev));
        auto distance = [&](Vec3 p) {
            const double d = dot(p - plane.origin, n);
            return std::fabs(d) <= tol ? 0.0 : d;
        };
        auto below = [&](double d) { return side > 0 ? d <= 0.0 : d < 0.0; };
        // The crossing of an edge, computed from its end points in one fixed order so that
        // the two triangles of an edge give the same point to the bit.
        auto crossing = [&](Vec3 a, Vec3 b) {
            if (before(b, a)) {
                std::swap(a, b);
            }
            const double da = distance(a), db = distance(b);
            const double t = da / (da - db);
            return plane.coords(a + t * (b - a));
        };
        std::vector<Segment> out;
        for (const Triangle& tri : triangles) {
            if (tri.mesh != mesh) {
                continue;
            }
            bool low[3];
            int n_low = 0;
            for (int i = 0; i < 3; ++i) {
                low[i] = below(distance(tri.p[i]));
                n_low += low[i] ? 1 : 0;
            }
            if (n_low == 0 || n_low == 3) {
                continue;
            }
            Vec2 ends[2];
            int k = 0;
            for (int i = 0; i < 3; ++i) {
                const int j = (i + 1) % 3;
                if (low[i] != low[j]) {
                    ends[k++] = crossing(tri.p[i], tri.p[j]);
                }
            }
            if (ends[0].x == ends[1].x && ends[0].y == ends[1].y) {
                continue;
            }
            // The section's inside lies left of the direction (plane normal) x (mesh normal).
            const Vec3 outward = cross(tri.p[1] - tri.p[0], tri.p[2] - tri.p[0]);
            const Vec3 along = cross(n, outward);
            const Vec3 e = plane.point(ends[1]) - plane.point(ends[0]);
            if (dot(e, along) < 0.0) {
                std::swap(ends[0], ends[1]);
            }
            out.push_back({ends[0], ends[1]});
        }
        return out;
    }

    ConvexSet blocked_set(const std::vector<Triangle>& triangles, const PlaneCoords& plane) {
        std::set<int> meshes;
        for (const Triangle& t : triangles) {
            if (t.mesh >= 0) {
                meshes.insert(t.mesh);
            }
        }
        ConvexSet out;
        for (const int m : meshes) {
            const std::vector<Segment> up = slice_mesh(triangles, m, plane, 1);
            if (up.empty()) {
                continue;
            }
            const std::vector<Segment> down = slice_mesh(triangles, m, plane, -1);
            if (down.empty()) {
                continue;
            }
            ConvexSet both = intersect(trapezoids(up), trapezoids(down));
            for (Polygon& p : both) {
                out.push_back(std::move(p));
            }
        }
        return out;
    }

}  // namespace bolt
