#include "bolt/geometry/region.hpp"

#include "bolt/core/numerics.hpp"

#include <algorithm>
#include <limits>

namespace bolt {

    namespace {

        constexpr Real INF = std::numeric_limits<Real>::infinity();

        Real half_of(const Region& r, int a) {
            return r.half[a];
        }

        Vec3 as_vec(const Local& l) {
            return {l[0], l[1], l[2]};
        }

        // The point x carried into the plane of face f along the plane's normal.
        Vec3 onto(const RegionPlane& p, Vec3 x) {
            return x - dot(p.normal, x - p.point) * p.normal;
        }

        Vec2 rect_coords(const Region& r, int f, Vec3 x) {
            const RegionFace& rf = r.rectangles[static_cast<std::size_t>(f)];
            const Vec3 q = x - rf.origin;
            return {dot(q, rf.eu) / dot(rf.eu, rf.eu),
                    dot(q, rf.ev) / dot(rf.ev, rf.ev)};
        }

        // Where the ray from x (inside or on the boundary) along d leaves a region of
        // planes: the plane it reaches first moving outward; the point carried into
        // that plane.
        RegionExit plane_exit(const Region& r, const Local& lo, const Local& ld) {
            const Vec3 x = as_vec(lo), d = as_vec(ld);
            RegionExit e;
            e.t = INF;
            for (std::size_t f = 0; f < r.planes.size(); ++f) {
                const RegionPlane& p = r.planes[f];
                const Real along = dot(p.normal, d);
                if (along > 0.0) {
                    const Real t = dot(p.normal, p.point - x) / along;
                    if (t < e.t) {
                        e.t = t;
                        e.face = static_cast<int>(f);
                    }
                }
            }
            e.t = std::max<Real>(e.t, 0.0);
            const Vec3 y =
                onto(r.planes[static_cast<std::size_t>(e.face)], x + e.t * d);
            e.point = {y.x, y.y, y.z};
            e.st = rect_coords(r, e.face, y);
            return e;
        }

        // Where the ray from outside first enters a region of planes, for t > 0
        // strictly.
        bool plane_entry(const Region& r, Vec3 o, Vec3 d, RegionExit& entry) {
            Real t_near = -INF, t_far = INF;
            int face = -1;
            for (std::size_t f = 0; f < r.planes.size(); ++f) {
                const RegionPlane& p = r.planes[f];
                const Real along = dot(p.normal, d);
                const Real beyond = dot(p.normal, o - p.point);
                if (along == 0.0) {
                    if (beyond > 0.0) {
                        return false;
                    }
                    continue;
                }
                const Real t = -beyond / along;
                if (along < 0.0) {
                    if (t > t_near) {
                        t_near = t;
                        face = static_cast<int>(f);
                    }
                } else {
                    t_far = std::min(t_far, t);
                }
            }
            if (face < 0 || !(t_near > 0.0) || !(t_near < t_far)) {
                return false;
            }
            entry.t = t_near;
            entry.face = face;
            const Vec3 y =
                onto(r.planes[static_cast<std::size_t>(face)], o + t_near * d);
            entry.point = {y.x, y.y, y.z};
            entry.st = rect_coords(r, face, y);
            return true;
        }

    }  // namespace

    // A general region's local coordinates are the world's: its faces are its planes.

    Local region_local(const Region& r, Vec3 p) {
        if (!r.is_box()) {
            return {p.x, p.y, p.z};
        }
        const Vec3 q = p - r.centre;
        return {dot(q, r.axis[0]), dot(q, r.axis[1]), dot(q, r.axis[2])};
    }

    Vec3 region_world(const Region& r, const Local& l) {
        if (!r.is_box()) {
            return {l[0], l[1], l[2]};
        }
        return r.centre + l[0] * r.axis[0] + l[1] * r.axis[1] + l[2] * r.axis[2];
    }

    Local region_local_direction(const Region& r, Vec3 d) {
        if (!r.is_box()) {
            return {d.x, d.y, d.z};
        }
        return {dot(d, r.axis[0]), dot(d, r.axis[1]), dot(d, r.axis[2])};
    }

    Vec2 face_coords(const Region& r, int f, const Local& l) {
        if (!r.is_box()) {
            const RegionFace& rf = r.rectangles[static_cast<std::size_t>(f)];
            const Vec3 q = Vec3{l[0], l[1], l[2]} - rf.origin;
            return {dot(q, rf.eu) / dot(rf.eu, rf.eu),
                    dot(q, rf.ev) / dot(rf.ev, rf.ev)};
        }
        const int a = f / 2, b = (a + 1) % 3, c = (a + 2) % 3;
        return {Real((l[b] + half_of(r, b)) / (2.0 * half_of(r, b))),
                Real((l[c] + half_of(r, c)) / (2.0 * half_of(r, c)))};
    }

    Local face_local(const Region& r, int f, Vec2 st) {
        if (!r.is_box()) {
            const Vec3 p = r.rectangles[static_cast<std::size_t>(f)].point(st);
            return {p.x, p.y, p.z};
        }
        const int a = f / 2, b = (a + 1) % 3, c = (a + 2) % 3;
        Local l{};
        l[a] = (f % 2 == 1) ? half_of(r, a) : -half_of(r, a);
        l[b] = (2.0 * st.x - 1.0) * half_of(r, b);
        l[c] = (2.0 * st.y - 1.0) * half_of(r, c);
        return l;
    }

    RegionExit region_exit(const Region& r, const Local& lo, const Local& ld) {
        if (!r.is_box()) {
            return plane_exit(r, lo, ld);
        }
        RegionExit e;
        e.t = INF;
        for (int a = 0; a < 3; ++a) {
            Real t = INF;
            int face = -1;
            if (ld[a] > 0.0) {
                t = (half_of(r, a) - lo[a]) / ld[a];
                face = 2 * a + 1;
            } else if (ld[a] < 0.0) {
                t = (-half_of(r, a) - lo[a]) / ld[a];
                face = 2 * a;
            }
            if (t < e.t) {
                e.t = t;
                e.face = face;
            }
        }
        e.t = std::max<Real>(e.t, 0.0);
        const int a = e.face / 2;
        for (int k = 0; k < 3; ++k) {
            e.point[k] = lo[k] + e.t * ld[k];
        }
        e.point[a] = (e.face % 2 == 1) ? half_of(r, a) : -half_of(r, a);
        e.st = face_coords(r, e.face, e.point);
        return e;
    }

    bool region_entry(const Region& r, Vec3 o, Vec3 d, RegionExit& entry) {
        if (!r.is_box()) {
            return plane_entry(r, o, d, entry);
        }
        const Local lo = region_local(r, o), ld = region_local_direction(r, d);
        Real t_near = -INF, t_far = INF;
        int face = -1;
        for (int a = 0; a < 3; ++a) {
            const Real h = half_of(r, a);
            if (ld[a] == 0.0) {
                if (lo[a] < -h || lo[a] > h) {
                    return false;
                }
                continue;
            }
            Real t0 = (-h - lo[a]) / ld[a], t1 = (h - lo[a]) / ld[a];
            int f0 = 2 * a;
            if (t0 > t1) {
                std::swap(t0, t1);
                f0 = 2 * a + 1;
            }
            if (t0 > t_near) {
                t_near = t0;
                face = f0;
            }
            t_far = std::min(t_far, t1);
        }
        if (face < 0 || !(t_near > 0.0) || !(t_near < t_far)) {
            return false;
        }
        entry.t = t_near;
        entry.face = face;
        const int a = face / 2;
        for (int k = 0; k < 3; ++k) {
            entry.point[k] = lo[k] + t_near * ld[k];
        }
        entry.point[a] = (face % 2 == 1) ? half_of(r, a) : -half_of(r, a);
        entry.st = face_coords(r, face, entry.point);
        return true;
    }

    bool region_contains_strictly(const Region& r, Vec3 p, Real tol) {
        if (!r.is_box()) {
            for (const RegionPlane& q : r.planes) {
                if (!(dot(q.normal, p - q.point) < -tol)) {
                    return false;
                }
            }
            return true;
        }
        const Local l = region_local(r, p);
        for (int a = 0; a < 3; ++a) {
            if (!(std::abs(l[a]) < half_of(r, a) - tol)) {
                return false;
            }
        }
        return true;
    }

    Real region_scale(const Region& r) {
        if (!r.is_box()) {
            Real s = 0.0;
            for (const auto& poly : r.polygons) {
                for (const Vec3& x : poly) {
                    s = std::max(s, length(x - r.centre));
                }
            }
            return s;
        }
        return std::max({r.half.x, r.half.y, r.half.z});
    }

    FacesAcross faces_across(const std::vector<Region>& regions) {
        FacesAcross across(regions.size());
        for (std::size_t a = 0; a < regions.size(); ++a) {
            across[a].resize(static_cast<std::size_t>(regions[a].face_count()));
            for (int f = 0; f < regions[a].face_count(); ++f) {
                const Region::Plane fa = regions[a].plane(f);
                for (std::size_t b = 0; b < regions.size(); ++b) {
                    if (b == a) {
                        continue;
                    }
                    const Real tol =
                        numerics().face_across_distance *
                        std::max(region_scale(regions[a]), region_scale(regions[b]));
                    for (int g = 0; g < regions[b].face_count(); ++g) {
                        const Region::Plane fb = regions[b].plane(g);
                        if (dot(fa.normal, fb.normal) <
                                -1.0 + numerics().face_across_normal &&
                            std::abs(dot(fb.point - fa.point, fa.normal)) <= tol) {
                            across[a][static_cast<std::size_t>(f)].push_back(
                                {static_cast<int>(b), g});
                        }
                    }
                }
            }
        }
        return across;
    }

    Polygon face_polygon_st(const Region& r, int f) {
        if (r.is_box()) {
            return {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
        }
        const RegionFace rf = r.face(f);
        const PlaneCoords pc{rf.origin, rf.eu, rf.ev};
        Polygon p;
        for (const Vec3 x : r.polygon(f)) {
            p.push_back(pc.coords(x));
        }
        return counter_clockwise(std::move(p));
    }

    bool face_holds(const Region& r, int f, Vec2 st) {
        if (st.x < 0.0 || st.x > 1.0 || st.y < 0.0 || st.y > 1.0) {
            return false;
        }
        if (r.is_box()) {
            return true;
        }
        // In the polygon, closed; the sign of its turn taken from its own signed area,
        // so nothing here assumes which way its corners run.
        const std::vector<Vec3>& poly = r.polygons[static_cast<std::size_t>(f)];
        const std::size_t k = poly.size();
        std::vector<Vec2> c(k);
        Real twice = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            c[i] = rect_coords(r, f, poly[i]);
        }
        for (std::size_t i = 0; i < k; ++i) {
            twice += cross(c[i], c[(i + 1) % k]);
        }
        const Real turn = twice > 0.0 ? 1.0 : -1.0;
        for (std::size_t i = 0; i < k; ++i) {
            if (turn * cross(c[(i + 1) % k] - c[i], st - c[i]) < 0.0) {
                return false;
            }
        }
        return true;
    }

    int region_across(const std::vector<Region>& regions, const FacesAcross& across,
                      int r, int f, Vec3 q, int* face, Vec2* st, int* held) {
        int next = -1;
        *held = 0;
        for (const auto& [b, g] :
             across[static_cast<std::size_t>(r)][static_cast<std::size_t>(f)]) {
            const Region& rb = regions[static_cast<std::size_t>(b)];
            const Vec2 c = face_coords(rb, g, region_local(rb, q));
            if (face_holds(rb, g, c)) {
                if ((*held)++ == 0) {
                    next = b;
                    *face = g;
                    *st = c;
                }
            }
        }
        return next;
    }

}  // namespace bolt
