#include "bolt/frontend/common/region_cell.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/geometry/region.hpp"

namespace bolt {

    RegionCell region_cell(const Region& region, int n, int K) {
        if (n < 1 || K < 1) {
            throw std::invalid_argument("region cell: n and K are counts of 1 or more");
        }
        RegionCell out;
        if (region.is_box()) {
            const auto& a = region.axis;
            if (!(dot(cross(a[0], a[1]), a[2]) > 0.0)) {
                throw std::invalid_argument("region cell: the box's axes are not "
                                            "right-handed");
            }
            out.placement.axis = a;
        }
        out.placement.origin = region.centre;
        const int faces = region.face_count();
        Real largest = 0.0;
        for (int f = 0; f < faces; ++f) {
            const RegionFace rf = region.face(f);
            largest = std::max({largest, length(rf.eu), length(rf.ev)});
        }
        const Real side = largest / n;
        out.geometry.K = K;
        for (int f = 0; f < faces; ++f) {
            const RegionFace rf = region.face(f);
            FaceGeometry g;
            g.origin = out.placement.to_local(rf.origin);
            g.eu = out.placement.to_local_direction(rf.eu);
            g.ev = out.placement.to_local_direction(rf.ev);
            const Vec3 normal = out.placement.to_local_direction(rf.normal);
            g.hand = dot(cross(g.eu, g.ev), normal) > 0.0 ? 1 : -1;
            g.polygon = face_polygon_st(region, f);
            g.grid.nu = std::max(1, static_cast<int>(std::lround(length(g.eu) / side)));
            g.grid.nv = std::max(1, static_cast<int>(std::lround(length(g.ev) / side)));
            out.geometry.faces.push_back(std::move(g));
        }
        return out;
    }

    Real inside_length(const CellGeometry& geometry, const LineSegment& s) {
        Real t0 = 0.0, t1 = s.length;
        for (const FaceGeometry& f : geometry.faces) {
            const Vec3 m = f.normal();
            const Real d0 = dot(s.origin - f.origin, m), dn = dot(s.direction, m);
            if (dn == 0.0) {
                if (d0 >= 0.0) {
                    return 0.0;
                }
                continue;
            }
            const Real t = -d0 / dn;
            if (dn > 0.0) {
                t1 = std::min(t1, t);
            } else {
                t0 = std::max(t0, t);
            }
        }
        if (!(t1 > t0)) {
            return 0.0;
        }
        const Real mid = 0.5 * (t0 + t1);
        for (const FaceGeometry& f : geometry.faces) {
            if (!(dot(s.origin + mid * s.direction - f.origin, f.normal()) < 0.0)) {
                return 0.0;
            }
        }
        return t1 - t0;
    }

    Real region_scale(const CellGeometry& geometry) {
        Real scale = 0.0;
        for (const FaceGeometry& f : geometry.faces) {
            scale = std::max({scale, length(f.eu), length(f.ev)});
        }
        return scale;
    }

    bool crosses_interior(const CellGeometry& geometry, const LineSegment& segment) {
        return inside_length(geometry, segment) >
               numerics().region_corner_distance * region_scale(geometry);
    }

    bool inside_closed(const CellGeometry& geometry, Vec3 p) {
        for (const FaceGeometry& f : geometry.faces) {
            if (dot(p - f.origin, f.normal()) > 0.0) {
                return false;
            }
        }
        return true;
    }

    LineSegment leaving_segment(const CellGeometry& geometry, Vec3 origin,
                                const Toward& toward) {
        LineSegment s;
        s.origin = origin;
        s.direction = toward.is_point ? normalize(toward.where - origin) : toward.where;
        if (toward.is_point) {
            s.length = length(toward.where - origin);
        }
        RayExit x;
        if (ray_exit(geometry, origin, s.direction, x)) {
            s.face = x.face;
            s.st = x.st;
        }
        return s;
    }

    Answer pass_to_exit(const CellGeometry& geometry, Vec3 o, Vec3 d, Colour w,
                        Real distance) {
        Answer a;
        RayExit x;
        if (!ray_exit(geometry, o, d, x)) {
            a.kind = Answer::Kind::ENDED;
            a.distance = distance;
            return a;
        }
        a.kind = Answer::Kind::PASS;
        a.distance = distance + std::max<Real>(0.0, x.distance);
        a.face = x.face;
        a.st = x.st;
        a.point = x.point;
        a.direction = d;
        a.weight = w;
        return a;
    }

    Vec2 sample_polygon(const Polygon& polygon, Vec2 u) {
        const std::size_t m = polygon.size();
        if (m < 3) {
            throw std::invalid_argument("sample_polygon: a polygon has three vertices or more");
        }
        std::vector<Real> cumulative(m - 1, 0.0);
        Real total = 0.0;
        for (std::size_t i = 1; i + 1 < m; ++i) {
            total += 0.5 * std::abs(cross(polygon[i] - polygon[0],
                                          polygon[i + 1] - polygon[0]));
            cumulative[i - 1] = total;
        }
        const Real target = u.x * total;
        std::size_t k = 1;
        while (k + 2 < m && target >= cumulative[k - 1]) {
            ++k;
        }
        const Real before = k == 1 ? Real(0.0) : cumulative[k - 2];
        const Real width = cumulative[k - 1] - before;
        const Real r1 = width > 0.0
                ? std::clamp<Real>((target - before) / width, 0.0, 1.0)
                                    : Real(0.0);
        const Real su = std::sqrt(r1);
        const Vec2 a = polygon[0], b = polygon[k], c = polygon[k + 1];
        return (1.0 - su) * a + (su * (1.0 - u.y)) * b + (su * u.y) * c;
    }

    Vec3 uniform_sphere(Vec2 u) {
        const Real z = 1.0 - 2.0 * u.x;
        const Real r = std::sqrt(std::max<Real>(0.0, 1.0 - z * z));
        const Real phi = 2.0 * PI * u.y;
        return {r * std::cos(phi), r * std::sin(phi), z};
    }

    Frame frame_about(Vec3 m) {
        const Vec3 helper = std::abs(m.x) < 0.5 ? Vec3{1.0, 0.0, 0.0}
                : Vec3{0.0, 1.0, 0.0};
        const Vec3 t1 = normalize(cross(helper, m));
        return {t1, cross(m, t1), m};
    }

    std::uint64_t pack_real(Real r) {
        std::uint64_t w = 0;
        std::memcpy(&w, &r, sizeof(Real));
        return w;
    }

    Real unpack_real(std::uint64_t w) {
        Real r;
        std::memcpy(&r, &w, sizeof(Real));
        return r;
    }

}  // namespace bolt
