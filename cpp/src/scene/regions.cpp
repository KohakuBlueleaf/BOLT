#include "bolt/scene/regions.hpp"

#include "bolt/core/numerics.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace bolt {

    namespace {

        std::string face_name(const std::string& region, std::size_t f) {
            return "region " + region + ", face " + std::to_string(f);
        }

        // The point where three planes meet (Cramer's rule), false if they do not meet
        // in one point.
        bool meet(const RegionPlane& a, const RegionPlane& b, const RegionPlane& c,
                  Vec3* x) {
            const Vec3 bc = cross(b.normal, c.normal);
            const Real det = dot(a.normal, bc);
            if (std::abs(det) <= numerics().region_corner_determinant) {
                return false;
            }
            const Real da = dot(a.normal, a.point), db = dot(b.normal, b.point),
                       dc = dot(c.normal, c.point);
            *x = (1.0 / det) * (da * bc + db * cross(c.normal, a.normal) +
                                dc * cross(a.normal, b.normal));
            return true;
        }

    }  // namespace

    Region make_region(const std::string& name, std::vector<RegionPlane> planes) {
        const std::size_t m = planes.size();
        if (m < 4) {
            throw std::invalid_argument(
                "region " + name + ": its planes enclose no volume (fewer than four)");
        }
        Real scale = 0.0;
        for (std::size_t f = 0; f < m; ++f) {
            const RegionPlane& p = planes[f];
            const Real unit = numerics().region_unit_length;
            if (std::abs(length(p.normal) - 1.0) > unit ||
                std::abs(length(p.u) - 1.0) > unit) {
                throw std::invalid_argument(
                    face_name(name, f) + ": its normal or its u is not a unit vector");
            }
            if (std::abs(dot(p.u, p.normal)) > numerics().region_axes_orthogonal) {
                throw std::invalid_argument(face_name(name, f) +
                                            ": its u does not lie in its plane");
            }
            for (std::size_t g = 0; g < f; ++g) {
                scale = std::max(scale, length(p.point - planes[g].point));
            }
        }
        // The corners: where three planes meet, outside no plane.
        std::vector<Vec3> corners;
        std::vector<std::vector<std::size_t>> on(m);
        const Real tol_seed = numerics().region_corner_distance;
        auto inside = [&](Vec3 x, Real tol) {
            for (const RegionPlane& p : planes) {
                if (dot(p.normal, x - p.point) > tol) {
                    return false;
                }
            }
            return true;
        };
        for (std::size_t a = 0; a < m; ++a) {
            for (std::size_t b = a + 1; b < m; ++b) {
                for (std::size_t c = b + 1; c < m; ++c) {
                    Vec3 x;
                    if (meet(planes[a], planes[b], planes[c], &x)) {
                        scale = std::max(scale, length(x - planes[0].point));
                        corners.push_back(x);
                    }
                }
            }
        }
        const Real tol = tol_seed * std::max(scale, numerics().region_scale_floor);
        std::vector<Vec3> kept;
        for (const Vec3& x : corners) {
            if (!inside(x, tol)) {
                continue;
            }
            bool fresh = true;
            for (const Vec3& y : kept) {
                fresh = fresh && length(x - y) > tol;
            }
            if (fresh) {
                kept.push_back(x);
            }
        }
        Region r;
        r.name = name;
        r.axis = {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}};
        r.half = {0.0, 0.0, 0.0};
        Vec3 centre{};
        for (const Vec3& x : kept) {
            centre = centre + x;
        }
        if (!kept.empty()) {
            centre = (1.0 / static_cast<Real>(kept.size())) * centre;
        }
        r.centre = centre;
        Vec3 closure{};
        Real total = 0.0;
        for (std::size_t f = 0; f < m; ++f) {
            const RegionPlane& p = planes[f];
            const Vec3 v = cross(p.normal, p.u);
            struct Corner {
                Vec3 x;
                Real s, t;
            };
            std::vector<Corner> cs;
            for (const Vec3& x : kept) {
                if (std::abs(dot(p.normal, x - p.point)) <= tol) {
                    cs.push_back({x, dot(x - p.point, p.u), dot(x - p.point, v)});
                }
            }
            if (cs.size() < 3) {
                throw std::invalid_argument(
                    face_name(name, f) +
                    ": its plane leaves no polygon of positive area");
            }
            Real ms = 0.0, mt = 0.0;
            for (const Corner& c : cs) {
                ms += c.s;
                mt += c.t;
            }
            ms /= static_cast<Real>(cs.size());
            mt /= static_cast<Real>(cs.size());
            std::sort(cs.begin(), cs.end(), [&](const Corner& a, const Corner& b) {
                return std::atan2(a.t - mt, a.s - ms) < std::atan2(b.t - mt, b.s - ms);
            });
            // Start at the lowest corner, the leftmost of those as low.
            std::size_t start = 0;
            for (std::size_t k = 1; k < cs.size(); ++k) {
                const Corner& a = cs[k];
                const Corner& b = cs[start];
                if (a.t < b.t - tol || (std::abs(a.t - b.t) <= tol && a.s < b.s)) {
                    start = k;
                }
            }
            std::rotate(cs.begin(), cs.begin() + static_cast<long>(start), cs.end());
            std::vector<Vec3> poly;
            Real s0 = cs[0].s, s1 = cs[0].s, t0 = cs[0].t, t1 = cs[0].t, area2 = 0.0;
            for (std::size_t k = 0; k < cs.size(); ++k) {
                poly.push_back(cs[k].x);
                s0 = std::min(s0, cs[k].s);
                s1 = std::max(s1, cs[k].s);
                t0 = std::min(t0, cs[k].t);
                t1 = std::max(t1, cs[k].t);
                const Corner& a = cs[k];
                const Corner& b = cs[(k + 1) % cs.size()];
                area2 += (a.s - cs[0].s) * (b.t - cs[0].t) -
                         (b.s - cs[0].s) * (a.t - cs[0].t);
            }
            const Real area = 0.5 * area2;
            if (!(area > numerics().region_face_area * scale * scale)) {
                throw std::invalid_argument(
                    face_name(name, f) +
                    ": its plane leaves no polygon of positive area");
            }
            closure = closure + area * p.normal;
            total += area;
            r.polygons.push_back(poly);
            r.rectangles.push_back({p.point + s0 * p.u + t0 * v, (s1 - s0) * p.u,
                                    (t1 - t0) * v, p.normal});
        }
        if (length(closure) > numerics().region_closure * total) {
            throw std::invalid_argument(
                "region " + name +
                ": its planes enclose no volume (its faces do not close)");
        }
        r.planes = std::move(planes);
        return r;
    }

    std::vector<RegionPlane> box_planes(const Region& box) {
        std::vector<RegionPlane> out;
        for (int f = 0; f < Region::FACES; ++f) {
            const RegionFace rf = box.face(f);
            out.push_back({rf.normal, rf.origin, normalize(rf.eu)});
        }
        return out;
    }

    Region prism_region(const std::string& name, const std::vector<Vec3>& base, Vec3 up,
                        Real height) {
        const Vec3 n = normalize(up);
        const std::size_t k = base.size();
        std::vector<RegionPlane> planes;
        const Vec3 e0 = normalize(base[1] - base[0]);
        planes.push_back({-1.0 * n, base[0], e0});
        planes.push_back({n, base[0] + height * n, e0});
        for (std::size_t i = 0; i < k; ++i) {
            const Vec3 e = normalize(base[(i + 1) % k] - base[i]);
            // Counter-clockwise about up: the outward normal of an edge is e x up.
            planes.push_back({normalize(cross(e, n)), base[i], e});
        }
        return make_region(name, planes);
    }

    Region cut_box_region(const Region& box,
                          const std::vector<std::pair<Vec3, Vec3>>& cuts) {
        std::vector<RegionPlane> planes = box_planes(box);
        for (const auto& [normal, point] : cuts) {
            const Vec3 n = normalize(normal);
            int least = 0;
            for (int a = 1; a < 3; ++a) {
                if (std::abs(dot(box.axis[a], n)) < std::abs(dot(box.axis[least], n))) {
                    least = a;
                }
            }
            const Vec3 a = box.axis[least];
            planes.push_back({n, point, normalize(a - dot(a, n) * n)});
        }
        Region r = make_region(box.name, planes);
        r.n = box.n;
        r.K = box.K;
        return r;
    }

}  // namespace bolt
