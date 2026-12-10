#include "bolt/geometry/region.hpp"

#include <algorithm>
#include <limits>

namespace bolt {

    namespace {

        constexpr double INF = std::numeric_limits<double>::infinity();

        double half_of(const Region& r, int a) {
            return r.half[a];
        }

    }  // namespace

    Local region_local(const Region& r, Vec3 p) {
        const Vec3 q = p - r.centre;
        return {dot(q, r.axis[0]), dot(q, r.axis[1]), dot(q, r.axis[2])};
    }

    Vec3 region_world(const Region& r, const Local& l) {
        return r.centre + l[0] * r.axis[0] + l[1] * r.axis[1] + l[2] * r.axis[2];
    }

    Local region_local_direction(const Region& r, Vec3 d) {
        return {dot(d, r.axis[0]), dot(d, r.axis[1]), dot(d, r.axis[2])};
    }

    Vec2 face_coords(const Region& r, int f, const Local& l) {
        const int a = f / 2, b = (a + 1) % 3, c = (a + 2) % 3;
        return {(l[b] + half_of(r, b)) / (2.0 * half_of(r, b)),
                (l[c] + half_of(r, c)) / (2.0 * half_of(r, c))};
    }

    Local face_local(const Region& r, int f, Vec2 st) {
        const int a = f / 2, b = (a + 1) % 3, c = (a + 2) % 3;
        Local l{};
        l[a] = (f % 2 == 1) ? half_of(r, a) : -half_of(r, a);
        l[b] = (2.0 * st.x - 1.0) * half_of(r, b);
        l[c] = (2.0 * st.y - 1.0) * half_of(r, c);
        return l;
    }

    RegionExit region_exit(const Region& r, const Local& lo, const Local& ld) {
        RegionExit e;
        e.t = INF;
        for (int a = 0; a < 3; ++a) {
            double t = INF;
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
        e.t = std::max(e.t, 0.0);
        const int a = e.face / 2;
        for (int k = 0; k < 3; ++k) {
            e.point[k] = lo[k] + e.t * ld[k];
        }
        e.point[a] = (e.face % 2 == 1) ? half_of(r, a) : -half_of(r, a);
        e.st = face_coords(r, e.face, e.point);
        return e;
    }

    bool region_entry(const Region& r, Vec3 o, Vec3 d, RegionExit& entry) {
        const Local lo = region_local(r, o), ld = region_local_direction(r, d);
        double t_near = -INF, t_far = INF;
        int face = -1;
        for (int a = 0; a < 3; ++a) {
            const double h = half_of(r, a);
            if (ld[a] == 0.0) {
                if (lo[a] < -h || lo[a] > h) {
                    return false;
                }
                continue;
            }
            double t0 = (-h - lo[a]) / ld[a], t1 = (h - lo[a]) / ld[a];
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

    bool region_contains_strictly(const Region& r, Vec3 p, double tol) {
        const Local l = region_local(r, p);
        for (int a = 0; a < 3; ++a) {
            if (!(std::abs(l[a]) < half_of(r, a) - tol)) {
                return false;
            }
        }
        return true;
    }

    double region_scale(const Region& r) {
        return std::max({r.half.x, r.half.y, r.half.z});
    }

    FacesAcross faces_across(const std::vector<Region>& regions) {
        FacesAcross across(regions.size());
        for (std::size_t a = 0; a < regions.size(); ++a) {
            for (int f = 0; f < Region::FACES; ++f) {
                const RegionFace fa = regions[a].face(f);
                for (std::size_t b = 0; b < regions.size(); ++b) {
                    if (b == a) {
                        continue;
                    }
                    const double tol = 1e-12 * std::max(region_scale(regions[a]),
                                                        region_scale(regions[b]));
                    for (int g = 0; g < Region::FACES; ++g) {
                        const RegionFace fb = regions[b].face(g);
                        if (dot(fa.normal, fb.normal) < -1.0 + 1e-12 &&
                            std::abs(dot(fb.origin - fa.origin, fa.normal)) <= tol) {
                            across[a][static_cast<std::size_t>(f)].push_back(
                                {static_cast<int>(b), g});
                        }
                    }
                }
            }
        }
        return across;
    }

    int region_across(const std::vector<Region>& regions, const FacesAcross& across,
                      int r, int f, Vec3 q, int* face, Vec2* st, int* held) {
        int next = -1;
        *held = 0;
        for (const auto& [b, g] :
             across[static_cast<std::size_t>(r)][static_cast<std::size_t>(f)]) {
            const Region& rb = regions[static_cast<std::size_t>(b)];
            const Vec2 c = face_coords(rb, g, region_local(rb, q));
            if (c.x >= 0.0 && c.x <= 1.0 && c.y >= 0.0 && c.y <= 1.0) {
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
