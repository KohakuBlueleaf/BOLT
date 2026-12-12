#include "bolt/frontend/triangles/ownership.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>
#include <string>

#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/geometry/polygon.hpp"
#include "bolt/geometry/region.hpp"

namespace bolt {

    namespace {

        // The signed distance of the local point l beyond face f's plane (outward
        // positive).
        Real beyond(const Region& r, int f, const Local& l) {
            if (!r.is_box()) {
                const RegionPlane& p = r.planes[static_cast<std::size_t>(f)];
                return dot(p.normal, Vec3{l[0], l[1], l[2]} - p.point);
            }
            const int a = f / 2;
            return ((f % 2 == 1) ? l[a] : -l[a]) - r.half[a];
        }

        Real extent(const std::array<Vec3, 3>& p) {
            return std::max(
                {length(p[1] - p[0]), length(p[2] - p[1]), length(p[0] - p[2])});
        }

        // The tolerance of a distance to region r's planes near triangle p.
        Real plane_tol(const Region& r, const std::array<Vec3, 3>& p) {
            return numerics().owner_face_plane * std::max(region_scale(r), extent(p));
        }

        // The face of r whose plane holds the whole triangle, or -1.
        int face_holding(const Region& r, const std::array<Vec3, 3>& p, Real tol) {
            Local l[3];
            for (int k = 0; k < 3; ++k) {
                l[k] = region_local(r, p[k]);
            }
            for (int f = 0; f < r.face_count(); ++f) {
                bool all = true;
                for (int k = 0; k < 3 && all; ++k) {
                    all = std::abs(beyond(r, f, l[k])) <= tol;
                }
                if (all) {
                    return f;
                }
            }
            return -1;
        }

        // The polygon clipped to the inside of face f's plane: points within tol of the
        // plane are inside and are never cut. Sets *cut when a corner lay outside.
        std::vector<Vec3> clip(const std::vector<Vec3>& poly, const Region& r, int f,
                               Real tol, bool* cut) {
            std::vector<Vec3> out;
            const std::size_t n = poly.size();
            std::vector<Real> d(n);
            for (std::size_t k = 0; k < n; ++k) {
                d[k] = beyond(r, f, region_local(r, poly[k]));
                if (d[k] > tol) {
                    *cut = true;
                }
            }
            for (std::size_t k = 0; k < n; ++k) {
                const std::size_t j = (k + 1) % n;
                if (d[k] <= tol) {
                    out.push_back(poly[k]);
                }
                if ((d[k] < -tol && d[j] > tol) || (d[k] > tol && d[j] < -tol)) {
                    out.push_back(poly[k] +
                                  (d[k] / (d[k] - d[j])) * (poly[j] - poly[k]));
                }
            }
            return out;
        }

    }  // namespace

    std::vector<int> plane_groups(const Scene& s) {
        guard::CellScope scope;
        Real size = 0.0;
        for (const Triangle& t : s.triangles) {
            for (const Vec3& p : t.p) {
                size = std::max({size, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
            }
        }
        const Real tol = numerics().plane_group_distance * size;
        const std::size_t n = s.triangles.size();
        std::vector<int> group(n, -1);
        std::vector<Frame> frames(n);
        for (std::size_t i = 0; i < n; ++i) {
            frames[i] = triangle_frame(s.triangles[i].p);
        }
        // Candidates by normal: |m_i . m_j| >= 1 - plane_group_normal puts m_j within
        // sqrt(2 plane_group_normal) of m_i or of -m_i, so the cells of a grid of
        // plane_group_grid (larger) next to theirs hold every candidate; the greedy
        // rule over them is the one over all pairs (the same groups).
        const Real cell = numerics().plane_group_grid;
        auto key = [&](Vec3 v) {
            return std::array<long, 3>{std::lround(std::floor(v.x / cell)),
                                       std::lround(std::floor(v.y / cell)),
                                       std::lround(std::floor(v.z / cell))};
        };
        std::map<std::array<long, 3>, std::vector<int>> by_normal;
        for (std::size_t i = 0; i < n; ++i) {
            by_normal[key(frames[i].m)].push_back(static_cast<int>(i));
        }
        int count = 0;
        std::vector<int> candidates;
        for (std::size_t i = 0; i < n; ++i) {
            if (group[i] >= 0) {
                continue;
            }
            group[i] = count;
            const Vec3 m = frames[i].m, o = s.triangles[i].p[0];
            candidates.clear();
            for (const Vec3 v : {m, -1.0 * m}) {
                const std::array<long, 3> k = key(v);
                for (long a = -1; a <= 1; ++a) {
                    for (long b = -1; b <= 1; ++b) {
                        for (long c = -1; c <= 1; ++c) {
                            const auto it =
                                by_normal.find({k[0] + a, k[1] + b, k[2] + c});
                            if (it != by_normal.end()) {
                                candidates.insert(candidates.end(), it->second.begin(),
                                                  it->second.end());
                            }
                        }
                    }
                }
            }
            std::sort(candidates.begin(), candidates.end());
            candidates.erase(std::unique(candidates.begin(), candidates.end()),
                             candidates.end());
            for (const int cj : candidates) {
                const std::size_t j = static_cast<std::size_t>(cj);
                if (j <= i || group[j] >= 0 ||
                    std::abs(dot(frames[j].m, m)) <
                        1.0 - numerics().plane_group_normal) {
                    continue;
                }
                bool in = true;
                for (const Vec3& p : s.triangles[j].p) {
                    in = in && std::abs(dot(p - o, m)) <= tol;
                }
                if (in) {
                    group[j] = count;
                }
            }
            ++count;
        }
        return group;
    }

    void refuse_invalid(const Scene& s) {
        guard::CellScope scope;
        for (std::size_t m = 0; m < s.materials.size(); ++m) {
            const Colour r = s.materials[m].rho;
            for (const Real v : {r.x, r.y, r.z}) {
                if (!(v >= 0.0 && v < 1.0)) {
                    throw std::invalid_argument(
                        "scene " + s.name + ": material " + std::to_string(m) +
                        " has an albedo outside [0, 1) (" + std::to_string(v) + ")");
                }
            }
        }
        const std::vector<int> plane = plane_groups(s);
        std::map<int, std::vector<int>> by_plane;
        for (std::size_t i = 0; i < s.triangles.size(); ++i) {
            by_plane[plane[i]].push_back(static_cast<int>(i));
        }
        for (const auto& [g, members] : by_plane) {
            for (std::size_t a = 0; a < members.size(); ++a) {
                const auto& ta = s.triangles[static_cast<std::size_t>(members[a])].p;
                const Frame fa = triangle_frame(ta);
                auto flat = [&](const std::array<Vec3, 3>& t) {
                    Polygon q;
                    for (const Vec3& v : t) {
                        q.push_back({dot(v - ta[0], fa.t1), dot(v - ta[0], fa.t2)});
                    }
                    return counter_clockwise(q);
                };
                const Polygon pa = flat(ta);
                for (std::size_t b = a + 1; b < members.size(); ++b) {
                    const auto& tb =
                        s.triangles[static_cast<std::size_t>(members[b])].p;
                    if (dot(triangle_frame(tb).m, fa.m) <= 0.0) {
                        continue;  // facing the other way: each just behind its plane
                    }
                    const Polygon pb = flat(tb);
                    const Real overlap = area(intersect_convex(pa, pb));
                    if (overlap > numerics().surface_twice_overlap *
                                      std::min(area(pa), area(pb))) {
                        throw std::invalid_argument(
                            "scene " + s.name + ": triangles " +
                            std::to_string(members[a]) + " and " +
                            std::to_string(members[b]) +
                            " lie in one plane, face the same way and overlap: one "
                            "surface given twice");
                    }
                }
            }
        }
    }

    Ownership own_scene(const Scene& s) {
        refuse_invalid(s);
        guard::CellScope scope;
        const std::vector<int> plane = plane_groups(s);
        Ownership own;
        own.cells.resize(s.regions.size());
        const std::size_t n = s.triangles.size();
        own.owned_area.assign(n, 0.0);
        own.area.assign(n, 0.0);
        own.dropped_area.assign(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            const Triangle& tri = s.triangles[i];
            const Frame front = triangle_frame(tri.p);
            own.area[i] = triangle_area(tri.p);
            for (std::size_t ri = 0; ri < s.regions.size(); ++ri) {
                const Region& r = s.regions[ri];
                const Real tol = plane_tol(r, tri.p);
                const int face = face_holding(r, tri.p, tol);
                // A surface in a face's plane belongs to the cell its front looks out of; a
                // two-sided one is two one-sided surfaces, its back the one that belongs to
                // the cell its front looks into: for r, the side that looks out of r.
                bool flipped = false;
                if (face >= 0 && dot(front.m, r.face(face).normal) < 0.0) {
                    if (!tri.two_sided) {
                        continue;  // it looks into r: it belongs to the cell across the
                                   // face
                    }
                    flipped = true;
                }
                // The side r owns: the triangle as it is, or turned over (corners 1 and 2
                // swapped: its normal is then the face's outward one).
                const std::array<Vec3, 3> side =
                    flipped ? std::array<Vec3, 3>{tri.p[0], tri.p[2], tri.p[1]} : tri.p;
                const Frame frame = flipped ? triangle_frame(side) : front;
                // The test against the region is made after the clipping to it: a surface in
                // the extended plane of a face that lies outside the region owns nothing here.
                std::vector<Vec3> poly(side.begin(), side.end());
                bool cut = false;
                for (int f = 0; f < r.face_count() && poly.size() >= 3; ++f) {
                    if (f != face) {
                        poly = clip(poly, r, f, tol, &cut);
                    }
                }
                if (poly.size() < 3) {
                    continue;
                }
                std::vector<std::array<Vec3, 3>> parts;
                if (!cut) {
                    parts.push_back(side);
                } else {
                    for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
                        parts.push_back({poly[0], poly[k], poly[k + 1]});
                    }
                }
                for (const auto& part : parts) {
                    const Real a = triangle_area(part);
                    if (a <= numerics().owned_sliver * own.area[i]) {
                        own.dropped_area[i] += a;
                        continue;
                    }
                    Piece pc;
                    pc.triangle = static_cast<int>(i);
                    pc.p = part;
                    pc.frame = frame;
                    pc.material = tri.material;
                    // A two-sided surface in a face is one-sided here (the side that looks
                    // out of r); anywhere else both sides are the cell's.
                    pc.two_sided = tri.two_sided && face < 0;
                    pc.mesh = tri.mesh;
                    pc.plane = plane[i];
                    pc.face = face;
                    pc.area = a;
                    if (face >= 0) {
                        for (int k = 0; k < 3; ++k) {
                            pc.st[k] = face_coords(r, face, region_local(r, part[k]));
                        }
                    }
                    own.owned_area[i] += a;
                    own.cells[ri].push_back(pc);
                }
            }
        }
        return own;
    }

    int face_lying_in(const Region& r, const std::array<Vec3, 3>& p) {
        guard::CellScope scope;
        const int f = face_holding(r, p, plane_tol(r, p));
        return (f >= 0 && dot(triangle_frame(p).m, r.face(f).normal) > 0.0) ? f : -1;
    }

    int point_owner_count(const Scene& s, int i, Vec3 p, int* owner) {
        guard::CellScope scope;
        const Triangle& tri = s.triangles[static_cast<std::size_t>(i)];
        const Frame frame = triangle_frame(tri.p);
        int count = 0;
        for (std::size_t ri = 0; ri < s.regions.size(); ++ri) {
            const Region& r = s.regions[ri];
            const Real tol = plane_tol(r, tri.p);
            const Local l = region_local(r, p);
            bool outside = false, inside = true;
            int on_face = -1, on_count = 0;
            for (int f = 0; f < r.face_count(); ++f) {
                const Real d = beyond(r, f, l);
                if (d > tol) {
                    outside = true;
                } else if (d >= -tol) {
                    inside = false;
                    on_face = f;
                    ++on_count;
                }
            }
            if (outside) {
                continue;
            }
            if (inside) {
                ++count;
                *owner = static_cast<int>(ri);
                continue;
            }
            const int face = face_holding(r, tri.p, tol);
            if (on_count != 1 || face != on_face) {
                return -1;
            }
            // Its front looks out of r, or it is two-sided and its back does.
            if (dot(frame.m, r.face(face).normal) > 0.0 || tri.two_sided) {
                ++count;
                *owner = static_cast<int>(ri);
            }
        }
        return count;
    }

}  // namespace bolt
