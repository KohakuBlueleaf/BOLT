#include <algorithm>
#include <array>
#include <cmath>

#include "build_stages.hpp"
#include "plane_sets.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/geometry/region.hpp"

namespace bolt::interface_build {

    Polygon face_polygon(const Interface& itf, const std::vector<AssemblyCell>& cells,
                         int cell, int face) {
        return cells[cell].face_polygons.empty() ? face_polygon_st(itf.regions[cell], face)
                                                 : cells[cell].face_polygons[face];
    }

    void shared_parts(Interface& itf, const std::vector<AssemblyCell>& cells) {
        const int R = static_cast<int>(cells.size());
        // Shared parts: coplanar faces of opposite normals, their polygons intersected. The
        // candidates are found by plane: faces sorted by their offset along a canonical
        // sign of their normal, each tested only against faces of the other sign within a
        // window of 1e-5 of the scene's size (a superset of the exact test's reach); the
        // pairs are then tested exactly in the order of the regions and faces.
        {
            struct Plane {
                Real offset;
                int sign, c, f;
            };
            std::vector<Plane> planes;
            const Vec3 generic{1.0, 0.6180339887498949, 0.3819660112501051};
            Real scale = 0.0;
            for (int c = 0; c < R; ++c) {
                for (int f = 0; f < itf.face_count(c); ++f) {
                    const RegionFace rf = itf.regions[c].face(f);
                    const int sign = dot(rf.normal, generic) >= 0.0 ? 1 : -1;
                    planes.push_back({sign * dot(rf.origin, rf.normal), sign, c, f});
                    scale = std::max({scale, length(rf.eu), length(rf.ev),
                                      std::fabs(rf.origin.x), std::fabs(rf.origin.y),
                                      std::fabs(rf.origin.z)});
                }
            }
            std::sort(planes.begin(), planes.end(), [](const Plane& x, const Plane& y) {
                return x.offset < y.offset;
            });
            const Real window = numerics().shared_plane_window * scale;
            std::vector<std::array<int, 4>> pairs;
            for (std::size_t i = 0; i < planes.size(); ++i) {
                for (std::size_t j = i + 1;
                     j < planes.size() && planes[j].offset - planes[i].offset <= window; ++j) {
                    const Plane& x = planes[i];
                    const Plane& y = planes[j];
                    if (x.sign == y.sign || x.c == y.c) {
                        continue;
                    }
                    if (x.c < y.c) {
                        pairs.push_back({x.c, y.c, x.f, y.f});
                    } else {
                        pairs.push_back({y.c, x.c, y.f, x.f});
                    }
                }
            }
            std::sort(pairs.begin(), pairs.end());
            for (const auto& [c, c2, f, g] : pairs) {
                itf.counts.face_pairs += 1;
                const RegionFace fa = itf.regions[c].face(f);
                const PlaneCoords pa = itf.plane(c, f);
                const Real size = std::max(length(fa.eu), length(fa.ev));
                const RegionFace fb = itf.regions[c2].face(g);
                if (dot(fa.normal, fb.normal) > -1.0 + numerics().shared_normal_opposite) {
                    continue;
                }
                const Real gap = dot(fb.origin - fa.origin, fa.normal);
                const Real sz = std::max(size, std::max(length(fb.eu), length(fb.ev)));
                if (std::fabs(gap) > numerics().shared_plane_gap * sz) {
                    continue;
                }
                // The two faces' polygons intersected, in face a's (s, t).
                Polygon b;
                for (const Vec2 st : face_polygon(itf, cells, c2, g)) {
                    b.push_back(pa.coords(fb.point(st)));
                }
                Polygon shared =
                    intersect_convex(face_polygon(itf, cells, c, f), counter_clockwise(b));
                if (area(shared) <= numerics().shared_part_area) {
                    continue;
                }
                Part p;
                p.shared = true;
                p.cell_a = c;
                p.face_a = f;
                p.cell_b = c2;
                p.face_b = g;
                p.region = {shared};
                itf.face_parts[itf.face_index(c, f)].push_back(static_cast<int>(itf.parts.size()));
                itf.face_parts[itf.face_index(c2, g)].push_back(
                    static_cast<int>(itf.parts.size()));
                itf.parts.push_back(std::move(p));
            }
        }
    }

    void exposed_parts(Interface& itf, const std::vector<AssemblyCell>& cells) {
        const int R = static_cast<int>(cells.size());
        // Exposed parts: each face minus its shared parts.
        // (Its own shared parts, in the order they were made.)
        for (int c = 0; c < R; ++c) {
            for (int f = 0; f < itf.face_count(c); ++f) {
                const PlaneCoords pc = itf.plane(c, f);
                ConvexSet rest{face_polygon(itf, cells, c, f)};
                const std::vector<int> own = itf.face_parts[itf.face_index(c, f)];
                for (const int k : own) {
                    itf.counts.shared_scanned += 1;
                    const Part& sp = itf.parts[k];
                    if (sp.cell_a == c && sp.face_a == f) {
                        itf.counts.subtractions += 1;
                        rest = minus(rest, sp.region);
                    } else if (sp.cell_b == c && sp.face_b == f) {
                        itf.counts.subtractions += 1;
                        rest = minus(rest, carry(sp.region, itf.plane(sp.cell_a, sp.face_a), pc));
                    }
                }
                if (area(rest) <= numerics().exposed_part_area) {
                    continue;
                }
                Part p;
                p.cell_a = c;
                p.face_a = f;
                p.region = std::move(rest);
                itf.face_parts[itf.face_index(c, f)].push_back(static_cast<int>(itf.parts.size()));
                itf.parts.push_back(std::move(p));
            }
        }
    }

    void open_supports(Interface& itf, const std::vector<AssemblyCell>& cells) {
        // Open supports: each part minus the blocked set of side a's face.
        for (Part& p : itf.parts) {
            const PlaneCoords pc = itf.plane(p.cell_a, p.face_a);
            const std::vector<ConvexSet>& given = cells[p.cell_a].blocked;
            p.open = minus(p.region, given.empty() ? ConvexSet{} : given[p.face_a]);
            p.area = area(p.region) * face_scale(pc);
            p.open_area = area(p.open) * face_scale(pc);
        }
    }

}  // namespace bolt::interface_build
