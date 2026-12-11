#include "bolt/backend/interface/interface.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/geometry/region.hpp"

namespace bolt {

    namespace {

        // Does segment ab run through the rectangle [x0, x1] x [y0, y1] over a positive
        // length (more than 1e-12 of the rectangle's longer side; Liang-Barsky)?
        bool segment_meets(Vec2 a, Vec2 b, Real x0, Real x1, Real y0, Real y1) {
            Real t0 = 0.0, t1 = 1.0;
            const Vec2 d = b - a;
            const Real p[4] = {-d.x, d.x, -d.y, d.y};
            const Real q[4] = {a.x - x0, x1 - a.x, a.y - y0, y1 - a.y};
            for (int i = 0; i < 4; ++i) {
                if (p[i] == 0.0) {
                    if (q[i] < 0.0) {
                        return false;
                    }
                    continue;
                }
                const Real r = q[i] / p[i];
                if (p[i] < 0.0) {
                    t0 = std::max(t0, r);
                } else {
                    t1 = std::min(t1, r);
                }
            }
            const Real len = std::sqrt(dot(d, d));
            return (t1 - t0) * len > numerics().cut_meets_leaf * std::max(x1 - x0, y1 - y0);
        }

        // The length (in the scene's units) along which two sets of polygons of one face share
        // edges: pairs of edges on one line (to tol in (s, t)) overlapping by more than tol.
        Real shared_boundary(const ConvexSet& a, const ConvexSet& b, const PlaneCoords& pc,
                               Real tol) {
            Real total = 0.0;
            for (const Polygon& pa : a) {
                for (std::size_t i = 0; i < pa.size(); ++i) {
                    const Vec2 p1 = pa[i], p2 = pa[(i + 1) % pa.size()];
                    const Vec2 e = p2 - p1;
                    const Real len = std::sqrt(dot(e, e));
                    if (len <= tol) {
                        continue;
                    }
                    const Vec2 u = (1.0 / len) * e;
                    for (const Polygon& pb : b) {
                        for (std::size_t j = 0; j < pb.size(); ++j) {
                            const Vec2 q1 = pb[j], q2 = pb[(j + 1) % pb.size()];
                            if (std::fabs(cross(u, q1 - p1)) > tol ||
                                std::fabs(cross(u, q2 - p1)) > tol) {
                                continue;
                            }
                            const Real a0 = dot(u, q1 - p1), a1 = dot(u, q2 - p1);
                            const Real lo = std::max<Real>(0.0, std::min(a0, a1));
                            const Real hi = std::min(len, std::max(a0, a1));
                            if (hi - lo > tol) {
                                total += length(pc.point(p1 + hi * u) - pc.point(p1 + lo * u));
                            }
                        }
                    }
                }
            }
            return total;
        }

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

        Real face_scale(const PlaneCoords& pc) { return length(pc.eu) * length(pc.ev); }

        bool boxes_overlap(Vec2 alo, Vec2 ahi, Vec2 blo, Vec2 bhi) {
            return alo.x <= bhi.x && blo.x <= ahi.x && alo.y <= bhi.y && blo.y <= ahi.y;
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

    }  // namespace

    Real Interface::measure(int e) const {
        const PositionPiece& p = pieces[entry_piece(e)];
        return p.area * PI / static_cast<Real>(squares_of(p.cell));
    }

    void Interface::number_entries() {
        piece_entry_start.assign(1, 0);
        entry_piece_of.clear();
        for (size_t p = 0; p < pieces.size(); ++p) {
            const int count = 2 * squares_of(pieces[p].cell);
            piece_entry_start.push_back(piece_entry_start.back() + count);
            entry_piece_of.insert(entry_piece_of.end(), count, static_cast<int>(p));
        }
    }

    Real Interface::leaf_area(int piece) const {
        const PositionPiece& p = pieces[piece];
        const int fi = face_index(p.cell, p.face);
        const PlaneCoords pc = plane(p.cell, p.face);
        const Real k = static_cast<Real>(1 << p.leaf.level);
        return length(pc.eu) * length(pc.ev) /
               (static_cast<Real>(face_nu[fi]) * face_nv[fi] * k * k);
    }

    PlaneCoords Interface::plane(int cell, int face) const {
        const RegionFace f = regions[cell].face(face);
        return {f.origin, f.eu, f.ev};
    }

    std::array<int, 3> axis_counts(const Region& r, int n) {
        const Real largest = std::max({r.half.x, r.half.y, r.half.z});
        std::array<int, 3> out{};
        for (int a = 0; a < 3; ++a) {
            out[a] = std::max(1, static_cast<int>(std::lround(n * r.half[a] / largest)));
        }
        return out;
    }

    Region place_region(const Region& r, const AssemblyPose& pose) {
        if (pose.identity()) {
            return r;
        }
        Region out = r;
        out.centre = pose.point(r.centre);
        for (int a = 0; a < 3; ++a) {
            out.axis[a] = pose.direction(r.axis[a]);
        }
        for (RegionPlane& p : out.planes) {
            p = {pose.direction(p.normal), pose.point(p.point), pose.direction(p.u), p.own_v,
                 p.own_v ? pose.direction(p.v) : p.v};
        }
        for (std::vector<Vec3>& poly : out.polygons) {
            for (Vec3& v : poly) {
                v = pose.point(v);
            }
        }
        for (RegionFace& f : out.rectangles) {
            f = {pose.point(f.origin), pose.direction(f.eu), pose.direction(f.ev),
                 pose.direction(f.normal)};
        }
        return out;
    }

    Interface build_interface(const std::vector<AssemblyCell>& cells,
                              const std::vector<LeafSplit>& splits) {
        Interface itf;
        const int R = static_cast<int>(cells.size());
        for (int c = 0; c < R; ++c) {
            const AssemblyCell& cell = cells[c];
            if (cell.K <= 0 || (cell.grid_counts.empty() && cell.n <= 0)) {
                throw std::invalid_argument("assembly: a cell's counts n (or its grid) and K "
                                            "must be positive");
            }
            if (!cell.face_polygons.empty() &&
                static_cast<int>(cell.face_polygons.size()) != cell.region.face_count()) {
                throw std::invalid_argument("assembly: a polygon for every face or none");
            }
            if (!cell.grid_counts.empty()) {
                bool all = static_cast<int>(cell.grid_counts.size()) == cell.region.face_count();
                for (const std::array<int, 2>& g : cell.grid_counts) {
                    all = all && g[0] > 0 && g[1] > 0;
                }
                if (!all) {
                    throw std::invalid_argument("assembly: a positive grid for every face");
                }
            }
            if (!cell.blocked.empty() &&
                static_cast<int>(cell.blocked.size()) != cell.region.face_count()) {
                throw std::invalid_argument("assembly: a blocked set for every face or none");
            }
            itf.regions.push_back(place_region(cell.region, cell.pose));
            itf.cell_n.push_back(cell.n);
            itf.cell_K.push_back(cell.K);
        }
        itf.face_start.assign(1, 0);
        for (int c = 0; c < R; ++c) {
            itf.face_start.push_back(itf.face_start.back() + itf.regions[c].face_count());
        }
        const int NF = itf.face_total();
        itf.face_parts.assign(NF, {});
        itf.face_nu.assign(NF, 0);
        itf.face_nv.assign(NF, 0);
        itf.grid.assign(NF, {});
        for (int c = 0; c < R; ++c) {
            const Region& r = itf.regions[c];
            if (!cells[c].grid_counts.empty()) {
                for (int f = 0; f < itf.face_count(c); ++f) {
                    itf.face_nu[itf.face_index(c, f)] = cells[c].grid_counts[f][0];
                    itf.face_nv[itf.face_index(c, f)] = cells[c].grid_counts[f][1];
                }
            } else if (r.is_box()) {
                const std::array<int, 3> axis = axis_counts(r, itf.cell_n[c]);
                for (int f = 0; f < itf.face_count(c); ++f) {
                    // Face f's own axes are axis[(a + 1) % 3] (s) and axis[(a + 2) % 3] (t).
                    const int a = f / 2, fi = itf.face_index(c, f);
                    itf.face_nu[fi] = axis[(a + 1) % 3];
                    itf.face_nv[fi] = axis[(a + 2) % 3];
                }
            } else {
                // One grid cell side s for the region: the largest extent of any of its
                // faces along either of that face's axes, over n; a face's counts
                // max(1, round(extent / s)) on its bounding rectangle.
                Real largest = 0.0;
                for (int f = 0; f < itf.face_count(c); ++f) {
                    const RegionFace rf = r.face(f);
                    largest = std::max({largest, length(rf.eu), length(rf.ev)});
                }
                const Real side = largest / itf.cell_n[c];
                for (int f = 0; f < itf.face_count(c); ++f) {
                    const RegionFace rf = r.face(f);
                    const int fi = itf.face_index(c, f);
                    itf.face_nu[fi] =
                        std::max(1, static_cast<int>(std::lround(length(rf.eu) / side)));
                    itf.face_nv[fi] =
                        std::max(1, static_cast<int>(std::lround(length(rf.ev) / side)));
                }
            }
            for (int f = 0; f < itf.face_count(c); ++f) {
                const int fi = itf.face_index(c, f);
                itf.grid[fi].assign(itf.face_nu[fi] * itf.face_nv[fi], {});
            }
        }
        // The leaves: every base cell one leaf, then the requested splits in order.
        itf.leaves.assign(itf.face_total(), {});
        for (int fi = 0; fi < itf.face_total(); ++fi) {
            itf.leaves[fi].assign(itf.face_nu[fi] * itf.face_nv[fi], std::vector<Leaf>{Leaf{}});
        }
        for (int c = 0; c < R; ++c) {
            for (int f = 0; f < static_cast<int>(cells[c].leaves.size()); ++f) {
                const std::vector<std::vector<Leaf>>& given = cells[c].leaves[f];
                const int fi = itf.face_index(c, f);
                if (!given.empty() && given.size() != itf.leaves[fi].size()) {
                    throw std::invalid_argument("assembly: leaves for every base cell of a face");
                }
                if (!given.empty()) {
                    itf.leaves[fi] = given;
                }
            }
        }
        for (const LeafSplit& sp : splits) {
            if (sp.cell < 0 || sp.cell >= R || sp.face < 0 || sp.face >= itf.face_count(sp.cell)) {
                throw std::invalid_argument("leaf split: no such cell or face");
            }
            const int fi = itf.face_index(sp.cell, sp.face);
            if (sp.iu < 0 || sp.iu >= itf.face_nu[fi] || sp.iv < 0 || sp.iv >= itf.face_nv[fi]) {
                throw std::invalid_argument("leaf split: no such base cell");
            }
            std::vector<Leaf>& list = itf.leaves[fi][sp.iu + itf.face_nu[fi] * sp.iv];
            const auto at = std::find(list.begin(), list.end(), sp.leaf);
            if (at == list.end()) {
                throw std::invalid_argument("leaf split: the leaf is not a current leaf");
            }
            const Leaf l = *at;
            const std::vector<Leaf> children = {{l.level + 1, 2 * l.x, 2 * l.y},
                                                {l.level + 1, 2 * l.x + 1, 2 * l.y},
                                                {l.level + 1, 2 * l.x, 2 * l.y + 1},
                                                {l.level + 1, 2 * l.x + 1, 2 * l.y + 1}};
            const auto pos = list.erase(at);
            list.insert(pos, children.begin(), children.end());
        }

        // A face's polygon in its (s, t): the cell's own, or the region's.
        auto polygon_of = [&](int c, int f) {
            return cells[c].face_polygons.empty() ? face_polygon_st(itf.regions[c], f)
                                                  : cells[c].face_polygons[f];
        };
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
                for (const Vec2 st : polygon_of(c2, g)) {
                    b.push_back(pa.coords(fb.point(st)));
                }
                Polygon shared =
                    intersect_convex(polygon_of(c, f), counter_clockwise(b));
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
        // Exposed parts: each face minus its shared parts.
        // (Its own shared parts, in the order they were made.)
        for (int c = 0; c < R; ++c) {
            for (int f = 0; f < itf.face_count(c); ++f) {
                const PlaneCoords pc = itf.plane(c, f);
                ConvexSet rest{polygon_of(c, f)};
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
        // Open supports: each part minus the blocked set of side a's face.
        for (Part& p : itf.parts) {
            const PlaneCoords pc = itf.plane(p.cell_a, p.face_a);
            const std::vector<ConvexSet>& given = cells[p.cell_a].blocked;
            p.open = minus(p.region, given.empty() ? ConvexSet{} : given[p.face_a]);
            p.area = area(p.region) * face_scale(pc);
            p.open_area = area(p.open) * face_scale(pc);
        }
        // The cut lines by face: for every touching cell (a shared part's other cell), the
        // planes of its faces that run along its contact (to 1e-9 of the face's (s, t), which
        // are relative); the contacts of all cells on one line taken together, the line cut
        // from the first contact to the last (the openings between them included), measured
        // where the contacts lie on the line.
        std::vector<std::vector<FaceCut>> cuts(itf.face_total());
        {
            for (int c = 0; c < R; ++c) {
                for (int f = 0; f < itf.face_count(c); ++f) {
                    const int fi = itf.face_index(c, f);
                    const PlaneCoords pc = itf.plane(c, f);
                    struct Line {
                        Vec2 n;
                        Real c;  // n . st + c = 0, |n| = 1
                        Real lo, hi;
                        Vec2 dir, base;
                    };
                    std::vector<Line> lines;
                    for (const int pid : itf.face_parts[fi]) {
                        const Part& p = itf.parts[pid];
                        if (!p.shared) {
                            continue;
                        }
                        const int other = p.cell_a == c ? p.cell_b : p.cell_a;
                        const ConvexSet contact =
                            (p.cell_a == c && p.face_a == f)
                                ? p.region
                                : carry(p.region, itf.plane(p.cell_a, p.face_a), pc);
                        for (int g = 0; g < itf.face_count(other); ++g) {
                            const RegionFace rg = itf.regions[other].face(g);
                            // n_g . (origin + s eu + t ev - o_g) = 0 in face coordinates.
                            Vec2 n{dot(pc.eu, rg.normal), dot(pc.ev, rg.normal)};
                            Real cc = dot(pc.origin - rg.origin, rg.normal);
                            const Real len = std::sqrt(dot(n, n));
                            if (len <= numerics().cut_plane_parallel) {
                                continue;  // parallel to the face
                            }
                            n = (1.0 / len) * n;
                            cc /= len;
                            const Vec2 dir{-n.y, n.x}, base = (-cc) * n;
                            // The contact's points on the line: its vertices there.
                            Real lo = INFINITY, hi = -INFINITY;
                            for (const Polygon& poly : contact) {
                                for (const Vec2 v : poly) {
                                    if (std::fabs(dot(n, v) + cc) <= numerics().cut_on_contact) {
                                        lo = std::min(lo, dot(dir, v - base));
                                        hi = std::max(hi, dot(dir, v - base));
                                    }
                                }
                            }
                            if (!(hi - lo > numerics().cut_stretch_length)) {
                                continue;  // the plane does not run along this contact
                            }
                            bool merged = false;
                            for (Line& l : lines) {
                                if (std::fabs(l.n.x - n.x) + std::fabs(l.n.y - n.y) < numerics().cut_same_line &&
                                    std::fabs(l.c - cc) < numerics().cut_same_line) {
                                    l.lo = std::min(l.lo, lo);
                                    l.hi = std::max(l.hi, hi);
                                    merged = true;
                                } else if (std::fabs(l.n.x + n.x) + std::fabs(l.n.y + n.y) <
                                               numerics().cut_same_line &&
                                           std::fabs(l.c + cc) < numerics().cut_same_line) {
                                    // the same line, the other orientation
                                    l.lo = std::min(l.lo, -hi);
                                    l.hi = std::max(l.hi, -lo);
                                    merged = true;
                                }
                            }
                            if (!merged) {
                                lines.push_back({n, cc, lo, hi, dir, base});
                            }
                        }
                    }
                    for (const Line& l : lines) {
                        cuts[fi].push_back({{l.n, l.base},
                                            l.base + l.lo * l.dir,
                                            l.base + l.hi * l.dir});
                    }
                }
            }
        }
        // Pieces: each grid cell of each face intersected with each part's open support.
        for (int c = 0; c < R; ++c) {
            for (int f = 0; f < itf.face_count(c); ++f) {
                const int fi = itf.face_index(c, f);
                const int nu = itf.face_nu[fi], nv = itf.face_nv[fi];
                const PlaneCoords pc = itf.plane(c, f);
                for (const int pid : itf.face_parts[fi]) {
                    const Part& p = itf.parts[pid];
                    const ConvexSet open =
                        (p.cell_a == c && p.face_a == f)
                            ? p.open
                            : carry(p.open, itf.plane(p.cell_a, p.face_a), pc);
                    Vec2 lo, hi;
                    set_bounds(open, lo, hi);
                    const int u0 = interval_of(lo.x, nu), u1 = interval_of(hi.x, nu);
                    const int v0 = interval_of(lo.y, nv), v1 = interval_of(hi.y, nv);
                    for (int iv = v0; iv <= v1; ++iv) {
                        for (int iu = u0; iu <= u1; ++iu) {
                          // Each leaf of the base cell (the base cell itself when unsplit).
                          for (const Leaf& leaf : itf.leaves[fi][iu + nu * iv]) {
                            const int k = 1 << leaf.level;
                            const Real x0 = static_cast<Real>(iu * k + leaf.x) / (nu * k);
                            const Real x1 = static_cast<Real>(iu * k + leaf.x + 1) / (nu * k);
                            const Real y0 = static_cast<Real>(iv * k + leaf.y) / (nv * k);
                            const Real y1 = static_cast<Real>(iv * k + leaf.y + 1) / (nv * k);
                            const Real cell_st = 1.0 / static_cast<Real>(nu * k * nv * k);
                            const Polygon cell = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
                            itf.counts.grid_cells += 1;
                            const ConvexSet in = intersect(open, ConvexSet{cell});
                            // The share divided by the whole of every cut line whose stretch
                            // meets this grid cell: groups by side; components in each group.
                            std::vector<ConvexSet> groups{in};
                            for (const FaceCut& l : cuts[fi]) {
                                if (!segment_meets(l.a, l.b, x0, x1, y0, y1)) {
                                    continue;
                                }
                                std::vector<ConvexSet> next;
                                for (const ConvexSet& gset : groups) {
                                    ConvexSet plus, minus_side;
                                    for (const Polygon& poly : gset) {
                                        Polygon a1 = clip(poly, l.line);
                                        Polygon a2 = clip(poly, l.line.flipped());
                                        if (signed_area(a1) > 0.0) {
                                            plus.push_back(std::move(a1));
                                        }
                                        if (signed_area(a2) > 0.0) {
                                            minus_side.push_back(std::move(a2));
                                        }
                                    }
                                    if (!plus.empty()) {
                                        next.push_back(std::move(plus));
                                    }
                                    if (!minus_side.empty()) {
                                        next.push_back(std::move(minus_side));
                                    }
                                }
                                groups = std::move(next);
                            }
                            std::vector<ConvexSet> comps;
                            for (const ConvexSet& gset : groups) {
                                for (ConvexSet& cs : components(gset)) {
                                    comps.push_back(std::move(cs));
                                }
                            }
                            // A piece is one connected component of the share; the
                            // components of one grid cell ordered by their canonical key.
                            std::vector<PositionPiece> found;
                            for (const ConvexSet& part : comps) {
                                const Real a = area(part);
                                if (a <= 0.0) {
                                    continue;
                                }
                                if (a < numerics().piece_sliver * cell_st) {
                                    itf.dropped.push_back({c, f, pid, iu, iv, a * face_scale(pc)});
                                    continue;
                                }
                                // Its polygons in the canonical form; a polygon under 1e-12
                                // of the piece left out keeps its area in the piece's area.
                                ConvexSet poly = canonical(part, numerics().piece_polygon_sliver * a);
                                if (poly.empty()) {
                                    itf.dropped.push_back({c, f, pid, iu, iv, a * face_scale(pc)});
                                    continue;
                                }
                                found.push_back({c, f, pid, iu, iv, std::move(poly),
                                                 a * face_scale(pc), leaf});
                            }
                            std::sort(found.begin(), found.end(),
                                      [](const PositionPiece& x, const PositionPiece& y) {
                                          return canonical_key(x.polygons[0][0]) <
                                                 canonical_key(y.polygons[0][0]);
                                      });
                            for (PositionPiece& piece : found) {
                                itf.grid[fi][iu + nu * iv].push_back(
                                    static_cast<int>(itf.pieces.size()));
                                itf.pieces.push_back(std::move(piece));
                            }
                          }
                        }
                    }
                }
            }
        }
        for (const auto& c : cuts) {
            itf.counts.cut_lines += static_cast<long>(c.size());
        }
        for (const Part& p : itf.parts) {
            itf.counts.shared += p.shared ? 1 : 0;
        }
        itf.face_cuts = std::move(cuts);
        itf.number_entries();
        return itf;
    }

    int find_entry(const Interface& itf, int cell, int face, Vec2 st, Vec3 w, bool* settled) {
        if (settled) {
            *settled = false;
        }
        if (!(st.x >= 0.0 && st.x <= 1.0 && st.y >= 0.0 && st.y <= 1.0)) {
            return -1;
        }
        const RegionFace rf = itf.regions[cell].face(face);
        const Real wn = dot(w, rf.normal);
        if (wn == 0.0) {
            return -1;
        }
        const int side = wn > 0.0 ? SIDE_OUT : SIDE_IN;
        const int fi = itf.face_index(cell, face);
        const int nu = itf.face_nu[fi], nv = itf.face_nv[fi];
        const int iu = interval_of(st.x, nu), iv = interval_of(st.y, nv);
        const std::vector<int>& all = itf.grid[fi][iu + nu * iv];
        // The leaf of the base cell that holds the point, by the same half-open intervals at
        // its level; the pieces of that leaf only (all of the base cell's when unsplit).
        const std::vector<Leaf>& leaves = itf.leaves[fi][iu + nu * iv];
        std::vector<int> in_leaf;
        const std::vector<int>* here = &all;
        if (leaves.size() > 1) {
            Leaf holder;
            for (const Leaf& l : leaves) {
                const int k = 1 << l.level;
                if (interval_of(st.x, nu * k) - iu * k == l.x &&
                    interval_of(st.y, nv * k) - iv * k == l.y) {
                    holder = l;
                    break;
                }
            }
            for (const int pid : all) {
                if (itf.pieces[pid].leaf == holder) {
                    in_leaf.push_back(pid);
                }
            }
            here = &in_leaf;
        }
        // The tiles that hold the point closed; of several, the one the half-open rule names;
        // of none (a rounding gap), the nearest within 1e-12 of the grid cell's shorter side.
        int found = -1, closed = 0, open = 0, open_piece = -1;
        Real best = -INFINITY;
        int best_piece = -1;
        for (const int pid : *here) {
            Real margin = -INFINITY;
            bool half = false;
            for (const Polygon& poly : itf.pieces[pid].polygons) {
                margin = std::max(margin, inside_margin(poly, st));
                half = half || holds_half_open(poly, st);
            }
            if (margin >= 0.0) {
                closed += 1;
                found = pid;
            }
            if (half) {
                open += 1;
                open_piece = pid;
            }
            if (margin > best) {
                best = margin;
                best_piece = pid;
            }
        }
        int piece = -1;
        if (closed == 1) {
            piece = found;
        } else if (closed > 1 && open == 1) {
            piece = open_piece;
        } else if (best_piece >= 0 && best >= -numerics().entry_settle / std::max(nu, nv)) {
            piece = best_piece;
            if (settled) {
                *settled = true;
            }
        }
        if (piece < 0) {
            return -1;
        }
        return itf.entry(piece, side, face_square_of(itf.regions[cell].frame(face), w, itf.K_of(cell)));
    }

    int find_entry_at(const Interface& itf, int cell, int face, Vec3 x, Vec3 w, bool* settled) {
        return find_entry(itf, cell, face, itf.plane(cell, face).coords(x), w, settled);
    }

    std::vector<std::pair<int, Real>> squares_holding(const Frame& f, Vec3 w, int K) {
        const Vec2 t = disc_to_square({dot(w, f.t1), dot(w, f.t2)});
        auto cells = [K](Real x) {
            const Real y = x * K, r = std::round(y);
            if (r > 0.0 && r < K && std::fabs(y - r) <= numerics().square_boundary * K) {
                return std::vector<int>{static_cast<int>(r) - 1, static_cast<int>(r)};
            }
            return std::vector<int>{interval_of(x, K)};
        };
        const std::vector<int> us = cells(t.x), vs = cells(t.y);
        if (us.size() == 1 && vs.size() == 1) {
            return {{face_square_of(f, w, K), 1.0}};
        }
        const Real share = 1.0 / static_cast<Real>(us.size() * vs.size());
        std::vector<std::pair<int, Real>> out;
        for (const int v : vs) {
            for (const int u : us) {
                out.push_back({u + K * v, share});
            }
        }
        return out;
    }

    std::vector<Real> direction_hand_over(const Interface& itf, const Part& part, bool a_to_b,
                                            int m, long* on_boundary) {
        const int cs = a_to_b ? part.cell_a : part.cell_b;
        const int cr = a_to_b ? part.cell_b : part.cell_a;
        const int Ks = itf.K_of(cs), KKs = Ks * Ks, Kr = itf.K_of(cr), KKr = Kr * Kr;
        const Frame from = itf.regions[cs].frame(a_to_b ? part.face_a : part.face_b);
        const Frame to = itf.regions[cr].frame(a_to_b ? part.face_b : part.face_a);
        std::vector<Real> q(static_cast<size_t>(KKs) * KKr, 0.0);
        for (int k = 0; k < KKs; ++k) {
            for (int b = 0; b < m; ++b) {
                for (int a = 0; a < m; ++a) {
                    const Vec2 s{Real((k % Ks + (a + 0.5) / m) / Ks),
                                 Real((k / Ks + (b + 0.5) / m) / Ks)};
                    const Vec3 w = face_square_direction(from, s, true);
                    const std::vector<std::pair<int, Real>> held = squares_holding(to, w, Kr);
                    if (on_boundary && held.size() > 1) {
                        *on_boundary += 1;
                    }
                    for (const auto& [k2, share] : held) {
                        q[k2 + KKr * k] += share;
                    }
                }
            }
        }
        const Real mm = static_cast<Real>(m) * m;
        for (size_t i = 0; i < q.size(); ++i) {
            q[i] /= mm;
        }
        return q;
    }

    Triplets hand_over(const Interface& itf, int m, long* on_boundary) {
        Triplets h;
        std::vector<std::vector<int>> by_part(itf.parts.size());
        for (int i = 0; i < static_cast<int>(itf.pieces.size()); ++i) {
            by_part[itf.pieces[i].part].push_back(i);
        }
        for (size_t pid = 0; pid < itf.parts.size(); ++pid) {
            const Part& p = itf.parts[pid];
            if (!p.shared) {
                continue;
            }
            const PlaneCoords pa = itf.plane(p.cell_a, p.face_a);
            const PlaneCoords pb = itf.plane(p.cell_b, p.face_b);
            const int KKa = itf.squares_of(p.cell_a), KKb = itf.squares_of(p.cell_b);
            const int KKmax = std::max(KKa, KKb);
            const std::vector<Real> qab = direction_hand_over(itf, p, true, m, on_boundary);
            const std::vector<Real> qba = direction_hand_over(itf, p, false, m, on_boundary);
            std::vector<int> side_a, side_b;
            for (const int i : by_part[pid]) {
                (itf.pieces[i].cell == p.cell_a ? side_a : side_b).push_back(i);
            }
            std::vector<ConvexSet> b_in_a;
            std::vector<Vec2> blo, bhi;
            for (const int j : side_b) {
                b_in_a.push_back(carry(itf.pieces[j].polygons, pb, pa));
                Vec2 lo, hi;
                set_bounds(b_in_a.back(), lo, hi);
                blo.push_back(lo);
                bhi.push_back(hi);
            }
            for (const int i : side_a) {
                Vec2 alo, ahi;
                set_bounds(itf.pieces[i].polygons, alo, ahi);
                for (size_t jj = 0; jj < side_b.size(); ++jj) {
                    if (!boxes_overlap(alo, ahi, blo[jj], bhi[jj])) {
                        continue;
                    }
                    const int j = side_b[jj];
                    const Real common =
                        area(intersect(itf.pieces[i].polygons, b_in_a[jj])) * face_scale(pa);
                    // An overlap under 1e-12 of the smaller piece's area is two pieces that
                    // touch along an edge, left a rounding sliver: no overlap (as a piece).
                    if (common <= numerics().handover_touch_overlap *
                                      std::min(itf.pieces[i].area, itf.pieces[j].area)) {
                        continue;
                    }
                    // Square k of the sender to k2 of the receiver, both ways, interleaved
                    // (with one K the order of the one-K form).
                    for (int k = 0; k < KKmax; ++k) {
                        for (int k2 = 0; k2 < KKmax; ++k2) {
                            if (k < KKa && k2 < KKb && qab[k2 + KKb * k] > 0.0) {
                                h.rows.push_back(itf.entry(j, SIDE_IN, k2));
                                h.cols.push_back(itf.entry(i, SIDE_OUT, k));
                                h.vals.push_back(common / itf.pieces[i].area * qab[k2 + KKb * k]);
                            }
                            if (k < KKb && k2 < KKa && qba[k2 + KKa * k] > 0.0) {
                                h.rows.push_back(itf.entry(i, SIDE_IN, k2));
                                h.cols.push_back(itf.entry(j, SIDE_OUT, k));
                                h.vals.push_back(common / itf.pieces[j].area * qba[k2 + KKa * k]);
                            }
                        }
                    }
                }
            }
        }
        return h;
    }

    std::vector<std::vector<Neighbour>> piece_neighbours(const Interface& itf) {
        std::vector<std::vector<Neighbour>> out(itf.pieces.size());
        // The pieces of one (cell, face, part), by base cell.
        std::map<std::array<int, 3>, std::vector<int>> groups;
        for (int p = 0; p < static_cast<int>(itf.pieces.size()); ++p) {
            const PositionPiece& q = itf.pieces[p];
            groups[{q.cell, q.face, q.part}].push_back(p);
        }
        for (const auto& [key, members] : groups) {
            const int fi = itf.face_index(key[0], key[1]);
            const int nu = itf.face_nu[fi];
            const PlaneCoords pc = itf.plane(key[0], key[1]);
            std::map<int, std::vector<int>> by_cell;
            for (const int p : members) {
                by_cell[itf.pieces[p].iu + nu * itf.pieces[p].iv].push_back(p);
            }
            for (const int a : members) {
                const PositionPiece& pa = itf.pieces[a];
                Vec2 alo, ahi;
                set_bounds(pa.polygons, alo, ahi);
                for (int dv = -1; dv <= 1; ++dv) {
                    for (int du = -1; du <= 1; ++du) {
                        const int iu = pa.iu + du, iv = pa.iv + dv;
                        if (iu < 0 || iu >= nu || iv < 0 || iv >= itf.face_nv[fi]) {
                            continue;
                        }
                        const auto it = by_cell.find(iu + nu * iv);
                        if (it == by_cell.end()) {
                            continue;
                        }
                        for (const int b : it->second) {
                            if (b == a) {
                                continue;
                            }
                            const PositionPiece& pb = itf.pieces[b];
                            Vec2 blo, bhi;
                            set_bounds(pb.polygons, blo, bhi);
                            const Real ext = std::max({ahi.x - alo.x, ahi.y - alo.y,
                                                         bhi.x - blo.x, bhi.y - blo.y});
                            const Real tol = numerics().neighbour_edge * ext;
                            if (alo.x > bhi.x + tol || blo.x > ahi.x + tol ||
                                alo.y > bhi.y + tol || blo.y > ahi.y + tol) {
                                continue;
                            }
                            const Real shared =
                                shared_boundary(pa.polygons, pb.polygons, pc, tol);
                            if (shared > 0.0) {
                                out[a].push_back({b, shared});
                            }
                        }
                    }
                }
                std::sort(out[a].begin(), out[a].end(),
                          [](const Neighbour& x, const Neighbour& y) { return x.piece < y.piece; });
            }
        }
        return out;
    }

}  // namespace bolt
