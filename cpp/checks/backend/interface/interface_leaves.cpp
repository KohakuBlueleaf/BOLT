// Check (docs/implementation.md 3, "A face's grid may be refined"): on the hand-made
// refinement of six scenes no piece lies across a cut line, every piece is connected and
// the neighbours are symmetric with the lengths they share summing to the inner perimeter;
// a cell whose every face is split once everywhere is the cell at twice the count (pieces,
// hand-over and table).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <unordered_map>

#include "bolt/backend/empty/table.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/scene/scenes.hpp"
#include "common/configs.hpp"
#include "interface_checks.hpp"

using namespace bolt;
using namespace bolt::interface_checks;

namespace {

    // Neighbours: symmetric with the same length, and for each piece the lengths it shares
    // summing to its inner perimeter (its boundary less what lies on its part's open
    // support's boundary on that face). Returns the worst relative difference.
    Real neighbours_hold(const Interface& itf, long& pairs, int& asym) {
        const std::vector<std::vector<Neighbour>> nb = piece_neighbours(itf);
        pairs = 0;
        asym = 0;
        // The length of a set's boundary: its polygons' edges less the parts two of its
        // polygons share (counted from both), in the scene's units.
        auto edge_overlap = [](const Polygon& a, const Polygon& b, const PlaneCoords& pc,
                               Real tol) {
            Real total = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                const Vec2 p1 = a[i], p2 = a[(i + 1) % a.size()];
                const Vec2 e = p2 - p1;
                const Real len = std::sqrt(dot(e, e));
                if (len <= tol) {
                    continue;
                }
                const Vec2 u = (1.0 / len) * e;
                for (std::size_t j = 0; j < b.size(); ++j) {
                    const Vec2 q1 = b[j], q2 = b[(j + 1) % b.size()];
                    if (std::fabs(cross(u, q1 - p1)) > tol || std::fabs(cross(u, q2 - p1)) > tol) {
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
            return total;
        };
        auto perimeter = [&](const ConvexSet& s, const PlaneCoords& pc, Real tol) {
            Real total = 0.0;
            for (std::size_t i = 0; i < s.size(); ++i) {
                for (std::size_t k = 0; k < s[i].size(); ++k) {
                    total += length(pc.point(s[i][(k + 1) % s[i].size()]) - pc.point(s[i][k]));
                }
                for (std::size_t j = 0; j < s.size(); ++j) {
                    if (j != i) {
                        total -= edge_overlap(s[i], s[j], pc, tol);
                    }
                }
            }
            return total;
        };
        Real worst = 0.0;
        for (std::size_t a = 0; a < nb.size(); ++a) {
            for (const Neighbour& x : nb[a]) {
                pairs += 1;
                bool found = false;
                for (const Neighbour& y : nb[x.piece]) {
                    if (y.piece == static_cast<int>(a)) {
                        found = std::fabs(y.length - x.length) <=
                                numerics().check_neighbour_symmetric * x.length;
                    }
                }
                asym += found ? 0 : 1;
            }
        }
        // Inner perimeter: the piece's boundary less its overlap with the boundary of its
        // part's open support (that support's polygons on this face, their outer edges).
        for (std::size_t a = 0; a < nb.size(); ++a) {
            const PositionPiece& p = itf.pieces[a];
            const PlaneCoords pc = itf.plane(p.cell, p.face);
            const Part& part = itf.parts[p.part];
            const bool on_a = part.cell_a == p.cell && part.face_a == p.face;
            ConvexSet open = part.open;
            if (!on_a) {
                ConvexSet carried;
                const PlaneCoords from = itf.plane(part.cell_a, part.face_a);
                for (const Polygon& poly : open) {
                    Polygon q;
                    for (const Vec2 v : poly) {
                        q.push_back(pc.coords(from.point(v)));
                    }
                    carried.push_back(counter_clockwise(q));
                }
                open = carried;
            }
            const Real ext = extent(p.polygons[0]) + 1.0 / 1024.0 * 0.0;
            const Real tol = numerics().neighbour_edge * std::max<Real>(1.0, ext);
            // The open support's outer boundary, exactly: along each edge of its polygons, the
            // complement of the intervals that the other polygons' edges cover.
            struct Seg {
                Vec2 a, b;
            };
            std::vector<Seg> outer;
            for (std::size_t i = 0; i < open.size(); ++i) {
                for (std::size_t k = 0; k < open[i].size(); ++k) {
                    const Vec2 e0 = open[i][k], e1 = open[i][(k + 1) % open[i].size()];
                    const Vec2 e = e1 - e0;
                    const Real len = std::sqrt(dot(e, e));
                    if (len <= tol) {
                        continue;
                    }
                    const Vec2 u = (1.0 / len) * e;
                    std::vector<std::pair<Real, Real>> cov;
                    for (std::size_t j = 0; j < open.size(); ++j) {
                        if (j == i) {
                            continue;
                        }
                        for (std::size_t l = 0; l < open[j].size(); ++l) {
                            const Vec2 q1 = open[j][l], q2 = open[j][(l + 1) % open[j].size()];
                            if (std::fabs(cross(u, q1 - e0)) > tol ||
                                std::fabs(cross(u, q2 - e0)) > tol) {
                                continue;
                            }
                            const Real t0 = std::max<Real>(0.0, std::min(dot(u, q1 - e0), dot(u, q2 - e0)));
                            const Real t1 = std::min(len, std::max(dot(u, q1 - e0), dot(u, q2 - e0)));
                            if (t1 > t0) {
                                cov.push_back({t0, t1});
                            }
                        }
                    }
                    std::sort(cov.begin(), cov.end());
                    Real at = 0.0;
                    for (const auto& [t0, t1] : cov) {
                        if (t0 > at + tol) {
                            outer.push_back({e0 + at * u, e0 + t0 * u});
                        }
                        at = std::max(at, t1);
                    }
                    if (len > at + tol) {
                        outer.push_back({e0 + at * u, e1});
                    }
                }
            }
            const Real whole = perimeter(p.polygons, pc, tol);
            Real on_support = 0.0;
            for (const Polygon& poly : p.polygons) {
                for (const Seg& sg : outer) {
                    on_support += edge_overlap(poly, Polygon{sg.a, sg.b}, pc, tol) / 2.0;
                }
            }
            Real shared = 0.0;
            for (const Neighbour& x : nb[a]) {
                shared += x.length;
            }
            const Real inner = whole - on_support;
            worst = std::max<Real>(worst, std::fabs(shared - inner) / whole);
        }
        return worst;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    int failures = 0;
    // Refined grids (leaves): the hand-made refinement on six scenes: no piece across a cut
    // line, connected pieces, the neighbours.
    for (const char* name : {"room", "box", "sphere", "two_rooms", "grid_4", "prism"}) {
        const Scene s = scene_by_name(name, 4, 4);
        const std::vector<LeafSplit> splits = hand_refinement(s, 8, 4);
        const Interface itf = build_interface(s, 8, 4, {}, splits);
        long lines = 0;
        const long across = across_cuts(itf, lines);
        int disconnected = 0;
        for (const PositionPiece& q : itf.pieces) {
            disconnected += components(q.polygons).size() == 1 ? 0 : 1;
        }
        long pairs = 0;
        int asym = 0;
        const Real nbw = neighbours_hold(itf, pairs, asym);
        std::printf("  leaves: %-10s pieces %zu (uniform %zu); across a cut line %ld, "
                    "disconnected %d; neighbour pairs %ld, not symmetric %d, worst |shared - "
                    "inner perimeter| %.2e of the perimeter\n",
                    name, itf.pieces.size(), build_interface(s, 8, 4).pieces.size(), across,
                    disconnected, pairs, asym, nbw);
        failures += static_cast<int>(across) + disconnected + asym +
                    (nbw <= numerics().check_neighbour_perimeter ? 0 : 1);
    }
    // A cell whose every face is split once everywhere against the same cell given twice the
    // count (the twin boxes: cubes, so the counts are twice the others exactly): leaf (iu, iv, 1, x, y) is
    // base cell (2 iu + x, 2 iv + y); pieces, entries, hand-over and table compared.
    {
        const Scene s = configs::twin_boxes();
        std::vector<LeafSplit> splits;
        const Interface base = build_interface(s, 4, 3);
        for (int f = 0; f < base.face_count(1); ++f) {
            const int fi = base.face_index(1, f);
            for (int iv = 0; iv < base.face_nv[fi]; ++iv) {
                for (int iu = 0; iu < base.face_nu[fi]; ++iu) {
                    splits.push_back({1, f, iu, iv, {0, 0, 0}});
                }
            }
        }
        const Interface a = build_interface(s, 4, 3, {}, splits);
        const Interface b = build_interface(s, 4, 3, {{0, 0}, {8, 0}});
        int bad = 0;
        std::vector<int> map(a.pieces.size(), -1);
        Real worst_area = 0.0;
        for (std::size_t i = 0; i < a.pieces.size(); ++i) {
            const PositionPiece& p = a.pieces[i];
            const int fi = a.face_index(p.cell, p.face);
            const int iu = p.leaf.level == 1 ? 2 * p.iu + p.leaf.x : p.iu;
            const int iv = p.leaf.level == 1 ? 2 * p.iv + p.leaf.y : p.iv;
            // A grid cell holds several pieces of a part where the other side's leaves cut it
            // (common pieces): the piece is the one with the nearest centre.
            const auto centre = [](const PositionPiece& q) {
                Vec2 c{0.0, 0.0};
                int count = 0;
                for (const auto& polygon : q.polygons) {
                    for (const Vec2& v : polygon) {
                        c.x += v.x;
                        c.y += v.y;
                        count += 1;
                    }
                }
                return Vec2{c.x / count, c.y / count};
            };
            const Vec2 ci = centre(p);
            Real nearest = 0.0;
            for (const int j : b.grid[fi][iu + b.face_nu[fi] * iv]) {
                if (b.pieces[j].part == p.part) {
                    const Vec2 cj = centre(b.pieces[j]);
                    const Real d = (cj.x - ci.x) * (cj.x - ci.x) + (cj.y - ci.y) * (cj.y - ci.y);
                    if (map[i] < 0 || d < nearest) {
                        map[i] = j;
                        nearest = d;
                    }
                }
            }
            if (map[i] < 0) {
                bad += 1;
                continue;
            }
            worst_area = std::max<Real>(worst_area, std::fabs(b.pieces[map[i]].area - p.area) / p.area);
        }
        auto entry = [&](int e) {
            return b.entry(map[a.entry_piece(e)], a.entry_side(e), a.entry_square(e));
        };
        auto compare = [&](const Triplets& ta, const Triplets& tb, Real& worst) {
            std::unordered_map<long, Real> mb;
            const long ne = b.entry_count();
            for (std::size_t k = 0; k < tb.vals.size(); ++k) {
                mb[static_cast<long>(tb.rows[k]) * ne + tb.cols[k]] += tb.vals[k];
            }
            for (std::size_t k = 0; k < ta.vals.size(); ++k) {
                const auto it = mb.find(static_cast<long>(entry(ta.rows[k])) * ne + entry(ta.cols[k]));
                worst = std::max<Real>(worst, std::fabs(ta.vals[k] - (it == mb.end() ? 0.0 : it->second)));
            }
            return ta.vals.size() == tb.vals.size();
        };
        Real wh = 0.0, wg = 0.0, ws = 0.0;
        const bool hs = compare(hand_over(a, 32), hand_over(b, 32), wh);
        const EmptyTable ga = empty_table(a, 3), gb = empty_table(b, 3);
        const bool gs = compare(ga.G, gb.G, wg);
        for (int e = 0; e < a.entry_count(); ++e) {
            ws = std::max<Real>(ws, std::fabs(ga.sink[e] - gb.sink[entry(e)]));
        }
        const Real same = numerics().check_same_values;
        std::printf("  leaves: a cell split once everywhere against the cell at twice the count: "
                    "pieces %zu / %zu, unmatched %d, worst area %.2e; hand-over %s %.2e; table "
                    "%s %.2e, sink %.2e\n",
                    a.pieces.size(), b.pieces.size(), bad, worst_area,
                    hs ? "same sparsity, worst" : "OTHER sparsity", wh,
                    gs ? "same sparsity, worst" : "OTHER sparsity", wg, ws);
        failures += (bad == 0 && a.pieces.size() == b.pieces.size() && hs && gs &&
                       worst_area <= same && wh <= same && wg <= same && ws <= same)
                          ? 0
                          : 1;
    }
    std::printf("identity failures %d -> %s\n", failures, failures == 0 ? "holds" : "FAILS");
    return failures == 0 ? 0 : 1;
}
