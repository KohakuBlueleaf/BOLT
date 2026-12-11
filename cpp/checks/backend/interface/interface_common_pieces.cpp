// Check (docs/implementation.md 3, common pieces; 9, interface): on a part shared by two cells
// both have the same pieces, and the position hand-over across it is the identity. On the
// check configurations (two boxes of unaligned grids, a box turned on a slab, a room with a
// box, a blocked cube, twin boxes whose grids align) and on refined grids:
//   - every piece of a shared part has exactly one twin (symmetric), with the same area, and
//     the two overlap in all of it;
//   - the hand-over's columns sum to 1; a position value is the identity: each value is
//     between a piece and its twin and equals the direction part's share, bit for bit;
//   - the pieces of a part, a side each, sum to its open support (the dropped slivers booked);
//   - where the grids align (twin boxes) the interface is the same piece by piece, bit for bit,
//     with and without common pieces;
//   - a configuration turned and moved as a whole (each cell in its own frame) gives the same
//     pieces and the same hand-over, to rounding.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "bolt/backend/interface/interface.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/scene/scenes.hpp"
#include "common/configs.hpp"
#include "interface_checks.hpp"

using namespace bolt;
using namespace bolt::interface_checks;

namespace {

    int failures = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        failures += ok ? 0 : 1;
    }

    constexpr int M = 4;

    bool same_pieces(const Interface& a, const Interface& b) {
        if (a.pieces.size() != b.pieces.size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.pieces.size(); ++i) {
            const PositionPiece &p = a.pieces[i], &q = b.pieces[i];
            if (p.cell != q.cell || p.face != q.face || p.part != q.part || p.iu != q.iu ||
                p.iv != q.iv || !(p.leaf == q.leaf) || p.polygons.size() != q.polygons.size()) {
                return false;
            }
            for (std::size_t k = 0; k < p.polygons.size(); ++k) {
                if (p.polygons[k].size() != q.polygons[k].size()) {
                    return false;
                }
                for (std::size_t v = 0; v < p.polygons[k].size(); ++v) {
                    if (p.polygons[k][v].x != q.polygons[k][v].x ||
                        p.polygons[k][v].y != q.polygons[k][v].y) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // The identities of one interface with common pieces.
    void identities(const std::string& name, const Interface& itf) {
        // Twins.
        int missing = 0, asymmetric = 0, areas = 0, unshared = 0;
        Real overlap = 0.0;
        const auto plane = [&](int piece) {
            const PositionPiece& p = itf.pieces[static_cast<std::size_t>(piece)];
            return itf.plane(p.cell, p.face);
        };
        for (int i = 0; i < static_cast<int>(itf.pieces.size()); ++i) {
            const PositionPiece& p = itf.pieces[static_cast<std::size_t>(i)];
            const int j = itf.twin[static_cast<std::size_t>(i)];
            if (!itf.parts[static_cast<std::size_t>(p.part)].shared) {
                unshared += j >= 0 ? 1 : 0;
                continue;
            }
            if (j < 0) {
                missing += 1;
                continue;
            }
            const PositionPiece& q = itf.pieces[static_cast<std::size_t>(j)];
            asymmetric += itf.twin[static_cast<std::size_t>(j)] == i && q.part == p.part &&
                                  q.cell != p.cell
                              ? 0
                              : 1;
            areas += p.area == q.area ? 0 : 1;
            // The twin in this piece's coordinates: the overlap in the piece's own area.
            ConvexSet carried;
            const PlaneCoords from = plane(j), to = plane(i);
            for (const Polygon& poly : q.polygons) {
                Polygon w;
                for (const Vec2 v : poly) {
                    w.push_back(to.coords(from.point(v)));
                }
                carried.push_back(counter_clockwise(std::move(w)));
            }
            const Real common = area(intersect(p.polygons, carried));
            overlap = std::max(overlap, std::fabs(common - area(p.polygons)) / area(p.polygons));
        }
        std::printf("  %s: %zu pieces; no twin %d, not symmetric %d, areas differ %d, twin on an "
                    "exposed part %d; worst share of a piece not in its twin %.2e\n", name.c_str(),
                    itf.pieces.size(), missing, asymmetric, areas, unshared, overlap);
        expect(missing == 0 && asymmetric == 0 && areas == 0 && unshared == 0 &&
                   overlap < numerics().check_pieces_area,
               name + ": every piece of a shared part has one twin of its area");

        // The hand-over.
        const Triplets h = hand_over(itf, M);
        std::map<int, Real> column;
        for (std::size_t t = 0; t < h.vals.size(); ++t) {
            column[h.cols[t]] += h.vals[t];
        }
        Real worst = 0.0;
        for (const auto& [col, sum] : column) {
            worst = std::max(worst, std::fabs(sum - 1.0));
        }
        long not_identity = 0, values = 0;
        for (std::size_t t = 0; t < h.vals.size(); ++t) {
            const int col = h.cols[t], row = h.rows[t];
            const int i = itf.entry_piece(col), j = itf.entry_piece(row);
            const PositionPiece& p = itf.pieces[static_cast<std::size_t>(i)];
            const Part& part = itf.parts[static_cast<std::size_t>(p.part)];
            const bool a_to_b = p.cell == part.cell_a;
            const std::vector<Real> q = direction_hand_over(itf, part, a_to_b, M);
            const int KKr = itf.squares_of(itf.pieces[static_cast<std::size_t>(j)].cell);
            values += 1;
            not_identity += itf.twin[static_cast<std::size_t>(i)] == j &&
                                    h.vals[t] == q[static_cast<std::size_t>(
                                                     itf.entry_square(row) +
                                                     KKr * itf.entry_square(col))]
                                ? 0
                                : 1;
        }
        std::printf("    hand-over: %ld values, %ld not a twin's direction share; columns of a "
                    "shared part sum to 1 within %.2e\n", values, not_identity, worst);
        expect(not_identity == 0 && worst < numerics().check_handover_columns,
               name + ": the position hand-over is the identity, columns sum to 1");

        // The pieces of a part, a side each, sum to its open support.
        std::map<std::pair<int, int>, Real> sums, dropped;
        for (const PositionPiece& p : itf.pieces) {
            sums[{p.part, p.cell}] += p.area;
        }
        for (const DroppedPiece& d : itf.dropped) {
            dropped[{d.part, d.cell}] += d.area;
        }
        Real part_err = 0.0;
        for (const auto& [key, sum] : sums) {
            const Part& part = itf.parts[static_cast<std::size_t>(key.first)];
            if (!part.shared) {
                continue;
            }
            part_err = std::max(part_err, std::fabs(sum + dropped[key] - part.open_area) /
                                              std::max<Real>(part.open_area, 1e-300));
        }
        std::printf("    the pieces of a shared part sum to its open support within %.2e\n",
                    part_err);
        expect(part_err < numerics().check_pieces_area,
               name + ": a side's pieces sum to the part's open support");
    }

    // The same configuration turned and moved: the same pieces and hand-over.
    void rigid(const std::string& name, const std::vector<AssemblyCell>& cells) {
        const Interface a = build_interface(cells, {}, true);
        const Interface b = build_interface(configs::placed_cells(cells), {}, true);
        std::vector<Real> aa, bb;
        for (const PositionPiece& p : a.pieces) {
            aa.push_back(p.area);
        }
        for (const PositionPiece& p : b.pieces) {
            bb.push_back(p.area);
        }
        std::sort(aa.begin(), aa.end());
        std::sort(bb.begin(), bb.end());
        Real worst = 0.0;
        for (std::size_t i = 0; i < std::min(aa.size(), bb.size()); ++i) {
            worst = std::max(worst, std::fabs(aa[i] - bb[i]) / aa[i]);
        }
        const std::size_t ha = hand_over(a, M).vals.size(), hb = hand_over(b, M).vals.size();
        std::printf("  %s: placed cell by cell: %zu / %zu pieces, areas %.2e, hand-over values %zu / "
                    "%zu\n", name.c_str(), a.pieces.size(), b.pieces.size(), worst, ha, hb);
        expect(a.pieces.size() == b.pieces.size() && ha == hb &&
                   worst < numerics().check_invariance,
               name + ": cells placed by their own rigid motions give the same pieces and hand-over");
    }

}  // namespace

int main() {
    std::printf("common pieces on the check configurations\n");
    for (const Scene& s : configs::all()) {
        for (const int n : {4, 8}) {
            const std::vector<AssemblyCell> cells = assembly_cells(s, n, 4);
            const Interface c = build_interface(cells, {}, true);
            identities(s.name + " n " + std::to_string(n), c);
        }
        rigid(s.name, assembly_cells(s, 6, 4));
    }
    // Refined grids.
    for (const char* name : {"room", "box"}) {
        const Scene s = scene_by_name(name, 4, 4);
        const std::vector<LeafSplit> splits = hand_refinement(s, 8, 4);
        const Interface c = build_interface(assembly_cells(s, 8, 4), splits, true);
        identities(std::string(name) + " refined", c);
    }
    // Where the grids align the interface is the same with and without.
    {
        const Scene s = configs::twin_boxes();
        const std::vector<AssemblyCell> cells = assembly_cells(s, 8, 4);
        const Interface off = build_interface(cells), on = build_interface(cells, {}, true);
        std::printf("  twin boxes (equal grids): %zu / %zu pieces\n", off.pieces.size(),
                    on.pieces.size());
        expect(same_pieces(off, on), "twin boxes: the same pieces with and without common pieces");
        const Scene u = configs::two_boxes();
        const Interface uoff = build_interface(assembly_cells(u, 8, 4)),
                        uon = build_interface(assembly_cells(u, 8, 4), {}, true);
        std::printf("  two boxes (unaligned grids): %zu pieces without, %zu with\n",
                    uoff.pieces.size(), uon.pieces.size());
        expect(uon.pieces.size() > uoff.pieces.size(),
               "two boxes: unaligned grids give more pieces (the common refinement)");
    }
    std::printf("%s\n", failures == 0 ? "all ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}
