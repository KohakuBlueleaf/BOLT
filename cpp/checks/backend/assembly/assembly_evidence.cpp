// Check (docs/implementation.md 9: what a check must be): the faces' assembly from
// the unified cells' placements and geometry, three ways.
//  (a) A room put together from hand-written unified cells (five diffuse slabs and a
//      lamp slab, each with its placement) gives the same pieces as the scene `room`
//      through the scene's own cells, bit for bit; the hand-over and the table are
//      compared value by value (bit equal, and the largest difference).
//  (b) Two cells whose grids differ (n 8, K 4 under n 4, K 2) and one turned 30 degrees:
//      the hand-over's columns sum to 1 and its rows (uniform light arrives as uniform
//      light) sum to 1, at three direction lattices; the table's columns plus the sink
//      sum to 1, its reciprocity falls with q.
//  (c) The premise of the position bins, measured: light that is not uniform over a
//      piece (a linear ramp, one world field on the faces) handed over a shared part
//      and carried across the empty space; the error of treating each piece as
//      uniform, against the exact transfer, at n 4, 8 and 16: it falls with the bins.
//      Across the empty space the exact transfer is dense lines from the pieces' own
//      points.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <unordered_map>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/frontend/handmade/cells.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    int failures = 0;

    void expect(bool ok, const char* what) {
        std::printf("  %-76s %s\n", what, ok ? "ok" : "FAILED");
        failures += ok ? 0 : 1;
    }

    bool same_bits(const ConvexSet& a, const ConvexSet& b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i].size() != b[i].size()) {
                return false;
            }
            for (std::size_t j = 0; j < a[i].size(); ++j) {
                if (a[i][j].x != b[i][j].x || a[i][j].y != b[i][j].y) {
                    return false;
                }
            }
        }
        return true;
    }

    // Two triplet lists of the same sparsity compared value by value: the number equal
    // bit for bit and the largest difference; -1 in `worst` when the sparsity differs.
    void compare_triplets(const Triplets& a, const Triplets& b, long& bits, Real& worst) {
        bits = 0;
        worst = 0.0;
        if (a.vals.size() != b.vals.size()) {
            worst = -1.0;
            return;
        }
        for (std::size_t k = 0; k < a.vals.size(); ++k) {
            if (a.rows[k] != b.rows[k] || a.cols[k] != b.cols[k]) {
                worst = -1.0;
                return;
            }
            bits += a.vals[k] == b.vals[k] ? 1 : 0;
            worst = std::max<Real>(worst, std::fabs(a.vals[k] - b.vals[k]));
        }
    }

    // The centroid of a piece, in the world.
    Vec3 centroid(const Interface& itf, int piece) {
        const PositionPiece& p = itf.pieces[piece];
        Vec2 sum{0.0, 0.0};
        Real total = 0.0;
        for (const Polygon& poly : p.polygons) {
            // The polygon's centroid by the fan from its first vertex.
            for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                const Real a = 0.5 * cross(poly[i] - poly[0], poly[i + 1] - poly[0]);
                const Vec2 c = (1.0 / 3.0) * Vec2{poly[0].x + poly[i].x + poly[i + 1].x,
                                                  poly[0].y + poly[i].y + poly[i + 1].y};
                sum = sum + a * c;
                total += a;
            }
        }
        return itf.plane(p.cell, p.face).point((1.0 / total) * sum);
    }

    // (a) ----------------------------------------------------------------------------

    void room_from_handmade() {
        std::printf("(a) the room from hand-written cells against the scene room (n 8, K 4):\n");
        const int n = 8, K = 4, m = 8, q = 4, s = 8;
        const Scene room = scene_by_name("room", 4, 4);
        // Each slab's surface lies in the face that looks into the room.
        const int inward[6] = {3, 2, 1, 0, 5, 4};  // floor, ceiling, x0, x1, z0, z1
        FieldBuildCounts passage;
        std::vector<UnifiedCell> cells;
        for (std::size_t i = 0; i < room.regions.size(); ++i) {
            const Region& r = room.regions[i];
            HandmadeCell h =
                r.name == "ceiling"
                    ? lamp(r.half, n, K, inward[i], {0.4, 0.4}, {0.6, 0.6}, {5.0, 5.0, 5.0})
                    : diffuse_slab(r.half, n, K, inward[i], {0.5, 0.5, 0.5},
                                   SlabParts::RAYS_ONLY, passage);
            h.cell.placement.origin = r.centre;
            h.cell.placement.axis = r.axis;
            cells.push_back(std::move(h.cell));
        }
        const AssembledScene a = assemble(cells, m, q, s);
        const Interface b = build_interface(room, n, K);
        const Interface& f = a.faces;
        bool grids = f.face_nu == b.face_nu && f.face_nv == b.face_nv;
        bool pieces = f.pieces.size() == b.pieces.size();
        long equal = 0;
        for (std::size_t i = 0; pieces && i < b.pieces.size(); ++i) {
            const PositionPiece &p = f.pieces[i], &r = b.pieces[i];
            const bool same = p.cell == r.cell && p.face == r.face && p.part == r.part &&
                              p.iu == r.iu && p.iv == r.iv && p.leaf == r.leaf &&
                              p.area == r.area && same_bits(p.polygons, r.polygons);
            equal += same ? 1 : 0;
        }
        bool parts = f.parts.size() == b.parts.size();
        for (std::size_t i = 0; parts && i < b.parts.size(); ++i) {
            parts = parts && f.parts[i].shared == b.parts[i].shared &&
                    f.parts[i].cell_a == b.parts[i].cell_a &&
                    f.parts[i].cell_b == b.parts[i].cell_b &&
                    f.parts[i].area == b.parts[i].area &&
                    f.parts[i].open_area == b.parts[i].open_area &&
                    same_bits(f.parts[i].region, b.parts[i].region) &&
                    same_bits(f.parts[i].open, b.parts[i].open);
        }
        std::printf("  grids %s; parts %zu (bit equal: %s); pieces %zu, bit equal %ld\n",
                    grids ? "equal" : "DIFFER", f.parts.size(), parts ? "all" : "NOT all",
                    f.pieces.size(), equal);
        expect(grids && parts && pieces && equal == static_cast<long>(b.pieces.size()),
               "pieces, parts and grids equal bit for bit");
        long bits = 0;
        Real worst = 0.0;
        compare_triplets(a.handover, hand_over(b, m), bits, worst);
        std::printf("  hand-over: %zu values, %ld bit equal, largest difference %.2e\n",
                    a.handover.vals.size(), bits, worst);
        expect(worst >= 0.0 && worst <= numerics().check_same_values, "hand-over equal");
        const EmptyTable tb = empty_table(b, q, s);
        compare_triplets(a.table.G, tb.G, bits, worst);
        Real sink = 0.0;
        for (std::size_t e = 0; e < tb.sink.size(); ++e) {
            sink = std::max<Real>(sink, std::fabs(a.table.sink[e] - tb.sink[e]));
        }
        std::printf("  table (q %d): %zu values, %ld bit equal, largest difference %.2e, "
                    "sink %.2e\n", q, a.table.G.vals.size(), bits, worst, sink);
        expect(worst >= 0.0 && worst <= numerics().check_same_values &&
                   sink <= numerics().check_same_values,
               "table equal");
    }

    // (b) ----------------------------------------------------------------------------

    // A floor [-2, 2] x [-0.2, 0] x [-2, 2] (n 8, K 4) and a block half 0.7 x 0.5 x 0.7
    // on it, turned by `degrees` about the vertical, at count nb and K kb.
    std::vector<UnifiedCell> floor_and_block(int nf, int kf, int nb, int kb, Real degrees) {
        FieldBuildCounts passage;
        HandmadeCell floor_cell = diffuse_slab({2.0, 0.1, 2.0}, nf, kf, 3, {0.5, 0.5, 0.5},
                                               SlabParts::RAYS_ONLY, passage);
        floor_cell.cell.placement.origin = {0.0, -0.1, 0.0};
        HandmadeCell block = diffuse_slab({0.7, 0.5, 0.7}, nb, kb, 2, {0.5, 0.5, 0.5},
                                          SlabParts::RAYS_ONLY, passage);
        const Real a = degrees * PI / 180.0, c = std::cos(a), sn = std::sin(a);
        block.cell.placement.axis = {Vec3{c, 0.0, -sn}, Vec3{0.0, 1.0, 0.0}, Vec3{sn, 0.0, c}};
        block.cell.placement.origin = {0.3, 0.5, -0.2};
        return {floor_cell.cell, block.cell};
    }

    int reversed_entry(const Interface& itf, int e) {
        const int p = itf.entry_piece(e);
        return itf.entry(p, 1 - itf.entry_side(e),
                         reversed_square(itf.entry_square(e), itf.K_of(itf.pieces[p].cell)));
    }

    // The table's reciprocity: G nu symmetric under reversal, the relative L1 difference.
    Real reciprocity(const Interface& itf, const EmptyTable& t) {
        const long ne = itf.entry_count();
        std::unordered_map<long, Real> m;
        for (std::size_t k = 0; k < t.G.vals.size(); ++k) {
            m[static_cast<long>(t.G.rows[k]) * ne + t.G.cols[k]] += t.G.vals[k];
        }
        Real diff = 0.0, total = 0.0;
        for (const auto& [key, v] : m) {
            const int row = static_cast<int>(key / ne), col = static_cast<int>(key % ne);
            const auto it = m.find(static_cast<long>(reversed_entry(itf, col)) * ne +
                                   reversed_entry(itf, row));
            const Real back = it == m.end() ? 0.0 : it->second;
            diff += std::fabs(v * itf.measure(col) - back * itf.measure(row));
            total += v * itf.measure(col);
        }
        return diff / total;
    }

    void unequal_grids_and_a_turned_cell() {
        std::printf("(b) floor (n 8, K 4) and a block (n 4, K 2) turned 30 degrees on it:\n");
        const std::vector<UnifiedCell> cells = floor_and_block(8, 4, 4, 2, 30.0);
        for (const int m : {8, 16, 32}) {
            const AssembledScene a = assemble(cells, m, 2, 8);
            const Interface& f = a.faces;
            std::vector<Real> col(a.numbering.entry_count, 0.0), row(a.numbering.entry_count, 0.0);
            for (std::size_t k = 0; k < a.handover.vals.size(); ++k) {
                col[a.handover.cols[k]] += a.handover.vals[k];
                row[a.handover.rows[k]] += a.handover.vals[k] * f.measure(a.handover.cols[k]);
            }
            Real worst_col = 0.0, worst_row = 0.0;
            long shared_in = 0, shared_out = 0;
            for (int e = 0; e < a.numbering.entry_count; ++e) {
                if (!f.parts[f.pieces[f.entry_piece(e)].part].shared) {
                    continue;
                }
                if (f.entry_side(e) == SIDE_OUT) {
                    shared_out += 1;
                    worst_col = std::max<Real>(worst_col, std::fabs(col[e] - 1.0));
                } else {
                    shared_in += 1;
                    worst_row = std::max<Real>(worst_row,
                                               std::fabs(row[e] / f.measure(e) - 1.0));
                }
            }
            std::printf("  hand-over m %2d: %ld out-entries, worst |column - 1| %.2e; %ld "
                        "in-entries, worst |row - 1| %.2e\n", m, shared_out, worst_col,
                        shared_in, worst_row);
            expect(worst_col <= numerics().check_handover_columns, "hand-over columns sum to 1");
            expect(worst_row <= numerics().check_handover_columns,
                   "hand-over rows (uniform light arrives uniform) sum to 1");
        }
        Real prev = INFINITY;
        for (const int q : {2, 4, 8}) {
            const AssembledScene a = assemble(cells, 8, q, 8);
            const Interface& f = a.faces;
            std::vector<Real> col(a.numbering.entry_count, 0.0);
            for (std::size_t k = 0; k < a.table.G.vals.size(); ++k) {
                col[a.table.G.cols[k]] += a.table.G.vals[k];
            }
            Real worst = 0.0;
            for (int e = 0; e < a.numbering.entry_count; ++e) {
                const PositionPiece& p = f.pieces[f.entry_piece(e)];
                if (f.entry_side(e) == SIDE_OUT && !f.parts[p.part].shared) {
                    worst = std::max<Real>(
                        worst, std::fabs(col[e] + a.table.sink[e] - 1.0) *
                                   std::min<Real>(1.0, p.area / f.leaf_area(f.entry_piece(e))));
                }
            }
            const Real r = reciprocity(f, a.table);
            std::printf("  table q %d: worst |sum G + sink - 1| %.2e, reciprocity %.3e\n", q,
                        worst, r);
            expect(worst <= numerics().check_table_sum, "table columns plus the sink sum to 1");
            expect(r < prev, "table reciprocity falls with q");
            prev = r;
        }
    }

    // (c) ----------------------------------------------------------------------------

    // The world field of the ramp: L = 1 + g . (x - x0), the same on every face.
    struct Ramp {
        Vec3 g, x0;
        Real operator()(Vec3 x) const { return 1.0 + dot(g, x - x0); }
    };

    // The error of treating each piece's light as uniform (its centroid's value, the exact
    // mean of the ramp over it), against the exact transfer, over the shared parts: the
    // hand-over of the out-entries' fluxes against the exact flux of each in-entry.
    Real handover_premise(const AssembledScene& a, const Ramp& ramp) {
        const Interface& f = a.faces;
        std::vector<Real> flux(a.numbering.entry_count, 0.0);
        for (int e = 0; e < a.numbering.entry_count; ++e) {
            if (f.entry_side(e) == SIDE_OUT) {
                flux[e] = ramp(centroid(f, f.entry_piece(e))) * f.measure(e);
            }
        }
        std::vector<Real> got(a.numbering.entry_count, 0.0);
        for (std::size_t k = 0; k < a.handover.vals.size(); ++k) {
            got[a.handover.rows[k]] += a.handover.vals[k] * flux[a.handover.cols[k]];
        }
        Real err = 0.0, total = 0.0;
        for (int e = 0; e < a.numbering.entry_count; ++e) {
            if (f.entry_side(e) == SIDE_IN && f.parts[f.pieces[f.entry_piece(e)].part].shared) {
                const Real exact = ramp(centroid(f, f.entry_piece(e))) * f.measure(e);
                err += std::fabs(got[e] - exact);
                total += std::fabs(exact);
            }
        }
        return err / total;
    }

    // Dense lines from the out-entries of the exposed parts of cell `sender`: each
    // out-entry's piece is covered by an L x L lattice (kept where inside), its square by
    // an M x M lattice of directions; each line carries the ramp at its start over the
    // lines of its entry times the entry's measure, and lands by the nearest front face
    // of another cell and find_entry. Returns by in-entry the flux of the ramp and of the
    // ramp's mean over the entry's lattice points (the piece uniform).
    void exposed_lines(const Interface& itf, int sender, const Ramp& ramp, int L, int M,
                       std::map<int, Real>& exact, std::map<int, Real>& uniform) {
        const int R = static_cast<int>(itf.regions.size());
        for (int e = 0; e < itf.entry_count(); ++e) {
            const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
            if (p.cell != sender || itf.entry_side(e) != SIDE_OUT || itf.parts[p.part].shared) {
                continue;
            }
            const PlaneCoords pe = itf.plane(p.cell, p.face);
            const Frame frame = itf.regions[p.cell].frame(p.face);
            const int K = itf.K_of(p.cell), k = itf.entry_square(e);
            Vec2 lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
            for (const Polygon& poly : p.polygons) {
                Vec2 a, b;
                bounds(poly, a, b);
                lo = {std::min(lo.x, a.x), std::min(lo.y, a.y)};
                hi = {std::max(hi.x, b.x), std::max(hi.y, b.y)};
            }
            std::vector<Vec3> starts;
            Real mean = 0.0;
            for (int j = 0; j < L; ++j) {
                for (int i = 0; i < L; ++i) {
                    const Vec2 st{lo.x + (i + 0.5) / L * (hi.x - lo.x),
                                  lo.y + (j + 0.5) / L * (hi.y - lo.y)};
                    bool in = false;
                    for (const Polygon& poly : p.polygons) {
                        in = in || inside_margin(poly, st) > 0.0;
                    }
                    if (in) {
                        starts.push_back(pe.point(st));
                        mean += ramp(starts.back());
                    }
                }
            }
            mean /= static_cast<Real>(starts.size());
            const Real w = itf.measure(e) / (static_cast<Real>(starts.size()) * M * M);
            for (int b = 0; b < M; ++b) {
                for (int a = 0; a < M; ++a) {
                    const Vec3 d = face_square_direction(
                        frame, {(k % K + (a + 0.5) / M) / K, (k / K + (b + 0.5) / M) / K}, true);
                    for (const Vec3 x : starts) {
                        Real best = INFINITY;
                        int bc = -1, bf = -1;
                        for (int c = 0; c < R; ++c) {
                            if (c == p.cell) {
                                continue;
                            }
                            for (int f = 0; f < itf.face_count(c); ++f) {
                                const RegionFace rf = itf.regions[c].face(f);
                                const Real dn = dot(d, rf.normal);
                                if (!(dn < 0.0)) {
                                    continue;
                                }
                                const Real tt = dot(rf.origin - x, rf.normal) / dn;
                                if (!(tt > 0.0) || tt >= best) {
                                    continue;
                                }
                                const Vec2 st = itf.plane(c, f).coords(x + tt * d);
                                if (face_holds(itf.regions[c], f, st)) {
                                    best = tt;
                                    bc = c;
                                    bf = f;
                                }
                            }
                        }
                        if (bc < 0) {
                            continue;
                        }
                        const int hit = find_entry_at(itf, bc, bf, x + best * d, d);
                        if (hit >= 0) {
                            exact[hit] += w * ramp(x);
                            uniform[hit] += w * mean;
                        }
                    }
                }
            }
        }
    }

    void premise_of_the_bins() {
        std::printf("(c) light not uniform over a piece (a linear ramp), n 4, 8, 16 "
                    "(the block turned 30 degrees, K 2):\n");
        const Ramp ramp{{0.35, 0.2, -0.3}, {0.0, 0.0, 0.0}};
        Real prev_hand = INFINITY, prev_space = INFINITY;
        std::printf("  n   hand-over shared part   empty space (dense lines, uniform piece against ramp)\n");
        for (const int n : {4, 8, 16}) {
            const std::vector<UnifiedCell> cells = floor_and_block(n, 2, n, 2, 30.0);
            const AssembledScene a = assemble(cells, 64, 2, 1);
            const Real hand = handover_premise(a, ramp);
            std::map<int, Real> exact, uniform;
            exposed_lines(a.faces, 1, ramp, 4, 6, exact, uniform);
            Real err = 0.0, total = 0.0;
            for (const auto& [e, v] : exact) {
                const auto it = uniform.find(e);
                err += std::fabs(v - (it == uniform.end() ? 0.0 : it->second));
                total += std::fabs(v);
            }
            const Real space = err / total;
            std::printf("  %2d  %.3e               %.3e\n", n, hand, space);
            expect(hand < prev_hand, "the hand-over's error falls as the bins get finer");
            expect(space < prev_space, "the empty space's error falls as the bins get finer");
            prev_hand = hand;
            prev_space = space;
        }
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    room_from_handmade();
    unequal_grids_and_a_turned_cell();
    premise_of_the_bins();
    std::printf("failures %d -> %s\n", failures, failures == 0 ? "holds" : "FAILS");
    return failures == 0 ? 0 : 1;
}
