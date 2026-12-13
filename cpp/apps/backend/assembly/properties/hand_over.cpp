// Property: the hand-over across a shared part and the table across the empty space, between cells of unequal grids,
// one turned (docs/implementation.md 3, 4). A floor (n 8, K 4) and a block (n 4, K 2) turned by 30 degrees on it.
//   (1) The hand-over's columns sum to 1 (a flux is handed over whole) and its rows sum to 1 (uniform light arrives as
//       uniform light) on the shared part; the table's columns plus the sink sum to 1 on the exposed parts; and the
//       table's weighted reciprocity sum |G nu - G' nu'| / sum G nu is 0 (its value at each rule of sub-directions s).
//   (2) Light that is not uniform over a piece (a linear ramp, one world field on the faces), handed over a shared part
//       and carried across the empty space, treated as uniform over each piece: the error against the exact transfer
//       (across the empty space: dense lines from the pieces' own points) is 0 in the limit of fine bins, at n = 4,
//       8, 16.
// Each line says the condition, what was measured, the theoretical value and the error; nothing is judged.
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


#include "../../../common/entry.hpp"
#include "../../../common/property_line.hpp"

using namespace bolt;
using bolt::setup::num;
using bolt::setup::property_line;
using bolt::setup::sci;

namespace {

    // The centroid of a piece, in the world.
    Vec3 centroid(const Interface& itf, int piece) {
        const PositionPiece& p = itf.pieces[piece];
        Vec2 sum{0.0, 0.0};
        Real total = 0.0;
        for (const Polygon& poly : p.polygons) {
            // The polygon's centroid by the fan from its first vertex.
            for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
                const Real a = 0.5 * cross(poly[i] - poly[0], poly[i + 1] - poly[0]);
                const Vec2 c =
                    (1.0 / 3.0) * Vec2{poly[0].x + poly[i].x + poly[i + 1].x, poly[0].y + poly[i].y + poly[i + 1].y};
                sum = sum + a * c;
                total += a;
            }
        }
        return itf.plane(p.cell, p.face).point((1.0 / total) * sum);
    }

    // A floor [-2, 2] x [-0.2, 0] x [-2, 2] (n 8, K 4) and a block half 0.7 x 0.5 x 0.7
    // on it, turned by `degrees` about the vertical, at count nb and K kb.
    std::vector<UnifiedCell> floor_and_block(int nf, int kf, int nb, int kb, Real degrees) {
        FieldBuildCounts passage;
        HandmadeCell floor_cell =
            diffuse_slab({2.0, 0.1, 2.0}, nf, kf, 3, {0.5, 0.5, 0.5}, SlabParts::RAYS_ONLY, passage);
        floor_cell.cell.placement.origin = {0.0, -0.1, 0.0};
        HandmadeCell block = diffuse_slab({0.7, 0.5, 0.7}, nb, kb, 2, {0.5, 0.5, 0.5}, SlabParts::RAYS_ONLY, passage);
        const Real a = degrees * PI / 180.0, c = std::cos(a), sn = std::sin(a);
        block.cell.placement.axis = {Vec3{c, 0.0, -sn}, Vec3{0.0, 1.0, 0.0}, Vec3{sn, 0.0, c}};
        block.cell.placement.origin = {0.3, 0.5, -0.2};
        return {floor_cell.cell, block.cell};
    }

    int reversed_entry(const Interface& itf, int e) {
        const int p = itf.entry_piece(e);
        return itf.entry(p, 1 - itf.entry_side(e), reversed_square(itf.entry_square(e), itf.K_of(itf.pieces[p].cell)));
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
            const auto it = m.find(static_cast<long>(reversed_entry(itf, col)) * ne + reversed_entry(itf, row));
            const Real back = it == m.end() ? 0.0 : it->second;
            diff += std::fabs(v * itf.measure(col) - back * itf.measure(row));
            total += v * itf.measure(col);
        }
        return diff / total;
    }

    void unequal_grids_and_a_turned_cell() {
        const std::vector<UnifiedCell> cells = floor_and_block(8, 4, 4, 2, 30.0);
        for (const int m : {8, 16, 32}) {
            const AssembledScene a = assemble(cells, m, 8);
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
                    worst_row = std::max<Real>(worst_row, std::fabs(row[e] / f.measure(e) - 1.0));
                }
            }
            property_line("the hand-over's columns and rows sum to 1 on the shared part",
                          "floor n 8 K 4 and a block n 4 K 2 turned by 30 degrees, hand-over lattice m " +
                              std::to_string(m),
                          std::to_string(shared_out) + " out-entries: worst |column sum - 1| " + sci(worst_col) + "; " +
                              std::to_string(shared_in) + " in-entries: worst |row sum - 1| " + sci(worst_row),
                          "1", sci(std::max(worst_col, worst_row)));
        }
        for (const int s : {1, 2, 4, 8}) {
            const AssembledScene a = assemble(cells, 8, s);
            const Interface& f = a.faces;
            std::vector<Real> col(a.numbering.entry_count, 0.0);
            for (std::size_t k = 0; k < a.table.G.vals.size(); ++k) {
                col[a.table.G.cols[k]] += a.table.G.vals[k];
            }
            Real worst = 0.0;
            for (int e = 0; e < a.numbering.entry_count; ++e) {
                const PositionPiece& p = f.pieces[f.entry_piece(e)];
                if (f.entry_side(e) == SIDE_OUT && !f.parts[p.part].shared) {
                    worst = std::max<Real>(worst, std::fabs(col[e] + a.table.sink[e] - 1.0) *
                                                      std::min<Real>(1.0, p.area / f.cell_area(f.entry_piece(e))));
                }
            }
            const Real r = reciprocity(f, a.table);
            property_line("the table's columns plus the sink sum to 1, and its weighted reciprocity is 0",
                          "floor n 8 K 4 and a block n 4 K 2 turned by 30 degrees, hand-over lattice m 8, table rule "
                          "of sub-directions s " +
                              std::to_string(s),
                          "worst |sum G + sink - 1| (in units of the out-entry's leaf) " + sci(worst) +
                              "; weighted reciprocity " + sci(r),
                          "1 and 0", sci(std::max(worst, r)));
        }
    }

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
    void exposed_lines(const Interface& itf, int sender, const Ramp& ramp, int L, int M, std::map<int, Real>& exact,
                       std::map<int, Real>& uniform) {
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
                    const Vec2 st{lo.x + (i + 0.5) / L * (hi.x - lo.x), lo.y + (j + 0.5) / L * (hi.y - lo.y)};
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
                    const Vec3 d =
                        face_square_direction(frame, {(k % K + (a + 0.5) / M) / K, (k / K + (b + 0.5) / M) / K}, true);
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
        const Ramp ramp{{0.35, 0.2, -0.3}, {0.0, 0.0, 0.0}};
        for (const int n : {4, 8, 16}) {
            const std::vector<UnifiedCell> cells = floor_and_block(n, 2, n, 2, 30.0);
            const AssembledScene a = assemble(cells, 64, 1);
            const Real hand = handover_premise(a, ramp);
            std::map<int, Real> exact, uniform;
            exposed_lines(a.faces, 1, ramp, 4, 6, exact, uniform);
            Real err = 0.0, total = 0.0;
            for (const auto& [e, v] : exact) {
                const auto it = uniform.find(e);
                err += std::fabs(v - (it == uniform.end() ? 0.0 : it->second));
                total += std::fabs(v);
            }
            property_line(
                "a linear field treated as uniform over each piece: the transfer error against the exact transfer",
                "floor and a block turned by 30 degrees, both n " + std::to_string(n) +
                    " K 2, ramp L = 1 + g.(x - x0), g (0.35, 0.2, -0.3)",
                "hand-over across the shared part " + sci(hand) +
                    "; across the empty space (dense lines from the pieces' points) " + sci(err / total),
                "0 as the bins are refined", sci(std::max(hand, err / total)));
        }
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    unequal_grids_and_a_turned_cell();
    premise_of_the_bins();
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
