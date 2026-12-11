// Check (docs/implementation.md 6.2, 6.4): the differences of the solved light on
// unified cells, by global entry.
// (a) A light LINEAR in position on a face whose grid is refined to two levels in one
//     place: D_pos over the piece's own width times the gradient is 1 for every piece
//     that has a neighbour along the gradient, between equal leaves and between leaves of
//     different widths (the factor 2 w_e / (w_e + w_n)), all three channels. A truth that
//     does not come from the code: the light is a formula of the piece's centre.
// (b) The in-entries by the hand-over and the table: two touching boxes with a refined
//     face, an arbitrary light and an arbitrary laid light, the in-entries' D_pos and
//     D_dir against a recomputation from the hand-over's and the table's triplets
//     (one thing computed twice); on a shared part, where each in-entry is handed by
//     exactly one out-entry in full, the in-entry's D_pos is that out-entry's and its
//     D_dir is 0 plus the out-entry's (0 for an out-entry).
// (c) The room solved with the lamp side's right-hand side: the differences printed
//     against the radiance (no bar: what they are on a real solution).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/backend/solve/differences.hpp"
#include "bolt/backend/solve/solve.hpp"
#include "bolt/backend/solve/transport.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "fieldsolve_cells.hpp"

using namespace bolt;
using namespace bolt::fieldsolve_cells;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    // The area centroid of a piece in its face's coordinates.
    Vec2 centroid(const ConvexSet& polygons) {
        Real a = 0.0, cx = 0.0, cy = 0.0;
        for (const Polygon& poly : polygons) {
            for (std::size_t i = 0; i < poly.size(); ++i) {
                const Vec2 p = poly[i], q = poly[(i + 1) % poly.size()];
                const Real w = p.x * q.y - q.x * p.y;
                a += w;
                cx += (p.x + q.x) * w;
                cy += (p.y + q.y) * w;
            }
        }
        return {cx / (3.0 * a), cy / (3.0 * a)};
    }

    UnifiedCell box_with_toy(Vec3 half, int n, int K, Vec3 centre) {
        return box_cell(half, n, K, centre,
                        [K](const CellEntries& e) { return toy_part(e, K, false); });
    }

    // A solution with the given out-entry fluxes: xu, in_field = H u (no laid light) or
    // with a laid light on the in-entries.
    FieldSolution solution_of(const AssembledScene& scene, std::vector<Colour> u,
                              const std::vector<Colour>& laid) {
        FieldSolution f;
        f.u = std::move(u);
        const Transport t = make_transport(scene);
        apply_transport(t, f.u, f.xu);
        f.in_field.resize(f.xu.size());
        for (std::size_t k = 0; k < f.xu.size(); ++k) {
            f.in_field[k] = f.xu[k] + (laid.empty() ? Colour{} : laid[k]);
        }
        return f;
    }

    // (a)
    void check_linear() {
        std::printf("(a) a light linear in position on a face refined to two levels\n");
        const int n = 4, K = 2;
        std::vector<UnifiedCell> cells{box_with_toy({1.0, 1.0, 1.0}, n, K, {0.0, 0.0, 0.0})};
        const std::vector<LeafSplit> splits = {{0, 3, 1, 1, {0, 0, 0}}, {0, 3, 1, 1, {1, 0, 0}},
                                               {0, 3, 2, 2, {0, 0, 0}}};
        AssembledScene scene = assemble(cells, 4, 4, 4, splits);
        const CellEntries& e = scene.cell_entries[0];
        const FaceGeometry& face = cells[0].geometry.faces[3];
        const Colour g{0.7, -1.3, 0.4};
        const Colour a0{2.0, 3.0, 1.5};
        std::vector<Colour> u(static_cast<std::size_t>(scene.numbering.unknown_count));
        std::vector<Real> x(e.pieces.size(), 0.0);
        int levels[3] = {0, 0, 0};
        for (std::size_t p = 0; p < e.pieces.size(); ++p) {
            const EntryPiece& pc = e.pieces[p];
            x[p] = cells[0].geometry.faces[static_cast<std::size_t>(pc.face)]
                       .point(centroid(pc.polygons)).x;
            if (pc.face == 3) {
                levels[std::min(pc.leaf.level, 2)] += 1;
            }
            for (int k = 0; k < e.out_group[p].count; ++k) {
                const int local = e.out_group[p].first + k;
                const Colour L = pc.face == 3 ? a0 + x[p] * g : Colour{1.0, 1.0, 1.0};
                u[static_cast<std::size_t>(scene.numbering.out_global[0][static_cast<std::size_t>(local)])] =
                    e.out_measure[static_cast<std::size_t>(local)] * L;
            }
        }
        FieldSolution f = solution_of(scene, u, {});
        make_differences(scene, f);
        const Real bar = numerics().check_dpos_linear;
        long tested = 0, mixed = 0;
        Real worst = 0.0;
        for (std::size_t p = 0; p < e.pieces.size(); ++p) {
            const EntryPiece& pe = e.pieces[p];
            if (pe.face != 3) {
                continue;
            }
            const Real we = (length(face.ev) / face.grid.nv) * std::ldexp(Real(1), -pe.leaf.level);
            bool along = false, unequal = false;
            for (const EntryNeighbour& nb : e.neighbours[p]) {
                const EntryPiece& pn = e.pieces[static_cast<std::size_t>(nb.piece)];
                const Real wn = (length(face.ev) / face.grid.nv) * std::ldexp(Real(1), -pn.leaf.level);
                const bool same_leaf = pn.iu == pe.iu && pn.iv == pe.iv && pn.leaf == pe.leaf;
                const Real dx = std::fabs(x[static_cast<std::size_t>(nb.piece)] - x[p]);
                if (!same_leaf && std::fabs(2.0 * dx - (we + wn)) <= bar * (we + wn)) {
                    along = true;
                    unequal = unequal || pn.leaf.level != pe.leaf.level;
                }
            }
            if (!along) {
                continue;
            }
            ++tested;
            mixed += unequal ? 1 : 0;
            for (int k = 0; k < e.out_group[p].count; ++k) {
                const std::size_t ge = static_cast<std::size_t>(
                    scene.numbering.out_global[0][static_cast<std::size_t>(e.out_group[p].first + k)]);
                for (int ch = 0; ch < 3; ++ch) {
                    const Real want = std::fabs(g[ch]) * we;
                    worst = std::max(worst, std::fabs(f.d_pos[ge][ch] - want) / want);
                }
            }
        }
        std::printf("  leaves of the face: %d of level 0, %d of level 1, %d of level 2; %ld pieces "
                    "with a neighbour along the gradient (%ld beside a leaf of another width); "
                    "worst |D_pos - gradient x width| / (gradient x width) %.2e\n",
                    levels[0], levels[1], levels[2], tested, mixed, worst);
        expect(tested > 0 && mixed > 0 && worst <= bar,
               "D_pos over the piece's own width times the gradient is 1, across leaf sizes");
        Real dir = 0.0;
        for (const Colour& c : f.d_dir) {
            dir = std::max(dir, std::max({c.x, c.y, c.z}));
        }
        std::printf("  D_dir of the out-entries: largest %.1e\n", dir);
    }

    // (b)
    void check_hand_over() {
        std::printf("(b) the in-entries by the hand-over and the table\n");
        const int n = 2, K = 2;
        std::vector<UnifiedCell> cells{box_with_toy({1.0, 1.0, 1.0}, n, K, {0.0, 0.0, 0.0}),
                                       box_with_toy({1.0, 0.5, 1.0}, n, K, {0.0, 1.5, 0.0})};
        AssembledScene scene = assemble(cells, 4, 4, 4);
        const EntryNumbering& num = scene.numbering;
        const std::size_t nE = static_cast<std::size_t>(num.entry_count);
        std::vector<Colour> u(static_cast<std::size_t>(num.unknown_count)), laid = u;
        for (std::size_t k = 0; k < nE; ++k) {
            if (scene.faces.entry_side(static_cast<int>(k)) == SIDE_OUT) {
                u[k] = scene.measure(static_cast<int>(k)) *
                       Colour{1.0 + 0.37 * ((k * 7) % 11), 0.5 + 0.21 * ((k * 5) % 13), 2.0};
            } else if (k % 3 == 0) {
                laid[k] = 0.01 * scene.measure(static_cast<int>(k)) * Colour{1.0, 2.0, 3.0};
            }
        }
        FieldSolution f = solution_of(scene, u, laid);
        long unplaced = 0;
        make_differences(scene, f, &unplaced);
        // The recomputation from the triplets.
        std::vector<Colour> pos(nE), dir(nE);
        {
            std::vector<Triplets> lists{scene.handover, scene.table.G};
            std::vector<Real> placed(nE, 0.0);
            for (const Triplets& t : lists) {
                for (std::size_t k = 0; k < t.vals.size(); ++k) {
                    placed[static_cast<std::size_t>(t.rows[k])] +=
                        t.vals[k] * scene.measure(t.cols[k]) / scene.measure(t.rows[k]);
                }
            }
            std::vector<Colour> L(nE), rest(nE);
            for (std::size_t i = 0; i < nE; ++i) {
                if (scene.faces.entry_side(static_cast<int>(i)) == SIDE_OUT) {
                    L[i] = (1.0 / scene.measure(static_cast<int>(i))) * u[i];
                } else {
                    const Real r = std::max(Real(0), 1.0 - placed[i]);
                    if (r > 0.0) {
                        rest[i] = (1.0 / (r * scene.measure(static_cast<int>(i)))) * laid[i];
                    }
                    const Colour mean = (1.0 / scene.measure(static_cast<int>(i))) * (f.xu[i] + laid[i]);
                    dir[i] = r * Colour{std::fabs(rest[i].x - mean.x), std::fabs(rest[i].y - mean.y),
                                        std::fabs(rest[i].z - mean.z)};
                }
            }
            for (const Triplets& t : lists) {
                for (std::size_t k = 0; k < t.vals.size(); ++k) {
                    const std::size_t i = static_cast<std::size_t>(t.rows[k]),
                                      o = static_cast<std::size_t>(t.cols[k]);
                    const Real phi = t.vals[k] * scene.measure(t.cols[k]) / scene.measure(t.rows[k]);
                    const Colour mean = (1.0 / scene.measure(static_cast<int>(i))) * (f.xu[i] + laid[i]);
                    pos[i] = pos[i] + phi * f.d_pos[o];
                    dir[i] = dir[i] + phi * (f.d_dir[o] + Colour{std::fabs(L[o].x - mean.x),
                                                                 std::fabs(L[o].y - mean.y),
                                                                 std::fabs(L[o].z - mean.z)});
                }
            }
        }
        Real worst = 0.0, scale = 0.0;
        long in_entries = 0;
        for (std::size_t i = 0; i < nE; ++i) {
            if (scene.faces.entry_side(static_cast<int>(i)) != SIDE_IN) {
                continue;
            }
            ++in_entries;
            for (int ch = 0; ch < 3; ++ch) {
                scale = std::max(scale, f.d_dir[i][ch]);
                worst = std::max({worst, std::fabs(f.d_pos[i][ch] - pos[i][ch]),
                                  std::fabs(f.d_dir[i][ch] - dir[i][ch])});
            }
        }
        std::printf("  %ld in-entries, the largest D_dir %.4g, worst |service - recomputation| %.2e; "
                    "laid light with no rest of measure: %ld entries\n", in_entries, scale, worst,
                    unplaced);
        expect(scale > 0.0 && worst <= numerics().check_same_values * scale,
               "the in-entries' D_pos and D_dir equal the recomputation from the triplets");
        // A shared part: one out-entry hands over in full.
        std::vector<int> count(nE, 0);
        std::vector<Real> value(nE, 0.0);
        std::vector<int> sender(nE, -1);
        for (std::size_t k = 0; k < scene.handover.vals.size(); ++k) {
            const std::size_t i = static_cast<std::size_t>(scene.handover.rows[k]);
            ++count[i];
            value[i] = scene.handover.vals[k];
            sender[i] = scene.handover.cols[k];
        }
        long single = 0;
        Real gap = 0.0;
        for (std::size_t i = 0; i < nE; ++i) {
            if (count[i] != 1 || scene.measure(sender[i]) != scene.measure(static_cast<int>(i)) ||
                std::fabs(value[i] - 1.0) > numerics().check_handover_identity) {
                continue;
            }
            ++single;
            const std::size_t o = static_cast<std::size_t>(sender[i]);
            for (int ch = 0; ch < 3; ++ch) {
                gap = std::max(gap, std::fabs(f.d_pos[i][ch] - f.d_pos[o][ch]));
                gap = std::max(gap, std::fabs(f.d_dir[i][ch] - f.d_dir[o][ch] -
                                              std::fabs(f.in_field[i][ch] - f.u[o][ch]) /
                                                  scene.measure(static_cast<int>(i))));
            }
        }
        std::printf("  %ld in-entries handed in full by one out-entry: worst gap to the sender's "
                    "values %.2e\n", single, gap);
        expect(single > 0 && gap <= numerics().check_same_values * (1.0 + scale),
               "an in-entry handed in full by one out-entry has its D_pos and its D_dir");
    }

    // (c)
    void check_room() {
        std::printf("(c) the room solved with the lamp side's right-hand side\n");
        ArrangementCounts counts;
        counts.n = 6;
        counts.K = 2;
        counts.passage = {2, 2, 64, 1};
        const Arrangement a = make_arrangement("room", 8, 8, counts);
        std::vector<UnifiedCell> cells;
        for (const HandmadeCell& h : a.cells) {
            cells.push_back(h.cell);
        }
        AssembledScene scene = assemble(cells, 4, 4, 4);
        FieldBuildCounts build;
        build.l_p = 3;
        build.l_d = 3;
        build.max_events = 64;
        build.stream = 1;
        const Operators ops = prepare_operators(cells, scene, build);
        std::vector<const UnifiedCell*> pointers;
        for (const UnifiedCell& c : cells) {
            pointers.push_back(&c);
        }
        const Carrier carrier(pointers);
        LampCounts lc;
        lc.lines = 400000;
        lc.direction_side = 8;
        lc.max_events = 64;
        lc.max_steps = 4096;
        lc.stream = 1;
        const LampSide lamp = lamp_side(carrier, scene, lc);
        SolveOptions options;
        options.max_rounds = 400;
        FieldSolution f = solve(cells, ops, scene, lamp.S, lamp.laid_in, options);
        long unplaced = 0;
        make_differences(scene, f, &unplaced);
        Real mean_ratio = 0.0, worst_ratio = 0.0, dir_ratio = 0.0;
        long counted = 0, finite = 0;
        for (std::size_t e = 0; e < static_cast<std::size_t>(scene.numbering.entry_count); ++e) {
            const Real m = scene.measure(static_cast<int>(e));
            const Colour field = scene.faces.entry_side(static_cast<int>(e)) == SIDE_OUT
                                     ? f.u[e] : f.in_field[e];
            const Real L = (field.x + field.y + field.z) / (3.0 * m);
            const Real dp = (f.d_pos[e].x + f.d_pos[e].y + f.d_pos[e].z) / 3.0;
            const Real dd = (f.d_dir[e].x + f.d_dir[e].y + f.d_dir[e].z) / 3.0;
            finite += std::isfinite(dp) && std::isfinite(dd) && dp >= 0.0 && dd >= 0.0 ? 1 : 0;
            if (L > 0.0) {
                ++counted;
                mean_ratio += dp / L;
                worst_ratio = std::max(worst_ratio, dp / L);
                dir_ratio += dd / L;
            }
        }
        std::printf("  %ld entries with light: D_pos / radiance mean %.3f, largest %.3f; D_dir / "
                    "radiance mean %.3f; laid light unplaced: %ld\n", counted,
                    mean_ratio / static_cast<Real>(counted), worst_ratio,
                    dir_ratio / static_cast<Real>(counted), unplaced);
        expect(finite == scene.numbering.entry_count, "every difference is finite and not negative");
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    check_linear();
    check_hand_over();
    check_room();
    std::printf("fieldsolve_differences: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
