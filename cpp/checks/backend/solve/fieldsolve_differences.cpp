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
#include <map>
#include <memory>
#include <stdexcept>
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
        const Operators ops = prepare_operators(cells, scene, FieldBuildCounts{});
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
        make_differences(scene, ops, f);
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
        const Operators ops = prepare_operators(cells, scene, FieldBuildCounts{});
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
        DifferenceReport report;
        make_differences(scene, ops, f, &report);
        const long unplaced = report.laid_unplaced;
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

    // The KEPT and MIXED triplets that reach each out-entry of a cell (counts), from the
    // operator's blocks.
    struct Reach {
        std::vector<int> kept, mixed;
    };
    Reach reach_of(const Operators& ops, std::size_t cell, int out_count) {
        Reach r;
        r.kept.assign(static_cast<std::size_t>(out_count), 0);
        r.mixed = r.kept;
        for (const Block& b : ops.parts[cell]->blocks) {
            if (b.format() != BlockFormat::SPARSE || b.to.kind != SetKind::OUT) {
                continue;
            }
            for (const int row : std::get<SparseBlock>(b.payload).rows) {
                (b.arrival == Arrival::KEPT ? r.kept : r.mixed)[static_cast<std::size_t>(row)] += 1;
            }
        }
        return r;
    }

    Real mean3(Colour c) {
        return (c.x + c.y + c.z) / 3.0;
    }

    // (c) an arrangement solved with the lamp side's right-hand side, and what D_dir is on
    // its cells' out-entries.
    void check_solved(const std::string& name, int n, int K, bool print_cells) {
        ArrangementCounts counts;
        counts.n = n;
        counts.K = K;
        counts.passage = {3, 3, 64, 1};
        counts.handover_m = 4;
        counts.table_q = 4;
        counts.table_s = 4;
        BoundArrangement b = bind(make_arrangement(name, 8, 8, counts), counts);
        const Carrier carrier(b.pointers());
        LampCounts lc;
        lc.lines = 400000;
        lc.direction_side = 8;
        lc.max_events = 64;
        lc.max_steps = 4096;
        lc.stream = 1;
        const LampSide lamp = lamp_side(carrier, b.scene, lc);
        SolveOptions options;
        options.max_rounds = 400;
        FieldSolution f = solve(b.cells, b.operators, b.scene, lamp.S, lamp.laid_in, options);
        DifferenceReport report;
        make_differences(b.scene, b.operators, f, &report);
        const EntryNumbering& num = b.scene.numbering;
        std::printf("%s (n %d, K %d): %zu cells, %d entries; out-entries whose KEPT lights fill more "
                    "than the measure: %ld (worst excess %.2e of the measure; beyond %.0f times "
                    "the root of their own shares' squares: %ld); unreadable %ld; laid light "
                    "unplaced %ld\n",
                    name.c_str(), n, K, b.cells.size(), num.entry_count, report.overfilled,
                    report.worst_overfill, OVERFILL_STANDARD_ERRORS, report.beyond_noise,
                    report.unreadable, report.laid_unplaced);
        expect(report.beyond_noise == 0, name + ": no out-entry's KEPT lights overfill it beyond the "
                                                "builder's sampling noise");
        long one_light = 0, one_light_nonzero = 0, many = 0;
        Real total_ratio = 0.0;
        long counted = 0;
        for (std::size_t c = 0; c < b.cells.size(); ++c) {
            if (!b.operators.parts[c]) {
                continue;
            }
            const int out = static_cast<int>(num.out_global[c].size());
            const Reach r = reach_of(b.operators, c, out);
            long kept = 0, mixed = 0, lit_entries = 0;
            Real mean = 0.0, largest = 0.0;
            for (int o = 0; o < out; ++o) {
                const std::size_t g = static_cast<std::size_t>(num.out_global[c][static_cast<std::size_t>(o)]);
                const Real L = mean3(f.u[g]) / b.scene.measure(static_cast<int>(g));
                const Real d = mean3(f.d_dir[g]);
                kept += r.kept[static_cast<std::size_t>(o)] > 0 ? 1 : 0;
                mixed += r.mixed[static_cast<std::size_t>(o)] > 0 ? 1 : 0;
                if (r.kept[static_cast<std::size_t>(o)] == 0) {
                    ++one_light;
                    one_light_nonzero += (f.d_dir[g].x != 0.0 || f.d_dir[g].y != 0.0 || f.d_dir[g].z != 0.0) ? 1 : 0;
                } else {
                    ++many;
                }
                if (L > 0.0 && r.kept[static_cast<std::size_t>(o)] > 0) {
                    ++lit_entries;
                    mean += d / L;
                    largest = std::max(largest, d / L);
                    total_ratio += d / L;
                    ++counted;
                }
            }
            if (print_cells) {
                std::printf("    cell %2zu: %4d out-entries, %4ld reached by a KEPT column, %4ld by a "
                            "MIXED one; D_dir / radiance over the lit KEPT-reached ones: mean %.4f, "
                            "largest %.4f (%ld)\n",
                            c, out, kept, mixed, lit_entries > 0 ? mean / static_cast<Real>(lit_entries) : 0.0,
                            largest, lit_entries);
            }
        }
        std::printf("    out-entries no KEPT column reaches (one light): %ld, of them with D_dir not "
                    "0: %ld; reached by KEPT columns: %ld (mean D_dir / radiance there %.4f)\n",
                    one_light, one_light_nonzero, many,
                    counted > 0 ? total_ratio / static_cast<Real>(counted) : 0.0);
        expect(one_light > 0 && one_light_nonzero == 0,
               name + ": an out-entry no KEPT column reaches is one light: D_dir 0 exactly");
    }

    // (d) KEPT blocks by hand: the lights of an out-entry by the formula, against the
    // analytic value; a uniform in-field through a lossless KEPT permutation; a KEPT APPLY
    // block.
    void check_kept_by_hand() {
        std::printf("(d) a KEPT block by hand\n");
        const int n = 2, K = 2;
        for (const auto& [a, w] : std::vector<std::pair<Real, Colour>>{
                 {1.0, {1.0, 1.0, 1.0}}, {0.7, {1.0, 1.0, 1.0}}, {0.7, {0.9, 0.8, 0.7}}}) {
            std::vector<UnifiedCell> cells{box_cell({1.0, 1.0, 1.0}, n, K, {0.0, 0.0, 0.0},
                                                    [K, a, w](const CellEntries& e) {
                                                        return kept_part(e, K, a, w, false);
                                                    })};
            AssembledScene scene = assemble(cells, 4, 4, 4);
            const Operators ops = prepare_operators(cells, scene, FieldBuildCounts{});
            const EntryNumbering& num = scene.numbering;
            const CellEntries& e = scene.cell_entries[0];
            // Uniform radiance in every in-entry (a different radiance a channel), then
            // two radiances alternating by square.
            for (const bool uniform : {true, false}) {
                std::vector<Colour> x(static_cast<std::size_t>(num.unknown_count));
                std::vector<Colour> radiance_in(static_cast<std::size_t>(e.in_count()));
                for (int i = 0; i < e.in_count(); ++i) {
                    const Colour L = uniform ? Colour{1.0, 2.0, 3.0}
                                             : (e.in_ref[static_cast<std::size_t>(i)].square % 2 == 0
                                                    ? Colour{1.0, 2.0, 3.0} : Colour{4.0, 1.0, 0.5});
                    radiance_in[static_cast<std::size_t>(i)] = L;
                    const int g = num.in_global[0][static_cast<std::size_t>(i)];
                    x[static_cast<std::size_t>(g)] = e.in_measure[static_cast<std::size_t>(i)] * L;
                }
                FieldSolution f;
                f.u = apply(ops, scene, x);
                f.xu = x;
                f.in_field = x;
                DifferenceReport report;
                make_differences(scene, ops, f, &report);
                // The analytic value: out-entry k of a piece holds the light of in-entry k
                // (the share a w of its measure, radiance L_k) and of in-entry k - 1 (the
                // share (1 - a) w, radiance L_(k-1)), and a dark rest of the share 1 - w
                // (a column's loss is a share that no light covers: the type gives no
                // other place); Lbar = w (a L_k + (1 - a) L_(k-1)).
                Real worst = 0.0, largest = 0.0;
                const int KK = K * K;
                for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                    for (int k = 0; k < KK; ++k) {
                        const Colour Lk = radiance_in[static_cast<std::size_t>(e.in_group[p].first + k)];
                        const Colour Lp = radiance_in[static_cast<std::size_t>(
                            e.in_group[p].first + (k + KK - 1) % KK)];
                        const std::size_t g = static_cast<std::size_t>(
                            num.out_global[0][static_cast<std::size_t>(e.out_group[p].first + k)]);
                        for (int ch = 0; ch < 3; ++ch) {
                            const Real mean = w[ch] * (a * Lk[ch] + (1.0 - a) * Lp[ch]);
                            const Real want = a * w[ch] * std::fabs(Lk[ch] - mean) +
                                              (1.0 - a) * w[ch] * std::fabs(Lp[ch] - mean) +
                                              (1.0 - w[ch]) * std::fabs(mean);
                            worst = std::max(worst, std::fabs(f.d_dir[g][ch] - want));
                            largest = std::max(largest, want);
                        }
                    }
                }
                std::printf("  share %.1f, weight %.1f, %s in-field: largest D_dir %.4f, worst |service - "
                            "analytic| %.2e; overfilled %ld (excess %.1e)\n", a, w.x,
                            uniform ? "uniform" : "two-radiance", largest, worst, report.overfilled,
                            report.worst_overfill);
                const Real bar = numerics().check_same_values * (1.0 + largest);
                const bool lossless = w.x == 1.0;
                const bool two_lights = !uniform && a != 1.0;
                if (lossless) {
                    expect(worst <= bar && (two_lights ? largest > 0.0 : largest <= bar),
                           two_lights ? "two lights in an out-entry: D_dir equals the analytic two-light value"
                                      : "one light in an out-entry (one radiance, or one column): D_dir 0 to rounding");
                } else {
                    expect(worst <= bar && largest > 0.0,
                           "a lossy column: D_dir equals the analytic value (the loss a dark share)");
                }
                expect(report.overfilled == 0, "the KEPT lights fill no more than the measure");
            }
        }
        // A KEPT block in the APPLY format: not readable; the cell's product gives it.
        {
            std::vector<UnifiedCell> cells{box_cell({1.0, 1.0, 1.0}, n, K, {0.0, 0.0, 0.0},
                                                    [K](const CellEntries& e) {
                                                        return kept_part(e, K, 0.6, {1.0, 1.0, 1.0}, true);
                                                    })};
            AssembledScene scene = assemble(cells, 4, 4, 4);
            const Operators ops = prepare_operators(cells, scene, FieldBuildCounts{});
            const EntryNumbering& num = scene.numbering;
            std::vector<Colour> x(static_cast<std::size_t>(num.unknown_count));
            for (std::size_t i = 0; i < num.in_global[0].size(); ++i) {
                x[static_cast<std::size_t>(num.in_global[0][i])] =
                    scene.measure(num.in_global[0][i]) * Colour{1.0 + 0.1 * (i % 5), 1.0, 2.0};
            }
            FieldSolution f;
            f.u = apply(ops, scene, x);
            f.xu = x;
            f.in_field = x;
            DifferenceReport report;
            make_differences(scene, ops, f, &report);
            Real worst = 0.0;
            for (const int g : num.out_global[0]) {
                const Colour L = (1.0 / scene.measure(g)) * f.u[static_cast<std::size_t>(g)];
                worst = std::max(worst, std::fabs(f.d_dir[static_cast<std::size_t>(g)].x - L.x));
            }
            std::printf("  KEPT APPLY block, no product: %ld out-entries unreadable, D_dir = mean "
                        "radiance (worst difference %.1e)\n", report.unreadable, worst);
            expect(report.unreadable == static_cast<long>(num.out_global[0].size()) && worst == 0.0,
                   "a KEPT APPLY block: its out-entries are held as not readable, D_dir their mean radiance");
            f.products.assign(1, {});
            f.products[0][DIFFERENCES_PRODUCT] = std::vector<Colour>(num.out_global[0].size(), Colour{0.25, 0.5, 0.75});
            make_differences(scene, ops, f, &report);
            expect(report.unreadable == 0 &&
                       f.d_dir[static_cast<std::size_t>(num.out_global[0][3])].y == 0.5,
                   "a KEPT APPLY block with the cell's product: the product is D_dir");
        }
        // A KEPT block stored DENSE or LOW_RANK gives the D_dir of the SPARSE one (the
        // values are read as triplets).
        {
            std::vector<Colour> reference;
            for (const StorageMode mode :
                 {StorageMode{BlockFormat::SPARSE, 0.0}, StorageMode{BlockFormat::DENSE, 0.0},
                  StorageMode{BlockFormat::LOW_RANK, 0.0}}) {
                std::vector<UnifiedCell> cells{box_cell({1.0, 1.0, 1.0}, n, K, {0.0, 0.0, 0.0},
                                                        [K](const CellEntries& e) {
                                                            return kept_part(e, K, 0.7, {0.9, 0.8, 0.7}, false);
                                                        })};
                AssembledScene scene = assemble(cells, 4, 4, 4);
                const Operators ops = prepare_operators(cells, scene, FieldBuildCounts{}, mode);
                const EntryNumbering& num = scene.numbering;
                std::vector<Colour> x(static_cast<std::size_t>(num.unknown_count));
                for (std::size_t i = 0; i < num.in_global[0].size(); ++i) {
                    x[static_cast<std::size_t>(num.in_global[0][i])] =
                        scene.measure(num.in_global[0][i]) * Colour{1.0 + 0.3 * (i % 3), 1.0, 2.0};
                }
                FieldSolution f;
                f.u = apply(ops, scene, x);
                f.xu = x;
                f.in_field = x;
                make_differences(scene, ops, f);
                const char* name = mode.format == BlockFormat::SPARSE ? "SPARSE"
                                   : mode.format == BlockFormat::DENSE ? "DENSE" : "LOW_RANK";
                if (mode.format == BlockFormat::SPARSE) {
                    reference = f.d_dir;
                    continue;
                }
                Real worst = 0.0, scale = 0.0;
                for (std::size_t k = 0; k < reference.size(); ++k) {
                    worst = std::max({worst, std::fabs(f.d_dir[k].x - reference[k].x),
                                      std::fabs(f.d_dir[k].y - reference[k].y),
                                      std::fabs(f.d_dir[k].z - reference[k].z)});
                    scale = std::max({scale, reference[k].x, reference[k].y, reference[k].z});
                }
                std::printf("  KEPT block %s: D_dir against the SPARSE one, worst %.2e (largest %.4f)\n",
                            name, worst, scale);
                expect(scale > 0.0 && worst <= numerics().check_same_values * scale,
                       std::string("a KEPT block stored ") + name + " gives the SPARSE block's D_dir");
            }
        }
    }

    // (e) the mirror slab's operator, an in-field of two radiances on two in-entries
    // that reach one out-entry, against the two-light formula computed apart.
    void check_mirror_by_hand() {
        std::printf("(e) the mirror slab's passage columns, two radiances by hand\n");
        std::vector<UnifiedCell> cells{mirror_slab({1.0, 0.5, 1.0}, 4, 2, 3, {0.9, 0.85, 0.8}).cell};
        AssembledScene scene = assemble(cells, 4, 4, 4);
        FieldBuildCounts build;
        build.l_p = 4;
        build.l_d = 4;
        build.max_events = 64;
        build.stream = 3;
        const Operators ops = prepare_operators(cells, scene, build);
        const EntryNumbering& num = scene.numbering;
        // The KEPT triplets by out-entry, and the columns' sums.
        std::map<int, std::vector<std::pair<int, Colour>>> reaching;
        for (const Block& b : ops.parts[0]->blocks) {
            if (b.arrival != Arrival::KEPT) {
                continue;
            }
            const SparseBlock& sp = std::get<SparseBlock>(b.payload);
            for (std::size_t k = 0; k < sp.vals.size(); ++k) {
                reaching[sp.rows[k]].push_back({sp.cols[k], sp.vals[k]});
            }
        }
        int target = -1;
        for (const auto& [o, list] : reaching) {
            if (list.size() >= 2 && (target < 0 || list.size() > reaching[target].size())) {
                target = o;
            }
        }
        expect(target >= 0, "an out-entry is reached by two KEPT columns of the mirror slab");
        if (target < 0) {
            return;
        }
        const auto& list = reaching[target];
        std::vector<Colour> x(static_cast<std::size_t>(num.unknown_count));
        const Colour LA{3.0, 2.0, 1.0}, LB{0.5, 1.0, 4.0};
        for (std::size_t i = 0; i < list.size(); ++i) {
            const int g = num.in_global[0][static_cast<std::size_t>(list[i].first)];
            x[static_cast<std::size_t>(g)] = scene.measure(g) * (i == 0 ? LA : LB);
        }
        FieldSolution f;
        f.u = apply(ops, scene, x);
        f.xu = x;
        f.in_field = x;
        DifferenceReport report;
        make_differences(scene, ops, f, &report);
        const int go = num.out_global[0][static_cast<std::size_t>(target)];
        const Real me = scene.measure(go);
        // By the formula, apart: every KEPT column that reaches the entry is a light of
        // the in-entry's radiance over the share F[e,j] measure_j; the rest of the
        // measure carries the rest of the flux.
        Colour want{};
        for (int ch = 0; ch < 3; ++ch) {
            Real flux = 0.0, share_sum = 0.0;
            std::vector<std::pair<Real, Real>> lights;  // (share, radiance)
            for (std::size_t i = 0; i < list.size(); ++i) {
                const int g = num.in_global[0][static_cast<std::size_t>(list[i].first)];
                const Real mj = scene.measure(g);
                const Real Lj = x[static_cast<std::size_t>(g)][ch] / mj;
                lights.push_back({list[i].second[ch] * mj, Lj});
                flux += list[i].second[ch] * x[static_cast<std::size_t>(g)][ch];
                share_sum += list[i].second[ch] * mj;
            }
            const Real rest = std::max<Real>(0.0, me - share_sum);
            const Real mean = f.u[static_cast<std::size_t>(go)][ch] / me;
            Real d = rest > 0.0 ? rest * std::fabs((f.u[static_cast<std::size_t>(go)][ch] - flux) / rest - mean) : 0.0;
            for (const auto& [share, R] : lights) {
                d += share * std::fabs(R - mean);
            }
            (ch == 0 ? want.x : ch == 1 ? want.y : want.z) = d / me;
        }
        Real worst = 0.0, size = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            worst = std::max(worst, std::fabs(f.d_dir[static_cast<std::size_t>(go)][ch] - want[ch]));
            size = std::max(size, want[ch]);
        }
        std::printf("  out-entry %d reached by %zu KEPT columns, radiances in: %.1f and %.1f (first "
                    "channel); D_dir by the service %.6g, by the formula apart %.6g (mean radiance "
                    "%.4g)\n", target, list.size(), LA.x, LB.x, f.d_dir[static_cast<std::size_t>(go)].x,
                    want.x, f.u[static_cast<std::size_t>(go)].x / me);
        expect(size > 0.0 && worst <= numerics().check_same_values * size,
               "the mirror slab's out-entry of two lights: D_dir equals the two-light formula");
    }

    // (f) The builder's overfill is its sampling noise: it falls as its lines rise.
    void check_overfill_falls() {
        std::printf("(f) the overfill of the entries against the builder's lines\n");
        Real worst[2] = {0.0, 0.0};
        int at = 0;
        for (const int l : {3, 6}) {
            ArrangementCounts counts;
            counts.n = 4;
            counts.K = 2;
            counts.passage = {l, l, 64, 1};
            counts.handover_m = 4;
            counts.table_q = 4;
            counts.table_s = 4;
            BoundArrangement b = bind(make_arrangement("mirror_wall", 8, 8, counts), counts);
            const Carrier carrier(b.pointers());
            LampCounts lc;
            lc.lines = 200000;
            lc.direction_side = 8;
            lc.max_events = 64;
            lc.max_steps = 4096;
            lc.stream = 1;
            const LampSide lamp = lamp_side(carrier, b.scene, lc);
            SolveOptions options;
            options.max_rounds = 400;
            FieldSolution f = solve(b.cells, b.operators, b.scene, lamp.S, lamp.laid_in, options);
            DifferenceReport report;
            make_differences(b.scene, b.operators, f, &report);
            worst[at] = report.worst_overfill;
            std::printf("  mirror_wall, builder lines %d x %d a position and direction: %ld "
                        "out-entries overfilled, worst excess %.3f of the measure\n", l, l,
                        report.overfilled, report.worst_overfill);
            ++at;
        }
        expect(worst[1] < worst[0], "the worst overfill falls as the builder's lines rise");
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    check_linear();
    check_hand_over();
    check_kept_by_hand();
    check_mirror_by_hand();
    std::printf("(c) solved with the lamp side's right-hand side, out-entries' D_dir by kind\n");
    check_solved("room", 6, 2, false);
    check_solved("mirror_wall", 6, 2, true);
    check_solved("room_fog", 4, 2, true);
    check_solved("room_glass", 4, 2, false);
    check_solved("room_glossy", 4, 2, false);
    check_overfill_falls();
    std::printf("fieldsolve_differences: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
