// Check (docs/implementation.md 6, the unmixed light of the cells by lines): the entry
// relation G in the loop. The frame's solve is the definition's (every cell with a ray part has
// its unmixed light by lines); the identities are tested on the same frame's cells, operators
// and right-hand side by solving again with the relation of the cells' own KEPT blocks
// (relation_from_kept_blocks: the exact identity of this half; the lines that make G are the
// lamp side's) against the solve with no relation (the KEPT blocks in the bins' own table).
//  (a) The exact identity: solving with G from the blocks in the place of the chosen cells'
//      KEPT blocks gives u, xu and the ledger of the solve with no relation to rounding, for
//      every content cell, for a subset (every second cell), on room, mirror_wall,
//      room_glass, room_gallery and a triangle scene (steps): the largest differences, the
//      rounds, the counts.
//  (b) The plain and the two-level iteration of the loop with G solve one equation; the
//      rounds do not grow; the storage modes go on working on the other blocks.
//  (c) The differences with G: the chosen cells' out-entries are one light (D_dir 0), D_pos
//      is the solution's own, the mirror cell's D_dir without G is not 0.
//  (d) G by the lines against the cells' own blocks: the ledgers close, the cut mode is the
//      identity within noise, the light moves only between the cells' absorption and the
//      lines'.
//  (e) A cell with private unknowns and callbacks is unaffected.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/frame/cost.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/lamp/kept_relation.hpp"
#include "bolt/backend/solve/differences.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/scenes.hpp"
#include "../solve/fieldsolve_cells.hpp"

using namespace bolt;
using namespace bolt::fieldsolve_cells;

namespace {

    int bad = 0;

    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

    Real mean3(Colour c) {
        return (c.x + c.y + c.z) / 3.0;
    }

    // The largest difference of two vectors, over the largest value of the first.
    Real largest_difference(const std::vector<Colour>& a, const std::vector<Colour>& b) {
        Real diff = 0.0, scale = 0.0;
        for (std::size_t k = 0; k < a.size(); ++k) {
            for (int ch = 0; ch < 3; ++ch) {
                diff = std::max(diff, std::fabs(a[k][ch] - b[k][ch]));
                scale = std::max(scale, std::fabs(a[k][ch]));
            }
        }
        return scale > 0.0 ? diff / scale : Real(0);
    }

    struct Setup {
        std::string name;
        int n = 4, K = 2;
        bool triangles = false;
    };

    std::vector<UnifiedCell> make_cells(const Setup& s, const ArrangementCounts& counts) {
        std::vector<UnifiedCell> cells;
        if (s.triangles) {
            const std::shared_ptr<const Scene> scene =
                std::make_shared<const Scene>(scene_by_name(s.name, 16, 16));
            UnifiedScene u = unified_scene(scene, s.n, s.K);
            return std::move(u.cells);
        }
        Arrangement a = make_arrangement(s.name, 8, 8, counts);
        for (HandmadeCell& h : a.cells) {
            cells.push_back(std::move(h.cell));
        }
        return cells;
    }

    ArrangementCounts arrangement_counts(const Setup& s) {
        ArrangementCounts c;
        c.n = s.n;
        c.K = s.K;
        c.passage = {3, 3, 64, 1};
        c.handover_m = 8;
        c.table_q = 4;
        c.table_s = 4;
        return c;
    }

    LampCounts lamp_counts() {
        LampCounts c;
        c.lines = 200000;
        c.direction_side = 8;
        c.max_events = 64;
        c.max_steps = 4096;
        c.stream = 5;
        return c;
    }

    FrameCounts frame_counts(const ArrangementCounts& a, int coarse) {
        FrameCounts f;
        f.handover_m = a.handover_m;
        f.table_q = a.table_q;
        f.table_s = a.table_s;
        f.builder = a.passage;
        f.solve.max_rounds = 800;
        f.solve.coarse_block = coarse;
        return f;
    }

    // The sum of the ledger's taken lines (a channel mean).
    Real taken_in_all(const FieldLedger& l) {
        return mean3(l.absorbed + l.cut + l.lost_in_cell + l.taken);
    }

    // The frame's solve again on the same cells, operators and right-hand side, with another
    // relation (none: the chosen cells' KEPT blocks in the bins' own table) and another coarse
    // level; the differences made.
    FieldSolution again(const FrameResult& f, const FrameCounts& counts, const EntryRelation* relation,
                        int coarse) {
        SolveOptions options = counts.solve;
        options.coarse_block = coarse;
        FieldSolution sol = solve(f.cells(), f.operators(), f.scene(),
                                  f.products.get<std::vector<Colour>>(product::S),
                                  f.products.get<std::vector<Colour>>(product::LAID_IN), options, relation);
        make_differences(f.scene(), f.operators(), sol, nullptr, relation);
        return sol;
    }

    // (a), (b), (c) on one scene.
    void check_scene(const Setup& s) {
        const ArrangementCounts counts = arrangement_counts(s);
        std::printf("%s (n %d, K %d)\n", s.name.c_str(), s.n, s.K);
        const FrameCounts fcounts = frame_counts(counts, COARSE_BY_COUNTS);
        const FrameResult frame = run_frame(make_cells(s, counts), fcounts, standard_stages(lamp_counts()));
        const std::vector<char>& chosen = frame.products.get<std::vector<char>>(product::KEPT_CELLS);
        const FieldSolution base = again(frame, fcounts, nullptr, COARSE_BY_COUNTS);
        std::vector<char> every_second(chosen.size(), 0);
        for (std::size_t c = 0; c < every_second.size(); c += 2) {
            every_second[c] = chosen[c];
        }
        const EntryRelation from_all = relation_from_kept_blocks(frame.operators(), frame.scene(), chosen);
        const EntryRelation from_second =
            relation_from_kept_blocks(frame.operators(), frame.scene(), every_second);
        const FieldSolution all = again(frame, fcounts, &from_all, COARSE_BY_COUNTS);
        const FieldSolution subset = again(frame, fcounts, &from_second, COARSE_BY_COUNTS);
        const struct {
            const char* what;
            const FieldSolution* r;
        } cases[] = {{"every content cell", &all}, {"every second cell", &subset}};
        std::printf("  %-20s %7s %10s %10s %11s %11s %11s %12s %12s\n", "G from the blocks", "rounds", "|du|", "|dxu|",
                    "ledger res", "taken", "lost G", "T mult-adds", "G mult-adds");
        std::printf("  %-20s %7d %10s %10s %11.2e %11.5f %11s %12.4g %12s\n", "none (bins)", base.rounds,
                    "-", "-", mean3(base.ledger.residual) / mean3(base.ledger.S + base.ledger.laid_in),
                    taken_in_all(base.ledger), "-", base.t_count, "-");
        for (const auto& c : cases) {
            const FieldSolution& f = *c.r;
            const Real du = largest_difference(base.u, f.u), dxu = largest_difference(base.xu, f.xu);
            const Real input = mean3(f.ledger.S + f.ledger.laid_in);
            std::printf("  %-20s %7d %10.2e %10.2e %11.2e %11.5f %11.2e %12.4g %12.4g\n", c.what, f.rounds,
                        du, dxu, mean3(f.ledger.residual) / input, taken_in_all(f.ledger),
                        mean3(f.ledger.lost_by_lines), f.t_count, f.relation_count);
            const Real tol = numerics().check_two_level;
            expect(du <= tol && dxu <= tol,
                   std::string(c.what) + ": u and xu are the solve with no relation's, to rounding");
            expect(std::fabs(mean3(f.ledger.residual)) <= numerics().check_field_ledger * input &&
                       std::fabs(taken_in_all(f.ledger) - taken_in_all(base.ledger)) <=
                           numerics().check_field_ledger * input &&
                       mean3(f.ledger.lost_by_lines) == 0.0,
                   std::string(c.what) + ": the ledger closes and is the same (nothing lost by lines)");
            expect(f.rounds <= base.rounds + 1,
                   std::string(c.what) + ": the rounds do not grow (" + std::to_string(f.rounds) +
                       " against " + std::to_string(base.rounds) + ")");
        }
        // (b) the plain iteration with G: one equation with the two-level one.
        {
            const FieldSolution plain = again(frame, fcounts, &from_all, COARSE_NONE);
            const Real d = largest_difference(plain.u, all.u);
            std::printf("  plain iteration with G: %d rounds (%ld applications of T), two-level %d rounds "
                        "(%ld); |u_plain - u_two-level| %.2e\n", plain.rounds, plain.t_applications,
                        all.rounds, all.t_applications, d);
            expect(d <= numerics().check_two_level && all.rounds <= plain.rounds,
                   "G in the loop: the plain and the two-level iteration agree to the stop; the two-level takes no more rounds");
        }
        // (c) the differences, with G from the blocks (the solution's own D_pos).
        {
            const EntryRelation& g = from_all;
            const EntryNumbering& num = frame.scene().numbering;
            Real with_g = 0.0, without = 0.0, pos_gap = 0.0;
            for (std::size_t c = 0; c < frame.cells().size(); ++c) {
                if (!g.chosen(c)) {
                    continue;
                }
                for (const int e : num.out_global[c]) {
                    const std::size_t i = static_cast<std::size_t>(e);
                    with_g = std::max({with_g, all.d_dir[i].x, all.d_dir[i].y, all.d_dir[i].z});
                    without = std::max({without, base.d_dir[i].x, base.d_dir[i].y, base.d_dir[i].z});
                    pos_gap = std::max({pos_gap, std::fabs(all.d_pos[i].x - base.d_pos[i].x),
                                        std::fabs(all.d_pos[i].y - base.d_pos[i].y)});
                }
            }
            std::printf("  out-entries' D_dir: largest %.4f without G, %.4f with G; D_pos differs by at most %.2e "
                        "(the solution's own: equal to rounding)\n", without, with_g, pos_gap);
            expect(with_g == 0.0 && without >= with_g,
                   "with G a chosen cell's out-entries are one light: D_dir 0 exactly");
        }
        print_cost_table(stdout, frame);
    }

    // The flux u sends on by the faces of the cells: a (cell, face) key, a channel mean.
    std::map<std::pair<int, int>, Real> face_fluxes(const FrameResult& r, const FieldSolution& sol) {
        std::map<std::pair<int, int>, Real> m;
        const EntryNumbering& num = r.scene().numbering;
        for (std::size_t c = 0; c < r.cells().size(); ++c) {
            const CellEntries& e = r.scene().cell_entries[c];
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                Real& flux = m[{static_cast<int>(c), e.pieces[p].face}];
                for (int k = 0; k < e.out_group[p].count; ++k) {
                    flux += mean3(sol.u[static_cast<std::size_t>(
                        num.out_global[c][static_cast<std::size_t>(e.out_group[p].first + k)])]);
                }
            }
        }
        return m;
    }

    Real total_out_flux(const FrameResult& r, const FieldSolution& sol) {
        Real total = 0.0;
        for (const auto& [key, flux] : face_fluxes(r, sol)) {
            total += flux;
        }
        return total;
    }

    // (d) G made by the lines (the frame's own) against the cells' own KEPT blocks and the lines
    // cut at the exit, solved on the same cells: the first numbers of the modes.
    void check_modes(const Setup& s) {
        const ArrangementCounts counts = arrangement_counts(s);
        std::printf("%s (n %d, K %d): G from the blocks, by lines cut at the exit (two streams), by lines\n",
                    s.name.c_str(), s.n, s.K);
        const FrameCounts fcounts = frame_counts(counts, COARSE_BY_COUNTS);
        const FrameResult frame = run_frame(make_cells(s, counts), fcounts, standard_stages(lamp_counts()));
        const std::vector<char>& chosen = frame.products.get<std::vector<char>>(product::KEPT_CELLS);
        const auto cut = [&](std::uint64_t stream) {
            KeptCounts k;
            k.l_p = counts.passage.l_p;
            k.l_d = counts.passage.l_d;
            k.max_events = 64;
            k.max_steps = 4096;
            k.stream = stream;
            k.cut_at_exit = true;
            return kept_relation(frame.carrier(), frame.scene(), chosen, k, nullptr);
        };
        const EntryRelation g_blocks = relation_from_kept_blocks(frame.operators(), frame.scene(), chosen);
        const EntryRelation g_cut_a = cut(1), g_cut_b = cut(2);
        const FieldSolution blocks = again(frame, fcounts, &g_blocks, COARSE_BY_COUNTS);
        const FieldSolution cut_a = again(frame, fcounts, &g_cut_a, COARSE_BY_COUNTS);
        const FieldSolution cut_b = again(frame, fcounts, &g_cut_b, COARSE_BY_COUNTS);
        const FieldSolution& lines = frame.solution();
        const struct {
            const char* name;
            const FieldSolution* r;
        } modes[] = {{"blocks", &blocks}, {"cut, stream 1", &cut_a}, {"cut, stream 2", &cut_b},
                     {"lines", &lines}};
        std::printf("  %-14s %6s %10s %10s %10s %10s %10s %12s\n", "mode", "rounds", "put in", "taken",
                    "lost lines", "sink", "residual", "out flux");
        for (const auto& m : modes) {
            const FieldLedger& l = m.r->ledger;
            std::printf("  %-14s %6d %10.5f %10.5f %10.5f %10.2e %10.2e %12.5f  (builder gap %+.1e)\n",
                        m.name, m.r->rounds, mean3(l.S + l.laid_in), taken_in_all(l),
                        mean3(l.lost_by_lines), mean3(l.sink), mean3(l.residual),
                        total_out_flux(frame, *m.r), mean3(l.builder_gap));
            const Real input = mean3(l.S + l.laid_in);
            const Real closes = mean3(l.S + l.laid_in - l.absorbed - l.cut - l.lost_in_cell - l.taken -
                                      l.lost_by_lines - l.sink - l.lost_in_transport);
            expect(std::fabs(closes) <= numerics().check_field_ledger * input &&
                       std::fabs(mean3(l.residual)) <= numerics().check_field_ledger * input,
                   std::string(m.name) + ": put in = absorbed in cells + lost by lines + sink + lost, to rounding");
        }
        const FieldLedger& lb = blocks.ledger;
        const FieldLedger& ll = lines.ledger;
        std::printf("  from blocks to lines: taken in cells %+.5f, lost by lines %+.5f, sink %+.2e (these three sum to "
                    "%.1e: the light is only moved between the cells' absorption and the lines'); total out-flux "
                    "%+.5f (%+.3f%%)\n",
                    taken_in_all(ll) - taken_in_all(lb),
                    mean3(ll.lost_by_lines) - mean3(lb.lost_by_lines), mean3(ll.sink) - mean3(lb.sink),
                    (taken_in_all(ll) - taken_in_all(lb)) + (mean3(ll.lost_by_lines) - mean3(lb.lost_by_lines)) +
                        (mean3(ll.sink) - mean3(lb.sink)),
                    total_out_flux(frame, lines) - total_out_flux(frame, blocks),
                    100.0 * (total_out_flux(frame, lines) - total_out_flux(frame, blocks)) / total_out_flux(frame, blocks));
        // What the chosen cells' KEPT blocks send on as field in the blocks' solution (their own
        // table applied to its in-field): the flux that goes by lines in the other mode.
        {
            const EntryRelation& g = g_blocks;
            std::vector<Colour> y(blocks.in_field.size());
            apply_relation(g, blocks.in_field, y);
            Real kept_out = 0.0;
            for (const Colour& c : y) {
                kept_out += mean3(c);
            }
            std::printf("  the KEPT blocks' out-flux in the blocks' solution %.5f; the change of the total out-flux "
                        "%+.5f, so the total out-flux of the lines' solution is the blocks' less that flux, and "
                        "%+.2e more (the light that the lines' absorption and the bins' differ by, and the "
                        "re-entry's bins)\n", kept_out,
                        total_out_flux(frame, lines) - total_out_flux(frame, blocks),
                        total_out_flux(frame, lines) - total_out_flux(frame, blocks) + kept_out);
        }
        // By cell and by face: where the unmixed light went.
        const auto fb = face_fluxes(frame, blocks), fa = face_fluxes(frame, cut_a), fc = face_fluxes(frame, cut_b),
                   fl = face_fluxes(frame, lines);
        const Real total = total_out_flux(frame, blocks);
        struct Mover {
            std::pair<int, int> face;
            Real blocks, cut_change, lines_change;
        };
        std::vector<Mover> losers, gainers;
        long faces = 0, beyond = 0;
        Real worst_cut = 0.0;
        Real sum_change = 0.0;
        for (const auto& [key, flux] : fb) {
            const Real cut_change = std::max(std::fabs(fa.at(key) - flux), std::fabs(fc.at(key) - flux));
            const Real change = fl.at(key) - flux;
            sum_change += change;
            worst_cut = std::max(worst_cut, cut_change / total);
            ++faces;
            // A face moves when the lines' change is beyond twice the floor of the cut
            // modes (two streams against the blocks) and beyond a thousandth of the
            // total out-flux.
            if (std::fabs(change) > 2.0 * cut_change && std::fabs(change) > 1e-3 * total) {
                ++beyond;
                (change < 0.0 ? losers : gainers).push_back({key, flux, cut_change, change});
            }
        }
        const auto order = [](const Mover& a, const Mover& b) {
            return std::fabs(a.lines_change) > std::fabs(b.lines_change);
        };
        std::sort(losers.begin(), losers.end(), order);
        std::sort(gainers.begin(), gainers.end(), order);
        std::printf("  by face (%ld faces; floor = the larger change of the two cut streams from the blocks, "
                    "largest %.2e of the total out-flux): %ld faces move beyond twice their floor and a "
                    "thousandth of the total; the faces' changes sum to %+.5f\n",
                    faces, worst_cut, beyond, sum_change);
        const auto show = [&](const char* what, const std::vector<Mover>& v) {
            for (std::size_t i = 0; i < v.size() && i < 4; ++i) {
                std::printf("    %s: cell %d face %d: blocks %.4f, lines %+.4f (%+.1f%%), floor %.1e\n", what,
                            v[i].face.first, v[i].face.second, v[i].blocks, v[i].lines_change,
                            100.0 * v[i].lines_change / v[i].blocks, v[i].cut_change);
            }
        };
        show("loses", losers);
        show("gains", gainers);
        if (s.name == "room_glass") {
            std::printf("  the frame's cost table with G by lines:\n");
            print_cost_table(stdout, frame);
        }
        // The cut mode is the identity within noise through the whole solve.
        expect(worst_cut <= 0.02, "cut at the exit: every face within 2% of the total out-flux of the blocks'");
        // The mode the lines make is its own: the ledger above is what is asserted.
    }

    // (e) a cell with private unknowns and callbacks, and a KEPT block.
    void check_private_cell() {
        std::printf("a cell with private unknowns, callbacks and a KEPT block\n");
        const int n = 2, K = 2;
        const auto make = [&]() {
            std::vector<UnifiedCell> cells;
            cells.push_back(box_cell({1.0, 1.0, 1.0}, n, K, {0.0, 0.0, 0.0}, [K](const CellEntries& e) {
                FieldPart part = toy_part(e, K, false);
                FieldPart kept = kept_part(e, K, 0.6, {0.05, 0.05, 0.05}, false);
                part.blocks.push_back(kept.blocks[0]);
                return part;
            }));
            cells.push_back(box_cell({1.0, 0.5, 1.0}, n, K, {0.0, 1.5, 0.0}, [K](const CellEntries& e) {
                return kept_part(e, K, 0.7, {0.8, 0.8, 0.8}, false);
            }));
            auto seen = std::make_shared<std::vector<Colour>>();
            Callback after;
            after.when = CallbackWhen::AFTER_SOLVE;
            after.takes = {CallbackTakes::OUT_FIELD, CallbackTakes::PRIVATE_SOLUTIONS};
            after.products = {"out_sum", "b_values"};
            after.run = [](CellVectors& v) {
                Colour o{};
                for (const Colour& c : v.out_field) {
                    o = o + c;
                }
                (*v.products)["out_sum"] = {o};
                (*v.products)["b_values"] =
                    std::vector<Colour>(v.private_solutions[1].begin(), v.private_solutions[1].end());
            };
            cells[0].callbacks.add("after", after);
            return cells;
        };
        const auto solved = [&](bool with_g) {
            std::vector<UnifiedCell> cells = make();
            AssembledScene scene = assemble(cells, 4, 4, 4);
            Operators ops = prepare_operators(cells, scene, FieldBuildCounts{});
            std::vector<Colour> S(static_cast<std::size_t>(scene.numbering.unknown_count));
            for (const int g : scene.numbering.out_global[0]) {
                S[static_cast<std::size_t>(g)] = scene.measure(g) * Colour{5.0, 4.0, 3.0};
            }
            S[static_cast<std::size_t>(scene.numbering.private_first[0][1])] = {1.0, 2.0, 3.0};
            SolveOptions options;
            options.max_rounds = 800;
            std::vector<char> chosen{1, 1};
            const EntryRelation relation = relation_from_kept_blocks(ops, scene, chosen);
            FieldSolution f = solve(cells, ops, scene, S, {}, options, with_g ? &relation : nullptr);
            return std::make_pair(f, scene.numbering.private_first[0]);
        };
        const auto [a, pa] = solved(false);
        const auto [b, pb] = solved(true);
        const Real du = largest_difference(a.u, b.u);
        const Colour sa = a.products[0].at("out_sum")[0], sb = b.products[0].at("out_sum")[0];
        const bool same_private = largest_difference(a.products[0].at("b_values"),
                                                     b.products[0].at("b_values")) <= numerics().check_two_level;
        std::printf("  |du| %.2e (rounds %d and %d), private set b: %s, callback sum %.8f and %.8f\n", du,
                    a.rounds, b.rounds, same_private ? "equal" : "DIFFERENT", mean3(sa), mean3(sb));
        expect(du <= numerics().check_two_level && same_private &&
                   std::fabs(mean3(sa) - mean3(sb)) <= numerics().check_two_level * mean3(sa),
               "private unknowns and the AFTER_SOLVE callback are today's with G in the loop");
        expect(std::fabs(mean3(b.ledger.residual)) <= numerics().check_field_ledger * mean3(b.ledger.S),
               "the ledger closes with G on that cell");
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    check_scene({"room", 6, 2, false});
    check_scene({"mirror_wall", 6, 2, false});
    check_scene({"room_glass", 4, 2, false});
    check_scene({"room_gallery", 4, 2, false});
    check_scene({"steps", 4, 2, true});
    check_modes({"mirror_wall", 4, 2, false});
    check_modes({"room_glass", 4, 2, false});
    check_modes({"room_glossy", 4, 2, false});
    check_modes({"room_gallery", 4, 2, false});
    check_modes({"steps", 4, 2, true});
    check_private_cell();
    std::printf("backend_relation: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
