#include "bolt/backend/refine/loop.hpp"

#include <chrono>
#include <stdexcept>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"

namespace bolt {

    namespace {

        Real seconds_since(std::chrono::steady_clock::time_point t0) {
            return std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
        }

        // The framework's table ray part, where the cell has no ray part of its own or
        // gives the field only: those cells get it again on every round's entries.
        bool wants_table_rays(const UnifiedCell& cell) {
            return cell.geometry.has_region() &&
                   (!cell.rays.present() || cell.declaration.gives == Gives::FIELD_ONLY);
        }

    }  // namespace

    Refinement refine(std::vector<UnifiedCell>& cells, const RefineCounts& c,
                      const std::function<void(const RefineRound&)>& report) {
        if (c.handover_m < 1 || c.table_q < 1 || c.table_s < 1 || c.rounds < 0 ||
            !(c.e > 0.0) || !(c.T > 0.0)) {
            throw std::invalid_argument(
                "refine: the assembly's counts of 1 or more, rounds not negative, e and T "
                "positive");
        }
        std::vector<char> table(cells.size(), 0);
        std::vector<RayPart> original(cells.size());
        for (std::size_t u = 0; u < cells.size(); ++u) {
            table[u] = wants_table_rays(cells[u]) ? 1 : 0;
            if (table[u]) {
                original[u] = cells[u].rays;
            }
        }
        Refinement out;
        RuleMemory memory;
        std::vector<FieldKey> previous(cells.size());
        std::vector<char> had(cells.size(), 0);
        for (int round = 0;; ++round) {
            RefineRound rep;
            rep.round = round;
            auto t0 = std::chrono::steady_clock::now();
            for (std::size_t u = 0; u < cells.size(); ++u) {
                if (table[u]) {
                    cells[u].rays = original[u];
                }
            }
            out.scene = assemble(cells, c.handover_m, c.table_q, c.table_s, out.splits);
            rep.s_assemble = seconds_since(t0);
            t0 = std::chrono::steady_clock::now();
            out.operators = prepare_operators(cells, out.scene, c.passage);
            std::vector<const UnifiedCell*> pointers;
            for (std::size_t u = 0; u < cells.size(); ++u) {
                if (table[u]) {
                    cells[u].rays = rays_from_field(cells[u], out.scene.cell_entries[u]);
                }
                pointers.push_back(&cells[u]);
            }
            rep.s_operators = seconds_since(t0);
            rep.builds = out.operators.builds;
            rep.cache_hits = out.operators.cache_hits;
            rep.expressed = out.operators.expressed;
            rep.builder_lines = out.operators.lines;
            for (std::size_t u = 0; u < cells.size(); ++u) {
                if (!cells[u].geometry.has_region()) {
                    continue;
                }
                FieldKey key = field_key(cells[u], out.scene.cell_entries[u], c.passage);
                const bool same = had[u] && key == previous[u];
                rep.cells_unchanged += same ? 1 : 0;
                rep.cells_changed += same ? 0 : 1;
                rep.builder_cells_unchanged +=
                    same && out.operators.losses[u] != nullptr ? 1 : 0;
                previous[u] = std::move(key);
                had[u] = 1;
            }

            const Carrier carrier(pointers);
            t0 = std::chrono::steady_clock::now();
            out.lamp = lamp_with_scatter(carrier, out.scene, c.lamp);
            rep.s_lamp = seconds_since(t0);
            rep.lamp_lines = out.lamp.mean.ledger.lines;
            rep.lamp_steps = out.lamp.mean.ledger.steps;

            t0 = std::chrono::steady_clock::now();
            out.solution = solve(cells, out.operators, out.scene, out.lamp.mean.S,
                                 out.lamp.mean.laid_in, c.solve);
            out.scatter = solve(cells, out.operators, out.scene, out.lamp.dS,
                                     out.lamp.d_laid_in, c.solve);
            rep.s_solve = seconds_since(t0);
            rep.rounds_u = out.solution.rounds;
            rep.rounds_du = out.scatter.rounds;
            rep.applications_u = out.solution.t_applications;
            rep.applications_du = out.scatter.t_applications;
            rep.corrections_u = out.solution.corrections;
            rep.corrections_du = out.scatter.corrections;
            rep.t_count = out.solution.t_count;
            rep.coarse_build = out.solution.coarse_build_count;
            rep.coarse_correction = out.solution.coarse_correction_count;

            t0 = std::chrono::steady_clock::now();
            make_differences(out.scene, out.operators, out.solution);
            make_differences(out.scene, out.operators, out.scatter);
            rep.s_differences = seconds_since(t0);

            t0 = std::chrono::steady_clock::now();
            const Interface& itf = out.scene.faces;
            const RuleLight light{&out.solution.u, &out.solution.d_pos, &out.solution.d_dir,
                                  &out.scatter.d_pos};
            RuleRound judged = judge(itf, light, c.e, c.T, memory);
            rep.s_rule = seconds_since(t0);
            rep.pieces = itf.pieces.size();
            rep.entries = itf.entry_count();
            rep.edges_found = static_cast<int>(judged.edges.size());
            rep.edge_held = judged.edge_held;
            rep.edge_waiting = judged.edge_waiting;
            rep.leaves_settled = judged.leaves_settled;
            rep.leaves_above = judged.leaves_above;
            rep.pieces_held_by_direction = judged.pieces_held_by_direction;
            for (std::size_t k = 0; k < judged.edges.size(); ++k) {
                out.edges.push_back(judged.edges[k]);
                out.edge_ratios.push_back(judged.edge_ratios[k]);
            }
            out.r = std::move(judged.r);
            out.r_raw = std::move(judged.raw);
            out.ended = judged.splits.empty();
            const bool last = static_cast<int>(round) >= c.rounds;
            if (!out.ended && !last) {
                rep.split = static_cast<int>(judged.splits.size());
                rep.edge_split = judged.edge_split;
                out.splits.insert(out.splits.end(), judged.splits.begin(),
                                  judged.splits.end());
            }
            out.rounds.push_back(rep);
            if (report) {
                report(rep);
            }
            if (out.ended || last) {
                break;
            }
        }
        return out;
    }

}  // namespace bolt
