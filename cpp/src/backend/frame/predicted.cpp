#include "bolt/backend/frame/predicted.hpp"

#include <algorithm>
#include <cstdio>

#include "bolt/backend/solve/differences.hpp"
#include "bolt/backend/solve/relation.hpp"
#include "bolt/backend/solve/transport.hpp"

namespace bolt {

    Stage predicted_error_stage(const SolveOptions& options) {
        Stage stage;
        stage.name = "predicted error";
        stage.when = When::AFTER_LOOP;
        stage.needs = {product::SOLUTION, product::SCENE, product::OPERATORS,
                       product::DIFFERENCES};
        stage.makes = {product::PREDICTED_ERROR};
        stage.run = [options, name = stage.name](StageContext& ctx, StageCost& cost) {
            const FieldSolution& solution = ctx.products.get<FieldSolution>(product::SOLUTION);
            const EntryNumbering& num = ctx.scene.numbering;
            const DifferenceReport& report =
                ctx.products.get<DifferenceReport>(product::DIFFERENCES);
            const std::size_t N = static_cast<std::size_t>(num.unknown_count);
            PredictedError out;
            Real jump_sum = 0.0;
            out.unreadable = report.unreadable;
            out.private_by_cell.assign(ctx.cells.size(), 0);
            out.d_hat_by_cell.assign(ctx.cells.size(), 0.0);
            // D-hat on the out-entries, as flux.
            std::vector<Colour> d_hat(N);
            for (std::size_t c = 0; c < num.out_global.size(); ++c) {
                for (const int g : num.out_global[c]) {
                    const std::size_t k = static_cast<std::size_t>(g);
                    d_hat[k] = ctx.scene.measure(g) * (solution.d_pos[k] + solution.d_dir[k]);
                    out.d_hat_sum += d_hat[k].x + d_hat[k].y + d_hat[k].z;
                    out.d_hat_by_cell[c] += d_hat[k].x + d_hat[k].y + d_hat[k].z;
                    const Real nu = ctx.scene.measure(g);
                    out.d_pos_sum += nu * (solution.d_pos[k].x + solution.d_pos[k].y + solution.d_pos[k].z);
                    out.d_dir_sum += nu * (solution.d_dir[k].x + solution.d_dir[k].y + solution.d_dir[k].z);
                    out.estimated += 1;
                    const Colour mean_radiance = (1.0 / nu) * solution.u[k];
                    const Real big = std::max(mean_radiance.x, std::max(mean_radiance.y, mean_radiance.z));
                    const Real jump = std::max(solution.d_pos[k].x, std::max(solution.d_pos[k].y, solution.d_pos[k].z));
                    if (big > 0.0 && jump >= 0.5 * big) {
                        out.jump_entries += 1;
                        jump_sum += d_hat[k].x + d_hat[k].y + d_hat[k].z;
                    }
                }
            }
            for (std::size_t c = 0; c < ctx.cells.size(); ++c) {
                for (const PrivateSet& set : ctx.cells[c].field.sets) {
                    out.private_by_cell[c] += set.count;
                    out.private_unknowns += set.count;
                }
            }
            out.jump_share = out.d_hat_sum > 0.0 ? jump_sum / out.d_hat_sum : Real(0.0);
            // The source T D-hat = F (X D-hat): D-hat handed over, laid on the in-entries.
            const Transport transport = make_transport(ctx.scene, ctx.ops.mode);
            std::vector<Colour> laid;
            apply_transport(transport, d_hat, laid);
            const EntryRelation* relation =
                ctx.products.has(product::KEPT_RELATION)
                    ? &ctx.products.get<EntryRelation>(product::KEPT_RELATION)
                    : nullptr;
            out.solution = solve(ctx.cells, ctx.ops, ctx.scene, std::vector<Colour>(N), laid,
                                 options, relation);
            for (const Colour& v : out.solution.u) {
                out.e_bar_sum += v.x + v.y + v.z;
            }
            cost.entries = ctx.scene.numbering.entry_count;
            cost.matrices = {{"the same solve with T D-hat as its source", out.solution.blocks_multiply_adds,
                              out.solution.rounds, 0}};
            char note[200];
            std::snprintf(note, sizeof note,
                          "D-hat on %ld out-entries (%ld held as not readable), %ld private unknowns "
                          "with no estimate (0); %d rounds",
                          out.estimated, out.unreadable, out.private_unknowns, out.solution.rounds);
            cost.note = note;
            ctx.products.make(product::PREDICTED_ERROR, std::move(out), name);
        };
        return stage;
    }

}  // namespace bolt
