#include "bolt/backend/refine/scatter.hpp"

#include <cmath>
#include <utility>

#include "bolt/backend/solve/differences.hpp"
#include "bolt/backend/solve/relation.hpp"

namespace bolt {

    Stage scatter_stage(const LampCounts& lamp, const SolveOptions& options) {
        Stage stage;
        stage.name = "scatter";
        stage.when = When::AFTER_LOOP;
        stage.needs = {product::SOLUTION, product::SCENE, product::OPERATORS, product::CARRIER,
                       product::S, product::LAID_IN};
        stage.makes = {PRODUCT_SCATTER};
        stage.run = [lamp, options, name = stage.name](StageContext& ctx, StageCost& cost) {
            LampCounts second = lamp;
            second.stream = lamp.stream + 1;
            const LampSide side = lamp_side(ctx.carrier, ctx.scene, second);
            const std::vector<Colour>& S = ctx.products.get<std::vector<Colour>>(product::S);
            const std::vector<Colour>& laid =
                ctx.products.get<std::vector<Colour>>(product::LAID_IN);
            const Real scale = 1.0 / std::sqrt(Real(2.0));
            std::vector<Colour> dS(S.size()), d_laid(S.size());
            for (std::size_t i = 0; i < S.size(); ++i) {
                dS[i] = scale * (S[i] - side.S[i]);
                d_laid[i] = scale * (laid[i] - side.laid_in[i]);
            }
            const EntryRelation* relation =
                ctx.products.has(product::KEPT_RELATION)
                    ? &ctx.products.get<EntryRelation>(product::KEPT_RELATION)
                    : nullptr;
            FieldSolution du =
                solve(ctx.cells, ctx.ops, ctx.scene, dS, d_laid, options, relation);
            make_differences(ctx.scene, ctx.ops, du, nullptr, relation);
            cost.lines = side.ledger.lines;
            cost.segments = side.ledger.steps;
            cost.rounds = du.rounds;
            cost.multiply_adds_per_round = du.t_count;
            cost.multiply_adds = static_cast<Real>(du.rounds) * du.t_count +
                                 static_cast<Real>(du.corrections) * du.coarse_correction_count +
                                 du.coarse_build_count;
            cost.entries = ctx.scene.numbering.entry_count;
            cost.note = "a second lamp side and the solve of its half difference";
            ctx.products.make(PRODUCT_SCATTER, std::move(du), name);
        };
        return stage;
    }

}  // namespace bolt
