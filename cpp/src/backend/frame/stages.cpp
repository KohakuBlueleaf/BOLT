#include "bolt/backend/frame/stage.hpp"

#include <utility>

#include "bolt/backend/solve/differences.hpp"
#include "bolt/backend/solve/relation.hpp"

namespace bolt {

    namespace {

        std::string text(const char* format, long a, long b = 0, long c = 0) {
            char buffer[160];
            std::snprintf(buffer, sizeof buffer, format, a, b, c);
            return buffer;
        }

    }  // namespace

    Stage lamp_end_stage(const LampCounts& counts) {
        Stage stage;
        stage.name = "lamp end";
        stage.when = When::BEFORE_LOOP;
        stage.makes = {product::S, product::LAID_IN, product::LAMP_LEDGER, product::LAMP_CHANNELS,
                       product::SOURCE_CARRIERS};
        stage.run = [counts, name = stage.name](StageContext& ctx, StageCost& cost) {
            LampSide side = lamp_side(ctx.carrier, ctx.scene, counts);
            cost.lines = side.ledger.lines;
            cost.segments = side.ledger.steps;
            cost.note = text("events %ld, passes %ld", side.ledger.events, side.ledger.passes);
            ctx.products.make(product::LAMP_LEDGER, side.ledger, name);
            ctx.products.make(product::LAMP_CHANNELS, side.channels, name);
            ctx.products.make(product::SOURCE_CARRIERS, side.carriers, name);
            ctx.products.make(product::S, std::move(side.S), name);
            ctx.products.make(product::LAID_IN, std::move(side.laid_in), name);
        };
        return stage;
    }

    Stage kept_relation_stage() {
        Stage stage;
        stage.name = "kept relation";
        stage.when = When::BEFORE_LOOP;
        stage.needs = {product::SCENE, product::OPERATORS, product::KEPT_CELLS};
        stage.makes = {product::KEPT_RELATION};
        stage.run = [name = stage.name](StageContext& ctx, StageCost& cost) {
            EntryRelation relation = relation_from_kept_blocks(
                ctx.ops, ctx.scene, ctx.products.get<std::vector<char>>(product::KEPT_CELLS));
            cost.lines = relation.made.lines;
            cost.segments = relation.made.segments;
            cost.stored_values = static_cast<Real>(relation.stored());
            cost.note = text("values %ld, answers %ld", relation.multiply_adds(),
                             relation.made.answers);
            ctx.products.make(product::KEPT_RELATION, std::move(relation), name);
        };
        return stage;
    }

    Stage differences_stage() {
        Stage stage;
        stage.name = "differences";
        stage.when = When::AFTER_LOOP;
        stage.needs = {product::SOLUTION, product::SCENE, product::OPERATORS};
        stage.makes = {product::DIFFERENCES};
        stage.run = [name = stage.name](StageContext& ctx, StageCost& cost) {
            FieldSolution& solution = ctx.products.get<FieldSolution>(product::SOLUTION);
            DifferenceReport report;
            const EntryRelation* relation =
                ctx.products.has(product::KEPT_RELATION)
                    ? &ctx.products.get<EntryRelation>(product::KEPT_RELATION)
                    : nullptr;
            make_differences(ctx.scene, ctx.ops, solution, &report, relation);
            cost.entries = ctx.scene.numbering.entry_count;
            cost.stored_values = 2.0 * static_cast<Real>(ctx.scene.numbering.entry_count);
            cost.note = text("overfilled %ld, unreadable %ld, laid light unplaced %ld",
                             report.overfilled, report.unreadable, report.laid_unplaced);
            ctx.products.make(product::DIFFERENCES, report, name);
        };
        return stage;
    }

    Stage particle_tally_stage(const TallyCounts& counts,
                               const std::vector<std::vector<int>>& blocks) {
        Stage stage;
        stage.name = "particle tally";
        stage.when = When::AFTER_LOOP;
        stage.needs = {product::CARRIER, product::SCENE};
        stage.makes = {product::PARTICLE_TALLY};
        stage.run = [counts, blocks, name = stage.name](StageContext& ctx, StageCost& cost) {
            ParticleTally tally = particle_tally(ctx.carrier, ctx.scene, counts, blocks);
            cost.lines = tally.ledger.lines;
            cost.segments = tally.ledger.steps;
            cost.note = text("%ld batches", tally.batches);
            ctx.products.make(product::PARTICLE_TALLY, std::move(tally), name);
        };
        return stage;
    }

}  // namespace bolt
