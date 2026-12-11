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
        return lamp_end_stage(counts, {});
    }

    Stage lamp_end_stage(const LampCounts& counts, std::vector<LampPencil> pencils) {
        Stage stage;
        stage.name = "lamp end";
        stage.when = When::BEFORE_LOOP;
        stage.makes = {product::S, product::LAID_IN, product::LAMP_LEDGER, product::LAMP_CHANNELS,
                       product::SOURCE_CARRIERS};
        const bool maps = counts.pencil_first != PencilFirst::OFF && !pencils.empty();
        if (maps) {
            stage.makes.push_back(product::LIGHT_MAPS);
        }
        stage.run = [counts, pencils = std::move(pencils), maps, name = stage.name](
                        StageContext& ctx, StageCost& cost) {
            LampSide side = lamp_side(ctx.carrier, ctx.scene, counts, pencils);
            cost.lines = side.ledger.lines;
            cost.segments = side.ledger.steps + side.map_counts.answers +
                            side.map_counts.empty_stretches;
            cost.note = text("events %ld, passes %ld", side.ledger.events, side.ledger.passes);
            if (maps) {
                const PencilCounts& m = side.map_counts;
                cost.note += text("; pencil %ld points", side.ledger.pencil_points,
                                  side.ledger.pencil_fallbacks) +
                             text(", %ld walked from the origin", side.ledger.pencil_fallbacks);
                cost.note += counts.pencil_first == PencilFirst::RASTER
                                 ? text("; map by raster: triangles %ld, points tested %ld, "
                                        "covered %ld",
                                        m.triangles_submitted, m.points_tested, m.points_covered) +
                                       text(", lines merged %ld", m.merged_lines)
                                 : text("; map by lines: answers %ld, empty stretches %ld, cells "
                                        "crossed %ld",
                                        m.answers, m.empty_stretches, m.cells_crossed);
            }
            ctx.products.make(product::LAMP_LEDGER, side.ledger, name);
            ctx.products.make(product::LAMP_CHANNELS, side.channels, name);
            ctx.products.make(product::SOURCE_CARRIERS, side.carriers, name);
            if (maps) {
                ctx.products.make(product::LIGHT_MAPS, std::move(side.light_maps), name);
            }
            ctx.products.make(product::S, std::move(side.S), name);
            ctx.products.make(product::LAID_IN, std::move(side.laid_in), name);
        };
        return stage;
    }

    Stage kept_relation_stage(KeptMaking making, const KeptCounts& counts) {
        Stage stage;
        stage.name = "kept relation";
        stage.when = When::BEFORE_LOOP;
        stage.needs = {product::SCENE, product::OPERATORS, product::CARRIER,
                       product::KEPT_CELLS};
        stage.makes = {product::KEPT_RELATION};
        stage.run = [name = stage.name, making, counts](StageContext& ctx, StageCost& cost) {
            const std::vector<char>& chosen =
                ctx.products.get<std::vector<char>>(product::KEPT_CELLS);
            EntryRelation relation;
            if (making == KeptMaking::BLOCKS) {
                relation = relation_from_kept_blocks(ctx.ops, ctx.scene, chosen);
                cost.note = text("from the blocks: values %ld", relation.multiply_adds());
            } else {
                KeptCounts used = counts;
                used.cut_at_exit = making == KeptMaking::LINES_CUT;
                KeptLedger ledger;
                relation = kept_relation(ctx.carrier, ctx.scene, chosen, used, &ledger);
                // The ledger per unit flux of every in-entry, summed with the in-entries'
                // measures: what a field of one radiance in every in-entry of the chosen
                // cells does (shares of the emitted flux).
                Colour emitted{}, dropped{}, kept{}, landed{}, absorbed{}, sink{}, cut{}, laid{};
                for (std::size_t e = 0; e < ledger.emitted.size(); ++e) {
                    const Real m = ctx.scene.measure(static_cast<int>(e));
                    emitted = emitted + m * ledger.emitted[e];
                    dropped = dropped + m * ledger.dropped[e];
                    kept = kept + m * ledger.kept[e];
                    landed = landed + m * ledger.landed[e];
                    absorbed = absorbed + m * ledger.absorbed[e];
                    sink = sink + m * ledger.sink[e];
                    cut = cut + m * ledger.cut[e];
                    laid = laid + m * ledger.laid_in[e];
                }
                const Real total = emitted.x + emitted.y + emitted.z;
                const auto share = [total](Colour c) {
                    return total > 0.0 ? 100.0 * (c.x + c.y + c.z) / total : Real(0);
                };
                char buffer[320];
                std::snprintf(buffer, sizeof buffer,
                              "%s: values %ld, answers %ld; of a uniform field's flux: mixed in the "
                              "cell it enters %.2f%%, absorbed (inside or on the way) %.2f%%, sink "
                              "%.2f%%, cut %.2f%%, laid on a cell with no ray part %.2f%%, landed "
                              "%.2f%% (what left its cell unmixed: %.2f%%)",
                              making == KeptMaking::LINES ? "by lines" : "by lines cut at the exit",
                              relation.multiply_adds(), relation.made.answers, share(dropped),
                              share(absorbed), share(sink), share(cut), share(laid), share(landed),
                              share(kept));
                cost.note = buffer;
            }
            cost.lines = relation.made.lines;
            cost.segments = relation.made.segments;
            cost.stored_values = static_cast<Real>(relation.stored());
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
