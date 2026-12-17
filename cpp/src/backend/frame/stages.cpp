#include "bolt/backend/frame/stage.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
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

        // Whether the frame's one source is launched by its lines (position and direction drawn together) rather
        // than laid as the right-hand side: a single finite source cell that has both forms and states no
        // preference, and whose light reaches a part whose first rays are positive (the scan of the two tables
        // stops at the first such link). The link says where the lines are worth their cost; it does not say that
        // the light is visible there.
        bool launches_by_lines(const StageContext& ctx) {
            int source = -1;
            for (int i = 0; i < ctx.carrier.count(); ++i) {
                const UnifiedCell& cell = ctx.carrier.cell(i);
                const Source& s = cell.source;
                if (!s.present()) {
                    continue;
                }
                if (source >= 0 || cell.declaration.source != SourceAsks::NO_PREFERENCE || !s.emit || !s.toward ||
                    !s.toward_complete || s.sky || s.field.empty() || !cell.abilities.has(Ability::SOURCE_FIELD) ||
                    !cell.abilities.has(Ability::ANALYTIC_SOURCE)) {
                    return false;
                }
                source = i;
            }
            if (source < 0) {
                return false;
            }
            const EntryNumbering& num = ctx.scene.numbering;
            for (const Triplets* table : {&ctx.scene.table.G, &ctx.scene.handover}) {
                for (std::size_t k = 0; k < table->vals.size(); ++k) {
                    if (num.cell_of[static_cast<std::size_t>(table->cols[k])] != source || !(table->vals[k] > 0)) {
                        continue;
                    }
                    const std::size_t in = static_cast<std::size_t>(table->rows[k]);
                    const auto& part = ctx.ops.parts[static_cast<std::size_t>(num.cell_of[in])];
                    if (!part || !part->first_rays) {
                        continue;
                    }
                    const Colour r = part->first_rays->at(static_cast<std::size_t>(num.local_of[in]));
                    if (r.x > 0 || r.y > 0 || r.z > 0) {
                        return true;
                    }
                }
            }
            return false;
        }

    }  // namespace

    Stage lamp_end_stage(const LampCounts& counts) {
        return lamp_end_stage(counts, {});
    }

    Stage lamp_end_stage(const LampCounts& counts, std::vector<LampPencil> pencils) {
        Stage stage;
        stage.name = "lamp end";
        stage.when = When::BEFORE_LOOP;
        stage.needs = {product::CHANNELS, product::SCENE, product::OPERATORS, product::CARRIER};
        stage.makes = {product::S,
                       product::LAID_IN,
                       product::LAMP_LEDGER,
                       product::LAMP_SEQUENCES,
                       product::SOURCE_CARRIERS,
                       product::LAMP_SHARES,
                       product::LAMP_CROSSINGS,
                       product::LAMP_INCIDENT,
                       product::AFTER_FIRST,
                       product::FIRST_EXIT,
                       product::FIRST_BOUNDARY};
        const bool maps = counts.pencil_first != PencilFirst::OFF;
        if (maps) {
            stage.makes.push_back(product::LAMP_MAPS);
        }
        stage.run = [counts, pencils = std::move(pencils), maps, name = stage.name](StageContext& ctx,
                                                                                    StageCost& cost) {
            LampCounts used = counts;
            if (used.lines == 0 && used.lines_a_entry < 1) {
                used.lines_a_entry = declared_lines_a_entry(ctx.carrier, ctx.scene, ctx.ops.built);
            }
            const bool joint = used.area_first_flight && used.field_sources == SOURCES_AS_DECLARED && pencils.empty() &&
                               used.direction_side > 0 && used.lines == 0 && launches_by_lines(ctx);
            if (joint) {
                // The source's light is carried by its lines alone (its field form is not laid). The lamp end's
                // pencil maps are off here only: the read's maps are made by the read maps stage.
                used.field_sources = SOURCES_RAYS;
                used.pencil_first = PencilFirst::OFF;
                // A lattice of p x p positions and d x d directions, p at most d and p^2 d^2 at most the
                // number of entries: a line for each entry at the most, each stratum drawn once.
                const long d = used.direction_side;
                const long positions =
                    std::clamp(static_cast<long>(std::sqrt(static_cast<Real>(ctx.scene.numbering.entry_count)) /
                                                 static_cast<Real>(d)),
                               1L, d);
                constexpr long limit = std::numeric_limits<int>::max();
                if (d > limit / d || positions > (limit / d / d) / positions) {
                    throw std::invalid_argument("the finite source's lines do not fit the count of emit()");
                }
                used.lines = positions * positions * d * d;
            }
            LampSide side = lamp_side(ctx.carrier, ctx.scene, used, pencils,
                                      &ctx.products.get<Channels>(product::CHANNELS), &ctx.ops.spread, &ctx.ops.fine);
            cost.channel = side.ledger.channel;
            cost.lines = side.ledger.lines;
            cost.dispatched = side.ledger.dispatched + side.map_counts.traced_points + side.map_counts.merged_lines;
            cost.dispatch_pilots = side.ledger.pilot_dispatches;
            cost.segments = side.ledger.steps + side.map_counts.answers + side.map_counts.empty_stretches;
            cost.events = side.ledger.events;
            cost.draws = side.ledger.line_draws;
            const OpCount unknowns = static_cast<OpCount>(ctx.scene.numbering.unknown_count);
            cost.stored = {
                {"S", unknowns}, {"laid_in", unknowns}, {"incident light of the rows (parallel to S)", unknowns}};
            cost.note = text("of the segments passes %ld", side.ledger.passes);
            if (joint) {
                cost.note += text("; the finite source launched by %ld lines (position and direction drawn together)",
                                  used.lines);
            }
            cost.note += text("; event-share pilot: bundles with no record %ld", side.ledger.pilot_unseen_bundles);
            if (side.ledger.asked_lines > 0) {
                char rule[200];
                std::snprintf(rule, sizeof rule,
                              "; by the rule: %ld lines asked, pilots %ld lines, E_eff %.0f, f_S %.3f, "
                              "f_stay %.3f",
                              side.ledger.asked_lines, side.ledger.pilot_lines,
                              static_cast<double>(side.ledger.effective_entries),
                              static_cast<double>(side.ledger.power_share),
                              static_cast<double>(side.ledger.stay_share));
                cost.note += rule;
            }
            if (!side.light_maps.empty()) {
                const PencilCounts& m = side.map_counts;
                cost.note +=
                    text("; pencil %ld points", side.ledger.pencil_points) +
                    text(", %ld crossings of the first segments laid", side.ledger.crossings) +
                    text(", %ld walked from the origin", side.ledger.pencil_fallbacks) +
                    text("; lattice cells whose lines turn: %ld laid over quads, %ld splits, %ld laid as points",
                         side.ledger.quads, side.ledger.quad_splits, side.ledger.quad_points);
                if (m.unresolved_lines > 0) {
                    cost.note += text("; map lines ended by a work budget (unresolved): %ld", m.unresolved_lines);
                }
                if (used.pencil_first == PencilFirst::RASTER) {
                    // The map by raster: geometric operations, no line.
                    cost.geometric = {{"map triangles submitted", static_cast<OpCount>(m.triangles_submitted)},
                                      {"map lattice points tested", static_cast<OpCount>(m.points_tested)},
                                      {"map lattice points covered", static_cast<OpCount>(m.points_covered)},
                                      {"map edges looked up", static_cast<OpCount>(m.edges_looked_up)},
                                      {"map face triangles (crossings)", static_cast<OpCount>(m.face_triangles)},
                                      {"map face lattice points tested", static_cast<OpCount>(m.face_points_tested)},
                                      {"map face lattice points covered", static_cast<OpCount>(m.face_points_covered)}};
                    cost.note +=
                        text("; map by raster, lines merged %ld (answers %ld)", m.merged_lines, m.merged_answers);
                } else {
                    cost.note += text("; map by lines: answers %ld, empty stretches %ld, cells "
                                      "crossed %ld",
                                      m.answers, m.empty_stretches, m.cells_crossed);
                }
            }
            ctx.products.make(product::LAMP_LEDGER, side.ledger, name);
            ctx.products.make(product::LAMP_SEQUENCES, side.sequences, name);
            ctx.products.make(product::SOURCE_CARRIERS, side.carriers, name);
            ctx.products.make(product::LAMP_SHARES, std::move(side.shares), name);
            ctx.products.make(product::LAMP_CROSSINGS, std::move(side.crossings), name);
            if (maps) {
                ctx.products.make(product::LAMP_MAPS, std::move(side.light_maps), name);
            }
            ctx.products.make(product::FIRST_BOUNDARY, std::move(side.first_boundary), name);
            ctx.products.make(product::FIRST_EXIT, std::move(side.first_exit), name);
            ctx.products.make(product::AFTER_FIRST, std::move(side.after_first), name);
            ctx.products.make(product::LAMP_INCIDENT, std::move(side.incident), name);
            ctx.products.make(product::S, std::move(side.S), name);
            ctx.products.make(product::LAID_IN, std::move(side.laid_in), name);
        };
        return stage;
    }

    Stage read_maps_stage(const LampCounts& counts) {
        Stage stage;
        stage.name = "read maps";
        stage.when = When::BEFORE_LOOP;
        const bool maps = counts.pencil_first != PencilFirst::OFF;
        if (maps) {
            stage.needs = {product::LAMP_MAPS, product::SOURCE_CARRIERS};
            stage.makes = {product::LIGHT_MAPS};
        }
        stage.run = [counts, maps, name = stage.name](StageContext& ctx, StageCost& cost) {
            if (!maps) {
                return;
            }
            std::vector<LampSide::LightMap> lamp_maps =
                std::move(ctx.products.get<std::vector<LampSide::LightMap>>(product::LAMP_MAPS));
            const long from_lamp = static_cast<long>(lamp_maps.size());
            PencilCounts made;
            std::vector<LampSide::LightMap> all = read_light_maps(
                ctx.carrier, ctx.scene, counts, ctx.products.get<std::vector<SourceCarrier>>(product::SOURCE_CARRIERS),
                std::move(lamp_maps), &made);
            cost.dispatched = made.traced_points + made.merged_lines;
            cost.geometric = {{"map triangles submitted", static_cast<OpCount>(made.triangles_submitted)},
                              {"map lattice points tested", static_cast<OpCount>(made.points_tested)},
                              {"map lattice points covered", static_cast<OpCount>(made.points_covered)},
                              {"map edges looked up", static_cast<OpCount>(made.edges_looked_up)}};
            cost.note = text("maps: %ld of the lamp end's pencils, %ld made for the read", from_lamp,
                             static_cast<long>(all.size()) - from_lamp);
            ctx.products.make(product::LIGHT_MAPS, std::move(all), name);
        };
        return stage;
    }

    Stage kept_relation_stage(const KeptCounts& counts) {
        Stage stage;
        stage.name = "kept relation";
        stage.when = When::BEFORE_LOOP;
        stage.needs = {product::SCENE, product::OPERATORS, product::CARRIER, product::KEPT_CELLS, product::CHANNELS};
        stage.makes = {product::KEPT_RELATION};
        stage.run = [name = stage.name, counts](StageContext& ctx, StageCost& cost) {
            const std::vector<char>& chosen = ctx.products.get<std::vector<char>>(product::KEPT_CELLS);
            KeptLedger ledger;
            EntryRelation relation = exit_relation(ctx.carrier, ctx.scene, ctx.ops, chosen, counts, &ledger,
                                                   &ctx.products.get<Channels>(product::CHANNELS));
            // The ledger per unit flux of every in-entry, summed with the in-entries'
            // measures: what a field of one radiance in every in-entry of the chosen
            // cells does (shares of the emitted flux).
            Colour emitted{}, dropped{}, kept{}, landed{}, absorbed{}, sink{}, cut{}, unresolved{}, lost{}, laid{};
            // The in-entries (G) first; the private unknowns' rows (H) come after them, per unit of the
            // unknown (their kept shares are summed apart).
            Colour h_kept{}, g_kept{};
            const std::size_t entry_count = static_cast<std::size_t>(ctx.scene.numbering.entry_count);
            for (std::size_t g = entry_count; g < ledger.kept.size(); ++g) {
                h_kept = h_kept + ledger.kept[g];
            }
            for (std::size_t e = 0; e < ledger.kept.size() && e < entry_count; ++e) {
                g_kept = g_kept + ledger.kept[e];
            }
            for (std::size_t e = 0; e < ledger.emitted.size() && e < entry_count; ++e) {
                const Real m = ctx.scene.measure(static_cast<int>(e));
                emitted = emitted + m * ledger.emitted[e];
                dropped = dropped + m * ledger.dropped[e];
                kept = kept + m * ledger.kept[e];
                landed = landed + m * ledger.landed[e];
                absorbed = absorbed + m * ledger.absorbed[e];
                sink = sink + m * ledger.sink[e];
                lost = lost + m * ledger.lost[e];
                cut = cut + m * ledger.cut[e];
                if (e < ledger.unresolved.size()) {
                    unresolved = unresolved + m * ledger.unresolved[e];
                }
                laid = laid + m * ledger.laid_in[e];
            }
            const Real total = emitted.x + emitted.y + emitted.z;
            const auto share = [total](Colour c) {
                return static_cast<double>(total > 0 ? 100 * (c.x + c.y + c.z) / total : Real(0));
            };
            char buffer[480];
            std::snprintf(buffer, sizeof buffer,
                          "of the segments passes %ld; of a uniform field's flux: retained by home operator "
                          "(includes non-departures) %.2f%%, absorbed on walk %.2f%%, sink "
                          "%.2f%%, cut %.2f%%, unresolved (incl. unsupported first rays) %.6g%%, lost %.6g%%, "
                          "laid on a cell with no ray part %.2f%%, landed %.2f%% "
                          "(assigned to G, D + R where split, not exit flux: %.2f%%)",
                          ledger.passes, share(dropped), share(absorbed), share(sink), share(cut), share(unresolved),
                          share(lost), share(laid), share(landed), share(kept));
            cost.note = buffer;
            {
                // G (the in-entries) and H (the private unknowns) side by side: the share of an entry's
                // (or unknown's) flux that goes on as lines, summed over each, per unit of each, mean of
                // the channels.
                char g_note[160];
                std::snprintf(g_note, sizeof g_note, "; kept, summed per unit of each unknown, G (in-entries) %.4g",
                              static_cast<double>((g_kept.x + g_kept.y + g_kept.z) / 3.0));
                cost.note += g_note;
            }
            if (ctx.scene.numbering.unknown_count > ctx.scene.numbering.entry_count) {
                // H: the share of the private unknowns' exits that goes on as lines (a unit of each).
                char h_note[160];
                std::snprintf(h_note, sizeof h_note, ", H (the private unknowns' exits as lines) %.4g",
                              static_cast<double>((h_kept.x + h_kept.y + h_kept.z) / 3.0));
                cost.note += h_note;
            }
            cost.lines = relation.made.lines;
            cost.dispatched = relation.made.dispatched;
            cost.dispatch_pilots = relation.made.pilot_dispatches;
            cost.segments = relation.made.segments;
            cost.events = ledger.events;
            cost.draws = ledger.line_draws;
            cost.entries = ledger.in_entries;
            cost.channel = ledger.channel;
            cost.stored = {{"G and H (rows, kept and lost by unknown)", static_cast<OpCount>(relation.stored())}};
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
            const EntryRelation* relation = ctx.products.has(product::KEPT_RELATION)
                                                ? &ctx.products.get<EntryRelation>(product::KEPT_RELATION)
                                                : nullptr;
            make_differences(ctx.scene, ctx.ops, solution, &report, relation);
            cost.entries = ctx.scene.numbering.entry_count;
            cost.matrices = {{"the KEPT blocks' values", 0, 0, static_cast<OpCount>(report.kept_values)},
                             {"the transport (two passes)", 0, 0, static_cast<OpCount>(report.transport_values)},
                             {"the first differences", 0, 0, static_cast<OpCount>(report.first_differences)}};
            cost.stored = {{"d_pos and d_dir", 2 * static_cast<OpCount>(ctx.scene.numbering.entry_count)}};
            cost.note = text("overfilled %ld, unreadable %ld, laid light unplaced %ld", report.overfilled,
                             report.unreadable, report.laid_unplaced);
            ctx.products.make(product::DIFFERENCES, report, name);
        };
        return stage;
    }

    Stage particle_tally_stage(const TallyCounts& counts, const std::vector<std::vector<int>>& blocks) {
        Stage stage;
        stage.name = "particle tally";
        stage.when = When::AFTER_LOOP;
        stage.needs = {product::CARRIER, product::SCENE, product::CHANNELS};
        stage.makes = {product::PARTICLE_TALLY};
        stage.run = [counts, blocks, name = stage.name](StageContext& ctx, StageCost& cost) {
            ParticleTally tally =
                particle_tally(ctx.carrier, ctx.scene, counts, blocks, &ctx.products.get<Channels>(product::CHANNELS));
            cost.channel = tally.ledger.channel;
            cost.lines = tally.ledger.lines;
            cost.dispatched = tally.ledger.dispatched;
            cost.segments = tally.ledger.steps;
            cost.events = tally.ledger.events;
            cost.draws = tally.ledger.line_draws;
            cost.note = text("%ld batches", tally.batches);
            ctx.products.make(product::PARTICLE_TALLY, std::move(tally), name);
        };
        return stage;
    }

}  // namespace bolt
