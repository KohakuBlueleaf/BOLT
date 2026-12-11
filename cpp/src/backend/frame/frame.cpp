#include "bolt/backend/frame/frame.hpp"

#include <algorithm>
#include <chrono>
#include <set>
#include <stdexcept>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/rays_from_field.hpp"
#include "bolt/backend/solve/relation.hpp"

namespace bolt {

    namespace {

        using Clock = std::chrono::steady_clock;

        Real seconds_since(Clock::time_point t0) {
            return std::chrono::duration<Real>(Clock::now() - t0).count();
        }

        [[noreturn]] void refuse(const std::string& what) {
            throw std::invalid_argument("frame: " + what);
        }

        // The products the frame itself makes, before the stages and the loop.
        const char* const FRAME_MADE[] = {product::CELLS, product::SCENE, product::OPERATORS,
                                          product::CARRIER, product::CHANNELS,
                                          product::SOLUTION, product::KEPT_CELLS};

        bool made_by_frame(const std::string& name) {
            for (const char* made : FRAME_MADE) {
                if (name == made) {
                    return true;
                }
            }
            return false;
        }

        // Orders the stages of one `when` by their needs, from `available` (extended by
        // what each stage makes); the list's order where the needs allow it.
        std::vector<std::size_t> order_of(const std::vector<Stage>& stages, When when,
                                          std::set<std::string>& available,
                                          const std::map<std::string, std::size_t>& maker) {
            std::vector<std::size_t> pending, ordered;
            for (std::size_t i = 0; i < stages.size(); ++i) {
                if (stages[i].when == when) {
                    pending.push_back(i);
                }
            }
            while (!pending.empty()) {
                std::size_t pick = pending.size();
                for (std::size_t k = 0; k < pending.size() && pick == pending.size(); ++k) {
                    bool ready = true;
                    for (const std::string& need : stages[pending[k]].needs) {
                        ready = ready && available.count(need) != 0;
                    }
                    if (ready) {
                        pick = k;
                    }
                }
                if (pick == pending.size()) {
                    // No stage can run: say why for the first.
                    const Stage& s = stages[pending[0]];
                    for (const std::string& need : s.needs) {
                        if (available.count(need)) {
                            continue;
                        }
                        const auto made = maker.find(need);
                        if (need == product::SOLUTION && when == When::BEFORE_LOOP) {
                            refuse("stage '" + s.name + "' needs 'solution', which the loop makes "
                                   "after this stage");
                        }
                        if (made == maker.end()) {
                            refuse("stage '" + s.name + "' needs '" + need +
                                   "', which nobody makes");
                        }
                        const Stage& m = stages[made->second];
                        if (m.when == When::AFTER_LOOP && when == When::BEFORE_LOOP) {
                            refuse("stage '" + s.name + "' (before the loop) needs '" + need +
                                   "', which stage '" + m.name + "' makes after the loop");
                        }
                        refuse("stages '" + s.name + "' and '" + m.name +
                               "' need each other's products ('" + need + "')");
                    }
                }
                const Stage& s = stages[pending[pick]];
                for (const std::string& made : s.makes) {
                    available.insert(made);
                }
                ordered.push_back(pending[pick]);
                pending.erase(pending.begin() + static_cast<long>(pick));
            }
            return ordered;
        }

        void check_counts(const FrameCounts& counts) {
            if (counts.handover_m < 1 || counts.table_q < 1 || counts.table_s < 1) {
                refuse("handover_m, table_q and table_s are counts of 1 or more");
            }
        }

        // The rows of the assembly and of the operators, from what was given or made.
        StageCost assembly_row(const AssembledScene& scene, Real seconds) {
            StageCost row;
            row.name = "assembly";
            row.entries = scene.numbering.entry_count;
            row.stored_values = static_cast<Real>(scene.handover.vals.size() +
                                                  scene.table.G.vals.size());
            row.seconds = seconds;
            row.note = "pieces " + std::to_string(scene.faces.pieces.size()) +
                       ", hand-over values " + std::to_string(scene.handover.vals.size()) +
                       ", table values " + std::to_string(scene.table.G.vals.size()) +
                       ", table directions " + std::to_string(scene.table.counts.directions) +
                       " (strata " + std::to_string(scene.table.counts.strata) +
                       "), receivers " + std::to_string(scene.table.counts.receivers) +
                       ", splits " + std::to_string(scene.table.counts.splits);
            return row;
        }

        StageCost builder_row(const Operators& ops, Real seconds) {
            StageCost row;
            row.name = "builder";
            row.lines = ops.lines;
            row.segments = ops.answers;
            row.stored_values = static_cast<Real>(stored_count(ops));
            row.seconds = seconds;
            row.note = std::string(ops.mode.format == BlockFormat::SPARSE ? "sparse"
                                   : ops.mode.format == BlockFormat::DENSE ? "dense" : "low rank") +
                       ", built " + std::to_string(ops.builds) + " cells, cache hits " +
                       std::to_string(ops.cache_hits) + ", expressed " +
                       std::to_string(ops.expressed);
            return row;
        }

        void run_stage(const Stage& stage, StageContext& ctx, std::vector<StageCost>& costs,
                       const FrameCounts& counts) {
            if (counts.on_begin) {
                counts.on_begin(stage.name);
            }
            StageCost cost;
            const auto t0 = Clock::now();
            stage.run(ctx, cost);
            cost.seconds = seconds_since(t0);
            cost.name = stage.name;
            cost.when = stage.when;
            for (const std::string& made : stage.makes) {
                if (!ctx.products.has(made)) {
                    throw std::runtime_error("frame: stage '" + stage.name +
                                             "' did not make its product '" + made + "'");
                }
            }
            costs.push_back(cost);
        }

        // From the bound cells, scene and operators in the registry to the result.
        void run_from_bound(FrameResult& r, const FrameCounts& counts,
                            const std::vector<Stage>& stages, const StageOrder& order) {
            const std::vector<UnifiedCell>& cells = r.cells();
            std::vector<const UnifiedCell*> pointers;
            for (const UnifiedCell& c : cells) {
                pointers.push_back(&c);
            }
            const Carrier& carrier =
                r.products.make<Carrier>(product::CARRIER, Carrier(pointers), "frame");
            if (counts.on_begin) {
                counts.on_begin("channels");
            }
            const auto t_channels = Clock::now();
            const Channels& channels = r.products.make<Channels>(
                product::CHANNELS, Channels(carrier, r.scene()), "frame");
            StageCost made;
            made.name = "channels";
            made.entries = static_cast<long>(channels.bundles());
            made.stored_values = static_cast<Real>(channels.listed_faces());
            made.seconds = seconds_since(t_channels);
            const Channels::BuildCounts& b = channels.built();
            made.note = "bundles " + std::to_string(channels.bundles()) + ", listed faces " +
                        std::to_string(channels.listed_faces()) + "; pieces " +
                        std::to_string(b.pieces) + ", piece-face pairs " +
                        std::to_string(b.pairs) + ", candidates " +
                        std::to_string(b.candidates) + ", cone tests " +
                        std::to_string(b.cone_tests) + ", blocker tests " +
                        std::to_string(b.blocker_tests) + ", bundles with a list " +
                        std::to_string(b.listed);
            r.costs.push_back(made);
            // The cells whose unmixed light goes by lines (the empty space never).
            std::vector<char> chosen(cells.size(), 0);
            for (std::size_t c = 0; c < cells.size(); ++c) {
                // A cell with no ray part has no lines to carry: its blocks stay in bins.
                chosen[c] = cells[c].geometry.has_region() && cells[c].rays.present() ? 1 : 0;
            }
            r.products.make<std::vector<char>>(product::KEPT_CELLS, chosen, "frame");
            StageContext ctx{cells, r.scene(), r.operators(), carrier, r.products};
            for (const std::size_t i : order.before) {
                run_stage(stages[i], ctx, r.costs, counts);
            }
            // The loop.
            if (counts.on_begin) {
                counts.on_begin("loop");
            }
            const auto t0 = Clock::now();
            const EntryRelation* relation =
                r.products.has(product::KEPT_RELATION)
                    ? &r.products.get<EntryRelation>(product::KEPT_RELATION)
                    : nullptr;
            FieldSolution solution =
                solve(cells, r.operators(), r.scene(),
                      r.products.get<std::vector<Colour>>(product::S),
                      r.products.get<std::vector<Colour>>(product::LAID_IN), counts.solve,
                      relation);
            StageCost loop;
            loop.name = "loop";
            loop.seconds = seconds_since(t0);
            loop.rounds = solution.rounds;
            loop.multiply_adds_per_round = solution.t_count;
            loop.multiply_adds = static_cast<Real>(solution.rounds) * solution.t_count +
                                 static_cast<Real>(solution.corrections) *
                                     solution.coarse_correction_count +
                                 solution.coarse_build_count;
            loop.stored_values = static_cast<Real>(stored_count(r.operators(), relation)) +
                                 static_cast<Real>(r.scene().handover.vals.size() +
                                                   r.scene().table.G.vals.size()) +
                                 static_cast<Real>(solution.coarse_unknowns) *
                                     static_cast<Real>(solution.coarse_unknowns);
            loop.note = "applications of T " + std::to_string(solution.t_applications) +
                        ", corrections " + std::to_string(solution.corrections) +
                        ", coarse unknowns " + std::to_string(solution.coarse_unknowns);
            if (relation) {
                loop.note += ", G " + std::to_string(relation->multiply_adds()) + " values (" +
                             std::to_string(relation->by_lines.size() -
                                            static_cast<std::size_t>(std::count(
                                                relation->by_lines.begin(),
                                                relation->by_lines.end(), char(0)))) +
                             " cells by lines)";
            }
            r.products.make<FieldSolution>(product::SOLUTION, std::move(solution), "loop");
            r.costs.push_back(loop);
            for (const std::size_t i : order.after) {
                run_stage(stages[i], ctx, r.costs, counts);
            }
        }

    }  // namespace

    StageOrder order_stages(const std::vector<Stage>& stages) {
        std::map<std::string, std::size_t> maker;
        std::set<std::string> names;
        for (std::size_t i = 0; i < stages.size(); ++i) {
            const Stage& s = stages[i];
            if (s.name.empty() || !s.run) {
                refuse("stage " + std::to_string(i) + " has no name or no run");
            }
            if (!names.insert(s.name).second) {
                refuse("two stages are named '" + s.name + "'");
            }
            for (const std::string& made : s.makes) {
                if (made_by_frame(made)) {
                    refuse("stage '" + s.name + "' makes '" + made + "', which the frame makes");
                }
                const auto [it, fresh] = maker.emplace(made, i);
                if (!fresh) {
                    refuse("product '" + made + "' is made by stages '" + stages[it->second].name +
                           "' and '" + s.name + "'");
                }
            }
        }
        std::set<std::string> available = {product::CELLS, product::SCENE, product::OPERATORS,
                                           product::CARRIER, product::CHANNELS, product::KEPT_CELLS};
        StageOrder order;
        order.before = order_of(stages, When::BEFORE_LOOP, available, maker);
        for (const char* need : {product::S, product::LAID_IN}) {
            if (!available.count(need)) {
                refuse(std::string("the loop needs '") + need +
                       "', which no stage before it makes");
            }
        }
        available.insert(product::SOLUTION);
        order.after = order_of(stages, When::AFTER_LOOP, available, maker);
        return order;
    }

    namespace {

        // The stages as given, with the relation's stage added when no stage makes it.
        std::vector<Stage> with_relation_stage(const std::vector<Stage>& stages,
                                               const FrameCounts& counts) {
            std::vector<Stage> all = stages;
            for (const Stage& s : stages) {
                for (const std::string& made : s.makes) {
                    if (made == product::KEPT_RELATION) {
                        return all;
                    }
                }
            }
            KeptCounts lines;
            lines.l_p = counts.builder.l_p;
            lines.l_d = counts.builder.l_d;
            lines.max_events = counts.builder.max_events;
            lines.max_steps = 64 * counts.builder.max_events;
            lines.stream = counts.builder.stream + 2000;
            all.push_back(kept_relation_stage(lines));
            return all;
        }

    }  // namespace

    FrameResult run_frame(std::vector<UnifiedCell> cells, const FrameCounts& counts,
                          const std::vector<Stage>& given) {
        check_counts(counts);
        const std::vector<Stage> stages = with_relation_stage(given, counts);
        const StageOrder order = order_stages(stages);
        const auto t_all = Clock::now();
        FrameResult r;
        std::vector<UnifiedCell>& bound =
            r.products.make<std::vector<UnifiedCell>>(product::CELLS, std::move(cells), "frame");
        if (counts.on_begin) {
            counts.on_begin("assembly");
        }
        auto t0 = Clock::now();
        AssembledScene scene = assemble(bound, counts.handover_m, counts.table_q,
                                        counts.table_s);
        r.costs.push_back(assembly_row(scene, seconds_since(t0)));
        if (counts.on_begin) {
            counts.on_begin("builder");
        }
        t0 = Clock::now();
        Operators ops = prepare_operators(bound, scene, counts.builder, counts.storage);
        for (std::size_t c = 0; c < bound.size(); ++c) {
            UnifiedCell& cell = bound[c];
            // A cell with a field part and no ray part, or that gives the field part
            // only, has the framework's table ray part on the assembly's entries.
            if (cell.geometry.has_region() &&
                (!cell.rays.present() || cell.declaration.gives == Gives::FIELD_ONLY)) {
                cell.rays = rays_from_field(cell, scene.cell_entries[c]);
            }
        }
        r.costs.push_back(builder_row(ops, seconds_since(t0)));
        r.products.make<AssembledScene>(product::SCENE, std::move(scene), "frame");
        r.products.make<Operators>(product::OPERATORS, std::move(ops), "frame");
        run_from_bound(r, counts, stages, order);
        r.seconds = seconds_since(t_all);
        return r;
    }

    FrameResult run_frame_bound(std::vector<UnifiedCell> cells, AssembledScene scene,
                                Operators operators, const FrameCounts& counts,
                                const std::vector<Stage>& given) {
        const std::vector<Stage> stages = with_relation_stage(given, counts);
        const StageOrder order = order_stages(stages);
        const auto t_all = Clock::now();
        FrameResult r;
        r.products.make<std::vector<UnifiedCell>>(product::CELLS, std::move(cells), "frame");
        r.costs.push_back(assembly_row(scene, 0.0));
        r.costs.push_back(builder_row(operators, 0.0));
        r.products.make<AssembledScene>(product::SCENE, std::move(scene), "frame");
        r.products.make<Operators>(product::OPERATORS, std::move(operators), "frame");
        run_from_bound(r, counts, stages, order);
        r.seconds = seconds_since(t_all);
        return r;
    }

    std::vector<Stage> standard_stages(const LampCounts& lamp) {
        return {lamp_end_stage(lamp), differences_stage()};
    }

}  // namespace bolt
