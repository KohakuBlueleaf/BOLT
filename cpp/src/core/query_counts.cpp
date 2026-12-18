#include "bolt/core/query_counts.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace bolt {
    QueryLedger::QueryLedger(bool enabled) {
        if (enabled) {
            if (active != nullptr) {
                throw std::logic_error("one query ledger per process");
            }
            static std::size_t generation = 0;
            generation_ = ++generation;
            active = this;
        }
    }

    QueryLedger::~QueryLedger() {
        if (active == this) {
            active = nullptr;
        }
    }

    QueryCounts* QueryLedger::slot() {
        thread_local std::size_t generation = 0;
        thread_local QueryCounts* local = nullptr;
        if (generation != generation_) {
            std::lock_guard guard(mutex_);
            local = &counts_.emplace_back();
            generation = generation_;
        }
        return local;
    }

    void QueryLedger::report(const char* stage) {
        if (active != this) {
            return;
        }
        std::string name(stage);
        for (char& c : name) {
            if (c == ' ') {
                c = '_';
            }
        }
        const auto emit = [&](const char* kind, QueryWork QueryCounts::* field) {
            QueryWork sum;
            for (const auto& slot : counts_) {
                const auto& w = slot.*field;
                sum.traces += w.traces;
                sum.empty += w.empty;
                sum.nodes += w.nodes;
                sum.tests += w.tests;
            }
            if (sum.traces || sum.empty || sum.nodes || sum.tests) {
                std::printf("QUERY_COUNTS stage=%s kind=%s traces=%lld empty=%lld nodes=%lld tests=%lld\n",
                            name.c_str(), kind, sum.traces, sum.empty, sum.nodes, sum.tests);
            }
        };
        emit("cell_nearest", &QueryCounts::cell_nearest);
        emit("cell_all", &QueryCounts::cell_all);
        emit("cell_pair", &QueryCounts::cell_pair);
        emit("cell_analytic", &QueryCounts::cell_analytic);
        emit("first_face", &QueryCounts::first_face);
        emit("region", &QueryCounts::region);
        emit("entry_plane", &QueryCounts::entry_plane);
        QueryCounts sum;
        for (auto& slot : counts_) {
            sum.rank_draws += slot.rank_draws;
            sum.angular_draws += slot.angular_draws;
            sum.grid_draws += slot.grid_draws;
            sum.continuations += slot.continuations;
            sum.slots += slot.slots;
            sum.mass_probes += slot.mass_probes;
            sum.views += slot.views;
            sum.points += slot.points;
            sum.triangles += slot.triangles;
            sum.tested += slot.tested;
            sum.covered += slot.covered;
            sum.face_triangles += slot.face_triangles;
            sum.face_tested += slot.face_tested;
            sum.face_covered += slot.face_covered;
            sum.merged_lines += slot.merged_lines;
            sum.merged_answers += slot.merged_answers;
            sum.cell_pair.traces += slot.cell_pair.traces;
            sum.pair_boxes += slot.pair_boxes;
            sum.pair_hits += slot.pair_hits;
            sum.max_layers = std::max(sum.max_layers, slot.max_layers);
            sum.leaf_tests += slot.leaf_tests;
            sum.entry_capacity = std::max(sum.entry_capacity, slot.entry_capacity);
            sum.probes += slot.probes;
            sum.bounds += slot.bounds;
            sum.winners += slot.winners;
            sum.restarts += slot.restarts;
            sum.lamp_entry_reuse += slot.lamp_entry_reuse;
            sum.pass_bundles += slot.pass_bundles;
            sum.pass_list += slot.pass_list;
            sum.pass_cells += slot.pass_cells;
            sum.pass_edges += slot.pass_edges;
            sum.pass_hits += slot.pass_hits;
            sum.pass_sinks += slot.pass_sinks;
            sum.pass_fallback += slot.pass_fallback;
            sum.region_tiles += slot.region_tiles;
            sum.region_bounds += slot.region_bounds;
            sum.region_covered += slot.region_covered;
            sum.region_reconstructed += slot.region_reconstructed;
            sum.region_fallback += slot.region_fallback;
            sum.direction_views += slot.direction_views;
            sum.direction_points += slot.direction_points;
            sum.direction_planes += slot.direction_planes;
            sum.direction_boxes += slot.direction_boxes;
            sum.direction_tests += slot.direction_tests;
            sum.direction_used += slot.direction_used;
            slot = {};
        }
        if (sum.direction_views) {
            std::printf(
                "DIRECTION_RASTER stage=%s views=%lld points=%lld planes=%lld boxes=%lld tests=%lld used=%lld\n",
                name.c_str(), sum.direction_views, sum.direction_points, sum.direction_planes, sum.direction_boxes,
                sum.direction_tests, sum.direction_used);
        }
        if (sum.pass_bundles) {
            std::printf("PASS_CHANNELS stage=%s bundles=%lld records=%lld cells=%lld edges=%lld hits=%lld sinks=%lld "
                        "fallback=%lld\n",
                        name.c_str(), sum.pass_bundles, sum.pass_list, sum.pass_cells, sum.pass_edges, sum.pass_hits,
                        sum.pass_sinks, sum.pass_fallback);
        }
        if (sum.lamp_entry_reuse) {
            std::printf("GEOMETRY_REUSE stage=%s lamp_entry=%lld\n", name.c_str(), sum.lamp_entry_reuse);
        }
        if (sum.region_tiles || sum.region_bounds || sum.region_covered || sum.region_reconstructed ||
            sum.region_fallback) {
            std::printf("REGION_RASTER stage=%s tiles=%lld bounds=%lld covered=%lld reconstructed=%lld fallback=%lld\n",
                        name.c_str(), sum.region_tiles, sum.region_bounds, sum.region_covered, sum.region_reconstructed,
                        sum.region_fallback);
        }
        if (sum.views && name == "builder") {
            std::printf("ENTRY_LAYERS stage=builder max_layers=%lld leaf_tests=%lld max_cell_bytes=%lld\n",
                        sum.max_layers, sum.leaf_tests, sum.entry_capacity);
        }
        if (sum.cell_pair.traces) {
            std::printf("LAYER_COUNTS stage=%s positions=%lld boxes=%lld hits=%lld\n", name.c_str(),
                        2 * sum.cell_pair.traces, sum.pair_boxes, sum.pair_hits);
        }
        if (sum.probes) {
            std::printf("HIT_HINTS stage=%s probes=%lld bounds=%lld winners=%lld restarts=%lld\n", name.c_str(),
                        sum.probes, sum.bounds, sum.winners, sum.restarts);
        }
        if (sum.views) {
            std::printf(
                "RASTER_COUNTS stage=%s views=%lld points=%lld triangles=%lld tested=%lld covered=%lld "
                "face_triangles=%lld face_tested=%lld face_covered=%lld merged_lines=%lld merged_answers=%lld\n",
                name.c_str(), sum.views, sum.points, sum.triangles, sum.tested, sum.covered, sum.face_triangles,
                sum.face_tested, sum.face_covered, sum.merged_lines, sum.merged_answers);
        }
        if (sum.rank_draws || sum.angular_draws || sum.grid_draws || sum.continuations || sum.slots ||
            sum.mass_probes) {
            std::printf("FIELD_DRAWS stage=%s rank=%lld angular=%lld grid=%lld continuations=%lld slots=%lld "
                        "mass_probes=%lld\n",
                        name.c_str(), sum.rank_draws, sum.angular_draws, sum.grid_draws, sum.continuations, sum.slots,
                        sum.mass_probes);
        }
    }
}  // namespace bolt
