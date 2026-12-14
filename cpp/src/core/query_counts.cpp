#include "bolt/core/query_counts.hpp"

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
        emit("cell_analytic", &QueryCounts::cell_analytic);
        emit("first_face", &QueryCounts::first_face);
        emit("region", &QueryCounts::region);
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
            slot = {};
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
