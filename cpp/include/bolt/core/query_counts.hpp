// Execution counts for a single instrumented command. Workers write independent slots;
// the command takes a snapshot only between parallel regions (implementation, cost by class).
#pragma once

#include <cstddef>
#include <deque>
#include <mutex>


namespace bolt {

    struct QueryWork {
        long long traces = 0, empty = 0, nodes = 0, tests = 0;
    };

    struct alignas(64) QueryCounts {
        QueryWork cell_nearest, cell_all, cell_pair, cell_analytic, first_face, region, entry_plane;
        long long pair_boxes = 0, pair_hits = 0, max_layers = 0;
        long long rank_draws = 0, angular_draws = 0, grid_draws = 0, continuations = 0, slots = 0, mass_probes = 0;
        long long views = 0, points = 0, triangles = 0, tested = 0, covered = 0;
        long long face_triangles = 0, face_tested = 0, face_covered = 0;
        long long merged_lines = 0, merged_answers = 0;
        long long probes = 0, bounds = 0, winners = 0, restarts = 0;
        long long lamp_entry_reuse = 0;
        // The read's lines that leave a cell into the empty space through the channels (Channels::exposed_hit):
        // bundles looked up, list records visited, regions tested, polygon edges tested, regions entered, lines
        // that enter none, and requests for the live search.
        long long pass_bundles = 0, pass_list = 0, pass_cells = 0, pass_edges = 0, pass_hits = 0, pass_sinks = 0,
                  pass_fallback = 0;
        long long region_tiles = 0, region_bounds = 0, region_covered = 0, region_reconstructed = 0,
                  region_fallback = 0;
        long long leaf_tests = 0, entry_capacity = 0;
        long long direction_views = 0, direction_points = 0, direction_planes = 0, direction_boxes = 0,
                  direction_tests = 0, direction_used = 0;
    };

    class QueryLedger {
    public:
        explicit QueryLedger(bool enabled);
        ~QueryLedger();
        QueryLedger(const QueryLedger&) = delete;
        QueryLedger& operator=(const QueryLedger&) = delete;
        void report(const char* stage);
        QueryCounts* slot();
        static inline QueryLedger* active = nullptr;

    private:
        std::mutex mutex_;
        std::deque<QueryCounts> counts_;
        std::size_t generation_ = 0;
    };

    inline void report_queries(const char* stage) {
        if (QueryLedger::active) {
            QueryLedger::active->report(stage);
        }
    }

    inline QueryCounts* query_counts() {
        return QueryLedger::active ? QueryLedger::active->slot() : nullptr;
    }
}  // namespace bolt
