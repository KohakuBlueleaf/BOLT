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
        QueryWork cell_nearest, cell_all, cell_analytic, first_face, region;
        long long rank_draws = 0, angular_draws = 0, grid_draws = 0, continuations = 0, slots = 0, mass_probes = 0;
        long long views = 0, points = 0, triangles = 0, tested = 0, covered = 0;
        long long face_triangles = 0, face_tested = 0, face_covered = 0;
        long long merged_lines = 0, merged_answers = 0;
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
