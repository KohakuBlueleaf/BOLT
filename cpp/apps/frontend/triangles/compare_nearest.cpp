// The device walks' nearest-hit query over a scene's line-built cells answered by the CUDA search of the cells' trees
// and by OptiX's traversal (nearest_compare.hpp): the cells as build_field_gpu makes them (each content once), the
// queries made from their start lines, the agreement of the two answers and their queries a millisecond. Usage:
// compare_nearest [--numerics=FILE] SCENE WIDTH HEIGHT [key=value ...] Keys (build_field_gpu's, the same defaults): n,
// K, lp, ld, events, stream, batch; repeat=N: the two searches timed N times.
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/optix/device_walks.hpp"
#include "bolt/frontend/triangles/optix/nearest_compare.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/unified/build_field.hpp"

#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

namespace {

    int program_main(int argc, char** argv) {
        numerics_from_args(argc, argv);
        setup::Arguments taken;
        if (!setup::take_arguments(argc, argv,
                                   {"SCENE WIDTH HEIGHT [key=value ...]",
                                    3,
                                    {"n", "K", "lp", "ld", "events", "stream", "batch", "repeat"}},
                                   &taken)) {
            return 2;
        }
        if (taken.positional.size() != 3) {
            std::fprintf(stderr, "usage: compare_nearest [--numerics=FILE] SCENE WIDTH HEIGHT [key=value ...]\n");
            return 2;
        }
        const auto integer = [&](const char* k, long fallback) {
            const auto it = taken.keys.find(k);
            return it == taken.keys.end() ? fallback : std::stol(it->second);
        };
        const std::string name = taken.positional[0];
        const int width = std::stoi(taken.positional[1]), height = std::stoi(taken.positional[2]);
        const FieldBuildCounts defaults{};
        const int n = static_cast<int>(integer("n", 8)), K = static_cast<int>(integer("K", 4));
        const int lp = static_cast<int>(integer("lp", defaults.l_p)),
                  ld = static_cast<int>(integer("ld", defaults.l_d));
        const std::uint64_t stream = static_cast<std::uint64_t>(integer("stream", 11) + 7919 * integer("batch", 0));
        const int repeat = static_cast<int>(integer("repeat", 1));
        constexpr int HANDOVER_M = 8, TABLE_S = 8;

        const std::shared_ptr<const Scene> scene = std::make_shared<const Scene>(load_scene(name, width, height));
        const long given_events = integer("events", 0);
        const int events = given_events > 0 ? static_cast<int>(given_events) : walk_cut(largest_albedo(*scene));
        KindChoice kind;
        kind.formula = false;
        kind.lattice.l_p = lp;
        kind.lattice.l_d = ld;
        UnifiedScene unified = unified_scene(scene, n, K, {}, kind);
        const AssembledScene assembled = assemble(unified.cells, HANDOVER_M, TABLE_S);
        device_start();
        std::printf("scene %s: %zu regions, %zu triangles; lp %d ld %d events %d\n", name.c_str(),
                    scene->regions.size(), scene->triangles.size(), lp, ld, events);

        FieldBuildCounts counts;
        counts.l_p = lp;
        counts.l_d = ld;
        counts.max_events = events;
        counts.stream = stream;
        // The cells, each content once (build_field_gpu's choice).
        std::vector<std::size_t> walked;
        {
            std::map<std::vector<std::uint64_t>, std::vector<FieldKey>> cache;
            for (std::size_t c = 0; c < scene->regions.size(); ++c) {
                const UnifiedCell& cell = unified.cells[c];
                const CellEntries& entries = assembled.cell_entries[c];
                if (!cell.rays.present() || entries.in_count() == 0) {
                    continue;
                }
                FieldKey key = field_key(cell, entries, counts);
                auto& bucket = cache[key.words];
                bool seen = false;
                for (const FieldKey& other : bucket) {
                    seen = seen || other == key;
                }
                if (!seen) {
                    walked.push_back(c);
                    bucket.push_back(std::move(key));
                }
            }
        }
        const long n_walked = static_cast<long>(walked.size());
        std::vector<RegionArrays> regions(walked.size());
        std::vector<std::vector<std::vector<Line>>> lines(walked.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (long i = 0; i < n_walked; ++i) {
            const std::size_t c = walked[static_cast<std::size_t>(i)];
            regions[static_cast<std::size_t>(i)] = unified.regions[c].arrays();
            lines[static_cast<std::size_t>(i)] = field_start_lines(unified.cells[c], assembled.cell_entries[c], counts);
        }
        std::vector<DeviceWalkCell> jobs;
        for (std::size_t i = 0; i < walked.size(); ++i) {
            const std::string refusal = device_walk_refusal(regions[i]);
            if (!refusal.empty()) {
                std::fprintf(stderr, "compare_nearest: the cell %s holds %s, which the device does not walk\n",
                             scene->regions[walked[i]].name.c_str(), refusal.c_str());
                return 3;
            }
            const std::size_t c = walked[i];
            jobs.push_back({&regions[i], &unified.cells[c].geometry, &assembled.cell_entries[c], &lines[i]});
        }
        print_nearest_comparison(jobs, counts, repeat);
        return 0;
    }

}  // namespace

int main(int argc, char** argv) {
    return setup::run_program(program_main, argc, argv);
}
