// The builder's product of a scene's line-built cells with the walks on an NVIDIA GPU
// (frontend/triangles/optix/device_walks.hpp): the scene cut into cells of the line-built kind (kind=lines),
// assembled, and each cell's field part built from its walks made on the device (cells of equal content once,
// as the framework's cache does). It writes the product as read_scene field=DIR does (write_built_fields, the
// exits and losses; no blocks: they are the framework's, made with the neighbours' shares), for compare_field
// against the host's, and prints the time of each stage. cpu=1 builds every cell on the host as well, prints its
// time and where the two products first differ, and writes the host's product to DIR_host.
// Usage: build_field_gpu [--numerics=FILE] SCENE WIDTH HEIGHT [key=value ...]
// Keys (read_scene's, the same defaults): n, K, lp, ld, events, stream, batch, share, handon; field=DIR; cpu=0|1;
// materials=lambert: a proxy of the scene's geometry, every surface made a flat opaque Lambert one of its albedo
// (for the host and the device alike: the time of the walks over the scene's own triangles and cells).
#include <chrono>
#include <cstdint>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <nvtx3/nvToolsExt.h>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/optix/device_walks.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/unified/build_field.hpp"
#include "bolt/unified/field_files.hpp"

#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

namespace {

    using Clock = std::chrono::steady_clock;

    Real milliseconds_since(Clock::time_point t0) {
        return std::chrono::duration<Real, std::milli>(Clock::now() - t0).count();
    }

    // Where two products first differ (the exits, the losses, the lists of the hand-on and the beams), or "".
    std::string first_difference(const BuiltFieldPart& a, const BuiltFieldPart& b) {
        const auto same_colour = [](Colour x, Colour y) { return x.x == y.x && x.y == y.y && x.z == y.z; };
        if (a.exit_start != b.exit_start) {
            for (std::size_t e = 0; e + 1 < std::min(a.exit_start.size(), b.exit_start.size()); ++e) {
                if (a.exit_start[e + 1] - a.exit_start[e] != b.exit_start[e + 1] - b.exit_start[e]) {
                    return "the exits of in-entry " + std::to_string(e) + ": " +
                           std::to_string(a.exit_start[e + 1] - a.exit_start[e]) + " against " +
                           std::to_string(b.exit_start[e + 1] - b.exit_start[e]);
                }
            }
            return "the exits' starts";
        }
        for (std::size_t k = 0; k < a.exits.size(); ++k) {
            const BuiltExit& x = a.exits[k];
            const BuiltExit& y = b.exits[k];
            const std::string at = "exit " + std::to_string(k) + ": ";
            if (x.key != y.key) {
                return at + "key";
            }
            if (x.out != y.out || x.face != y.face) {
                return at + "out-entry " + std::to_string(x.out) + " against " + std::to_string(y.out);
            }
            if (x.st.x != y.st.x || x.st.y != y.st.y) {
                char text[160];
                std::snprintf(text, sizeof text, "st (%.9g %.9g) against (%.9g %.9g)", x.st.x, x.st.y, y.st.x, y.st.y);
                return at + text;
            }
            if (!same_colour(x.direction, y.direction)) {
                return at + "direction";
            }
            if (!same_colour(x.weight, y.weight) || x.start != y.start) {
                return at + "weight";
            }
            if (x.field_law != y.field_law) {
                return at + "field law";
            }
        }
        for (std::size_t e = 0; e < a.losses.absorbed.size(); ++e) {
            const std::string at = "in-entry " + std::to_string(e) + ": ";
            if (!same_colour(a.losses.absorbed[e], b.losses.absorbed[e])) {
                return at + "absorbed";
            }
            if (!same_colour(a.losses.cut[e], b.losses.cut[e])) {
                return at + "cut";
            }
            if (!same_colour(a.losses.lost[e], b.losses.lost[e])) {
                return at + "lost";
            }
            if (!same_colour(a.column_se[e], b.column_se[e])) {
                return at + "column error";
            }
        }
        if (a.rays != b.rays || a.answers != b.answers) {
            return "the lines or answers by in-entry";
        }
        if (a.hand_out != b.hand_out || a.hand_value != b.hand_value) {
            return "the hand-on lists";
        }
        if (a.in_spread != b.in_spread || a.beam_side != b.beam_side) {
            return "the spreads or beams";
        }
        return "";
    }

    int program_main(int argc, char** argv) {
        numerics_from_args(argc, argv);
        setup::Arguments taken;
        if (!setup::take_arguments(argc, argv,
                                   {"SCENE WIDTH HEIGHT [key=value ...]",
                                    3,
                                    {"n", "K", "lp", "ld", "events", "stream", "batch", "share", "handon", "field",
                                     "cpu", "materials", "device"}},
                                   &taken)) {
            return 2;
        }
        if (taken.positional.size() != 3) {
            std::fprintf(stderr, "usage: build_field_gpu [--numerics=FILE] SCENE WIDTH HEIGHT [key=value ...]\n");
            return 2;
        }
        const auto word = [&](const char* k, const char* fallback) {
            const auto it = taken.keys.find(k);
            return it == taken.keys.end() ? std::string(fallback) : it->second;
        };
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
        const std::string share_name = word("share", "needed"), handon = word("handon", "none");
        const bool cpu = integer("cpu", 0) != 0;
        // device=0: the host builder alone (any material), its time and its walks' work, for comparison.
        const bool device = integer("device", 1) != 0;
        // The hand-over's lattice and the empty space's table: read_scene's (hm=8, TABLE_S = 8).
        constexpr int HANDOVER_M = 8, TABLE_S = 8;

        nvtxRangePushA("setup: scene, cells, assembly");
        auto t0 = Clock::now();
        Scene loaded = load_scene(name, width, height);
        const std::string materials = word("materials", "scene");
        if (materials == "lambert") {
            // The proxy of the scene's geometry: every surface a Lambert one of its albedo, flat and opaque.
            for (Material& m : loaded.materials) {
                const Colour rho = m.rho, emitted = m.emitted;
                m = Material{};
                m.rho = rho;
                m.emitted = emitted;
            }
            for (Triangle& t : loaded.triangles) {
                t.normal = {};
            }
        } else if (materials != "scene") {
            std::fprintf(stderr, "build_field_gpu: materials= is scene or lambert\n");
            return 2;
        }
        const std::shared_ptr<const Scene> scene = std::make_shared<const Scene>(std::move(loaded));
        const long given_events = integer("events", 0);
        const int events = given_events > 0 ? static_cast<int>(given_events) : walk_cut(largest_albedo(*scene));
        KindChoice kind;
        kind.formula = false;
        kind.lattice.l_p = lp;
        kind.lattice.l_d = ld;
        UnifiedScene unified = unified_scene(scene, n, K, {}, kind);
        const AssembledScene assembled = assemble(unified.cells, HANDOVER_M, TABLE_S);
        const Real setup_ms = milliseconds_since(t0);
        nvtxRangePop();
        nvtxRangePushA("device start");
        const Real device_ms = device ? device_start() : 0.0;
        nvtxRangePop();
        std::printf("scene %s: %zu regions, %zu triangles; lp %d ld %d events %d stream %llu; setup %.1f ms, device "
                    "start %.1f ms\n",
                    name.c_str(), scene->regions.size(), scene->triangles.size(), lp, ld, events,
                    static_cast<unsigned long long>(stream), setup_ms, device_ms);

        FieldBuildCounts counts;
        counts.l_p = lp;
        counts.l_d = ld;
        counts.max_events = events;
        counts.stream = stream;
        counts.share = share_name == "rays"     ? ShareSetting::ALL_RAYS
                       : share_name == "needed" ? ShareSetting::NEEDED
                                                : ShareSetting::ALL_FIELD;
        counts.hand_on = handon == "bound" ? HandOn::BOUND : handon == "point" ? HandOn::POINT_READER : HandOn::NONE;

        // The cells, each content once (the framework's cache: FieldCache): `walked` the cells built, `same` the
        // cell each cell takes its product from.
        std::vector<std::size_t> walked;
        std::vector<std::size_t> same(unified.cells.size(), SIZE_MAX);
        {
            std::map<std::vector<std::uint64_t>, std::vector<std::pair<FieldKey, std::size_t>>> cache;
            for (std::size_t c = 0; c < scene->regions.size(); ++c) {
                const UnifiedCell& cell = unified.cells[c];
                const CellEntries& entries = assembled.cell_entries[c];
                if (!cell.rays.present() || entries.in_count() == 0) {
                    continue;
                }
                FieldKey key = field_key(cell, entries, counts);
                auto& bucket = cache[key.words];
                for (const auto& [other, first] : bucket) {
                    if (other == key) {
                        same[c] = first;
                        break;
                    }
                }
                if (same[c] == SIZE_MAX) {
                    same[c] = c;
                    walked.push_back(c);
                    bucket.emplace_back(std::move(key), c);
                }
            }
        }
        const long n_walked = static_cast<long>(walked.size());
        // The regions' arrays and the starting lines of every cell walked, the cells in parallel.
        std::vector<RegionArrays> regions(walked.size());
        std::vector<std::vector<std::vector<Line>>> lines(walked.size());
        nvtxRangePushA("start lines");
        t0 = Clock::now();
#pragma omp parallel for schedule(dynamic, 1)
        for (long i = 0; i < n_walked; ++i) {
            const std::size_t c = walked[static_cast<std::size_t>(i)];
            regions[static_cast<std::size_t>(i)] = unified.regions[c].arrays();
            lines[static_cast<std::size_t>(i)] = field_start_lines(unified.cells[c], assembled.cell_entries[c], counts);
        }
        const Real lines_ms = milliseconds_since(t0);
        nvtxRangePop();
        if (!device) {
            nvtxRangePushA("host builder");
            t0 = Clock::now();
            std::vector<long> answers;
            long exits = 0, events = 0, entries = 0;
            for (const std::size_t c : walked) {
                const BuiltFieldPart b = build_field_part(unified.cells[c], assembled.cell_entries[c], counts, false);
                for (const auto a : b.answers) {
                    answers.push_back(static_cast<long>(a));
                }
                exits += static_cast<long>(b.exits.size());
                events += static_cast<long>(b.total_events);
                entries += assembled.cell_entries[c].in_count();
            }
            const Real host_ms = milliseconds_since(t0);
            nvtxRangePop();
            std::sort(answers.begin(), answers.end());
            long total = 0;
            for (const long a : answers) {
                total += a;
            }
            const auto at = [&](double q) {
                return answers.empty() ? 0L
                                       : answers[static_cast<std::size_t>(q * static_cast<double>(answers.size() - 1))];
            };
            std::printf("host only: cells built %ld, in-entries %ld, exits %ld, events %ld; answers an in-entry: mean "
                        "%.2f, median %ld, p90 %ld, p99 %ld, max %ld, total %ld; start lines %.2f ms, host builder "
                        "%.2f ms\n",
                        n_walked, entries, exits, events,
                        answers.empty() ? 0.0 : static_cast<double>(total) / static_cast<double>(answers.size()),
                        at(0.5), at(0.9), at(0.99), at(1.0), total, lines_ms, host_ms);
            return 0;
        }
        for (std::size_t i = 0; i < walked.size(); ++i) {
            const std::string refusal = device_walk_refusal(regions[i]);
            if (!refusal.empty()) {
                std::fprintf(stderr, "build_field_gpu: the cell %s holds %s, which the device does not walk\n",
                             scene->regions[walked[i]].name.c_str(), refusal.c_str());
                return 3;
            }
        }
        // The walks of every cell in one launch.
        std::vector<DeviceWalkCell> jobs;
        for (std::size_t i = 0; i < walked.size(); ++i) {
            const std::size_t c = walked[i];
            jobs.push_back({&regions[i], &unified.cells[c].geometry, &assembled.cell_entries[c], &lines[i]});
        }
        DeviceWalkTimes times;
        t0 = Clock::now();
        nvtxRangePushA("device walks");
        const std::vector<FieldWalks> walks = device_walks(jobs, counts, &times);
        const Real walks_ms = milliseconds_since(t0);
        nvtxRangePop();
        // The products from the walks, cell after cell (each in parallel inside).
        std::vector<std::shared_ptr<const BuiltFieldPart>> built(unified.cells.size()),
            host_built(unified.cells.size());
        nvtxRangePushA("post");
        t0 = Clock::now();
        for (std::size_t i = 0; i < walked.size(); ++i) {
            const std::size_t c = walked[i];
            built[c] = std::make_shared<const BuiltFieldPart>(
                build_field_part(unified.cells[c], assembled.cell_entries[c], counts, false, walks[i]));
        }
        const Real post_ms = milliseconds_since(t0);
        nvtxRangePop();
        // The work of the threads: answers (segments) by in-entry, in the launch's order (cell after cell), and by
        // warp the share of its threads' time that is work (mean over its threads / the longest of them).
        {
            const DeviceFacts f = device_facts();
            std::vector<long> answers;
            for (const FieldWalks& w : walks) {
                answers.insert(answers.end(), w.answers.begin(), w.answers.end());
            }
            std::vector<long> sorted = answers;
            std::sort(sorted.begin(), sorted.end());
            const auto at = [&](double q) {
                return sorted.empty() ? 0L
                                      : sorted[static_cast<std::size_t>(q * static_cast<double>(sorted.size() - 1))];
            };
            long total = 0;
            for (const long a : answers) {
                total += a;
            }
            Real efficiency = 0.0;
            long warps = 0;
            for (std::size_t w0 = 0; w0 < answers.size(); w0 += static_cast<std::size_t>(f.warp)) {
                const std::size_t w1 = std::min(answers.size(), w0 + static_cast<std::size_t>(f.warp));
                long most = 0, sum = 0;
                for (std::size_t i = w0; i < w1; ++i) {
                    most = std::max(most, answers[i]);
                    sum += answers[i];
                }
                if (most > 0) {
                    efficiency += static_cast<Real>(sum) / static_cast<Real>(most * static_cast<long>(f.warp));
                }
                ++warps;
            }
            const long resident = static_cast<long>(f.blocks_per_sm) * f.block * f.sms;
            std::printf("device: %d SMs, an SM at most %d threads and %d registers, warp %d; kernel: block %d, %d "
                        "registers and %ld bytes of local memory a thread, %d blocks an SM at once (%ld threads, "
                        "occupancy %.0f%%)\n",
                        f.sms, f.threads_per_sm, f.registers_per_sm, f.warp, f.block, f.registers_per_thread,
                        f.local_bytes_per_thread, f.blocks_per_sm, resident,
                        100.0 * static_cast<double>(f.blocks_per_sm * f.block) / f.threads_per_sm);
            std::printf("threads: %zu (blocks %zu, warps %ld, rounds of resident blocks %.1f); answers an in-entry: "
                        "mean %.2f, median %ld, p90 %ld, p99 %ld, max %ld; warp efficiency %.1f%%\n",
                        answers.size(), (answers.size() + static_cast<std::size_t>(f.block) - 1) / f.block, warps,
                        static_cast<double>(answers.size()) / static_cast<double>(std::max(1L, resident)),
                        answers.empty() ? 0.0 : static_cast<double>(total) / static_cast<double>(answers.size()),
                        at(0.5), at(0.9), at(0.99), at(1.0), warps ? 100.0 * efficiency / warps : 0.0);
        }
        Real cpu_ms = 0.0;
        long differ = 0, lines_total = 0, entries_total = 0;
        if (cpu) {
            nvtxRangePushA("host builder");
            t0 = Clock::now();
            for (const std::size_t c : walked) {
                host_built[c] = std::make_shared<const BuiltFieldPart>(
                    build_field_part(unified.cells[c], assembled.cell_entries[c], counts, false));
            }
            cpu_ms = milliseconds_since(t0);
            nvtxRangePop();
            for (const std::size_t c : walked) {
                const std::string where = first_difference(*host_built[c], *built[c]);
                if (!where.empty()) {
                    ++differ;
                    std::printf("cell %s differs from the host's first at %s\n", scene->regions[c].name.c_str(),
                                where.c_str());
                }
            }
        }
        for (std::size_t c = 0; c < same.size(); ++c) {
            if (same[c] != SIZE_MAX) {
                built[c] = built[same[c]];
                host_built[c] = host_built[same[c]];
            }
        }
        for (std::size_t i = 0; i < walked.size(); ++i) {
            lines_total += static_cast<long>(walks[i].exits_after.size());
            entries_total += assembled.cell_entries[walked[i]].in_count();
        }
        const long walked_cells = n_walked;
        std::printf("cells built %ld, in-entries %ld, lines %ld, exits %ld; tiers of walks %d, in-entries walked again "
                    "%ld; device memory %.1f MB\n",
                    walked_cells, entries_total, lines_total, times.exits, times.tiers, times.walked_again,
                    static_cast<double>(times.device_bytes) / 1048576.0);
        std::printf("time (ms): start lines %.2f | device walks %.2f (prepare %.2f, device %.2f [allocate %.2f, upload "
                    "%.2f, kernel "
                    "%.2f, download %.2f], unpack %.2f) | post %.2f | total %.2f\n",
                    lines_ms, walks_ms, times.prepare, times.device, times.allocate, times.upload, times.walk,
                    times.download, times.unpack, post_ms, lines_ms + walks_ms + post_ms);
        if (cpu) {
            std::printf("host builder %.2f ms; cells whose product differs from the host's: %ld of %ld\n", cpu_ms,
                        differ, walked_cells);
        }
        const std::string dir = word("field", "");
        if (!dir.empty()) {
            FieldFilesHeader header;
            header.scene = name;
            header.kind = "lines";
            header.share = share_name;
            header.hand_on = handon;
            header.counts = counts;
            for (std::size_t c = 0; c < assembled.cell_entries.size(); ++c) {
                header.names.push_back(c < scene->regions.size() ? scene->regions[c].name : std::string("empty space"));
                header.in_counts.push_back(assembled.cell_entries[c].in_count());
                header.out_counts.push_back(assembled.cell_entries[c].out_count());
            }
            write_built_fields(dir, header, {}, built);
            std::printf("the builder's product: %s/field.json\n", dir.c_str());
            if (cpu) {
                write_built_fields(dir + "_host", header, {}, host_built);
                std::printf("the host's product: %s_host/field.json\n", dir.c_str());
            }
        }
        return 0;
    }

}  // namespace

int main(int argc, char** argv) {
    return setup::run_program(program_main, argc, argv);
}
