// The whole chain on a hand-written arrangement (handmade/arrangements.hpp): assemble the
// unified cells, make the operators (prepare_operators), the lamp side (lines of the
// sources to their first meeting of a surface) and the solve, then read the picture for
// every e of a list, and beside them the rays-only truth's picture by carry_render with
// the same camera, held against it by blocks. d_pos and d_dir are made after the solve
// (make_differences) and the rule of section 7 uses them.
// Usage: render_unified [--numerics=FILE] ARRANGEMENT WIDTH HEIGHT [e[,e...] [g [samples]]]
//        [key=value ...]
// e: the boundary between field and rays, a list (default 0.02; 0: path tracing through
// the cells; inf: the bare field); g: the lattice of lines g x g at a camera event; samples: a pixel's
// samples of the read. Keys (every count is an argument; those not given take the value
// printed in the first line of the output): gd (lattice of points a source), truth
// (samples of the rays-only truth), n, K (the cells' bins), hm, q, s (the assembly's
// lattices), lp, ld, bev, bkey (the builder's counts: positions, directions, cut, key),
// lamp, lside, lkey (the lamp side: lines, direction side, key), rounds (the solve's
// most rounds), events, steps (the walks' cuts), tag (a name added to the files). Writes
// out/NAME_unified[_TAG]_e<e>_g<g>_<samples>.{npy,ppm,numerics} and ..._error.npy, and
// out/NAME_unified[_TAG]_truth_<truth>.* (linear, height x width x 3).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/walk.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/backend/frame/cost.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/backend/read/reader.hpp"

using namespace bolt;

namespace {

    Real seconds_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    }

    std::string number(Real x) {
        char buffer[32];
        std::snprintf(buffer, sizeof buffer, "%g", x);
        return buffer;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::vector<std::string> positional;
    std::map<std::string, std::string> keys;
    for (int k = 1; k < argc; ++k) {
        const char* eq = std::strchr(argv[k], '=');
        if (eq) {
            keys[std::string(argv[k], static_cast<std::size_t>(eq - argv[k]))] = eq + 1;
        } else {
            positional.push_back(argv[k]);
        }
    }
    if (positional.size() < 3 || positional.size() > 6) {
        std::fprintf(stderr,
                     "usage: %s ARRANGEMENT WIDTH HEIGHT [e[,e...] [g [samples]]] "
                     "[key=value ...]\n",
                     argv[0]);
        return 2;
    }
    const std::string name = positional[0];
    const int width = std::atoi(positional[1].c_str());
    const int height = std::atoi(positional[2].c_str());
    std::vector<Real> es;
    {
        const std::string list = positional.size() > 3 ? positional[3] : "0.02";
        std::size_t from = 0;
        while (from <= list.size()) {
            const std::size_t to = list.find(',', from);
            const std::string item =
                list.substr(from, to == std::string::npos ? std::string::npos : to - from);
            es.push_back(static_cast<Real>(std::atof(item.c_str())));
            if (to == std::string::npos) {
                break;
            }
            from = to + 1;
        }
    }
    const int g = positional.size() > 4 ? std::atoi(positional[4].c_str()) : 4;
    const int samples = positional.size() > 5 ? std::atoi(positional[5].c_str()) : 16;
    const auto key = [&](const char* k, int fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atoi(it->second.c_str());
    };
    const std::string tag = keys.count("tag") ? "_" + keys["tag"] : "";
    const int gd = key("gd", g), truth_samples = key("truth", 4 * samples);
    ArrangementCounts counts;
    counts.n = key("n", 6);
    counts.K = key("K", 4);
    counts.passage = {key("lp", 3), key("ld", 6), key("bev", 4),
                      static_cast<std::uint64_t>(key("bkey", 1))};
    const int hm = key("hm", 8), q = key("q", 4), s = key("s", 8);
    const int events = key("events", 128), steps = key("steps", 512);
    LampCounts lamp;
    lamp.lines = key("lamp", 2000000);
    lamp.direction_side = key("lside", 16);
    lamp.max_events = 64;
    lamp.max_steps = 4096;
    lamp.stream = static_cast<std::uint64_t>(key("lkey", 5));
    SolveOptions solve_options;
    solve_options.max_rounds = key("rounds", 400);
    std::string e_list;
    for (const Real e : es) {
        e_list += (e_list.empty() ? "" : ", ") + number(e);
    }
    std::printf("counts: e %s, g %d, gd %d, samples %d, truth samples %d, n %d, K %d, assembly "
                "m %d q %d s %d, builder l_p %d l_d %d (cut %d, key %d), lamp %ld lines "
                "(direction side %d, key %d), solve at most %d rounds, cuts %d events %d "
                "steps\n",
                e_list.c_str(), g, gd, samples, truth_samples, counts.n, counts.K, hm, q, s,
                counts.passage.l_p, counts.passage.l_d, counts.passage.max_events,
                key("bkey", 1), lamp.lines, lamp.direction_side, key("lkey", 5),
                solve_options.max_rounds, events, steps);

    // The whole back end up to the solved field in one call: assemble, bind (prepare
    // the operators, the table's ray parts), the carrier, the lamp end, the loop, the
    // differences.
    FrameCounts frame_counts;
    frame_counts.handover_m = hm;
    frame_counts.table_q = q;
    frame_counts.table_s = s;
    frame_counts.builder = counts.passage;
    frame_counts.solve = solve_options;
    Arrangement arrangement = make_arrangement(name, width, height, counts);
    const CarryCamera camera = arrangement.camera;
    std::vector<UnifiedCell> arranged;
    for (HandmadeCell& h : arrangement.cells) {
        arranged.push_back(std::move(h.cell));
    }
    FrameResult frame = run_frame(std::move(arranged), frame_counts, standard_stages(lamp));
    const AssembledScene& scene = frame.scene();
    const Carrier& carrier = frame.carrier();
    FieldSolution& solution = frame.solution();
    std::printf("frame: %zu cells, %d entries, %.1f s; solve %d rounds, last change %.1e\n",
                frame.cells().size(), scene.numbering.entry_count, frame.seconds,
                solution.rounds, solution.last_change);

    WalkOptions walk;
    walk.max_events = events;
    walk.max_steps = steps;
    walk.stream = 7;
    auto t0 = std::chrono::steady_clock::now();
    const std::vector<std::size_t> shape{static_cast<std::size_t>(height),
                                         static_cast<std::size_t>(width), 3};
    std::vector<Real> truth_mean, truth_error;
    if (keys.count("truthfile")) {
        // A truth made elsewhere (NAME.npy and NAME_error.npy of the same size).
        truth_mean = read_npy_f8(keys["truthfile"] + ".npy");
        truth_error = read_npy_f8(keys["truthfile"] + "_error.npy");
        std::printf("truth: %s\n", keys["truthfile"].c_str());
    } else {
        const CarryPicture t = carry_render(carrier, camera, truth_samples, walk);
        truth_mean = t.mean;
        truth_error = t.error;
        std::printf("truth (the rays-only walk) %d spp: %.1f s\n", truth_samples,
                    seconds_since(t0));
        const std::string truth_base = std::string(BOLT_OUT_DIR) + "/" + name +
                                       "_unified" + tag + "_truth_" +
                                       std::to_string(truth_samples);
        write_picture(truth_base, width, height, truth_mean);
        write_npy(truth_base + "_error.npy", truth_error, shape);
    }

    ReadInputs inputs;
    inputs.scene = &scene;
    inputs.solution = &solution;
    for (const Real e : es) {
        ReadOptions options;
        options.e = e;
        options.g = g;
        options.g_direct = gd;
        options.max_events = events;
        options.max_steps = steps;
        options.stream = 11;
        t0 = std::chrono::steady_clock::now();
        const Reader reader(carrier, inputs, options);
        const ReadPicture picture = read_render(reader, camera, samples);
        const ReadStats& r = picture.stats;
        if (e == es.front()) {
            // The cost of the run by stage, the read's row beside (the first e).
            ReadCost cost;
            cost.stats = picture.stats;
            cost.primary_lines = static_cast<long>(width) * height * samples;
            cost.seconds = seconds_since(t0);
            print_cost_table(stdout, frame, &cost);
        }
        std::printf("read e = %s, %dx%d, %d spp: %.1f s; camera events %ld, lattice lines "
                    "%ld, line events %ld, answers %ld (+ %ld for the reader's own light), "
                    "reads %ld (refused %ld = %.1f %% of the candidates, no entry %ld), ray-only answers "
                    "%ld (%.1f %% of the answers), table reads %ld, connections "
                    "%ld (blocked %ld)\n",
                    number(e).c_str(), width, height, samples, seconds_since(t0),
                    r.camera_events, r.lattice_lines, r.reader_events, r.steps,
                    r.bare_steps, r.reads, r.refused,
                    100.0 * r.refused / std::max<long>(1, r.reads + r.refused), r.unreadable,
                    r.tail_steps, 100.0 * r.tail_steps / std::max<long>(1, r.steps), r.table_reads,
                    r.connections, r.blocked);
        const std::string base = std::string(BOLT_OUT_DIR) + "/" + name + "_unified" +
                                 tag + "_e" + number(e) + "_g" + std::to_string(g) + "_" +
                                 std::to_string(samples);
        write_picture(base, width, height, picture.mean);
        write_npy(base + "_error.npy", picture.error, shape);
        if (r.refused > 0) {
            // The refusals by the cell of the entry (cell index: direction term alone /
            // position term), the largest few.
            std::vector<std::pair<long, std::size_t>> order;
            for (std::size_t k = 0; k < frame.cells().size(); ++k) {
                const long d = k < r.refused_dir.size() ? r.refused_dir[k] : 0;
                const long ps = k < r.refused_pos.size() ? r.refused_pos[k] : 0;
                order.push_back({d + ps, k});
            }
            std::sort(order.rbegin(), order.rend());
            std::printf("  refused by the cell of the entry (cell: by D_dir alone / by D_pos):");
            for (std::size_t k = 0; k < std::min<std::size_t>(order.size(), 6); ++k) {
                const std::size_t c = order[k].second;
                std::printf(" %zu: %ld / %ld;", c,
                            c < r.refused_dir.size() ? r.refused_dir[c] : 0,
                            c < r.refused_pos.size() ? r.refused_pos[c] : 0);
            }
            std::printf("\n");
        }
        const PictureComparison c = compare_pictures(
            {width, height, picture.mean, picture.error},
            {width, height, truth_mean, truth_error}, 8);
        std::printf("  against the truth: mean deviation %+.3e (%+.2f standard errors; the "
                    "standard error is %.3f %% of the mean; %+.3f %% of the mean %.5f); blocks of 8 x 8 beyond 3 standard errors: "
                    "%d of %d (%.2f %%; noise gives 0.27 %%), worst %.2f -> %s\n",
                    c.deviation, c.z, 100.0 * c.se / c.truth_mean, 100.0 * c.relative,
                    c.truth_mean, c.beyond3,
                    c.blocks, 100.0 * c.beyond3 / c.blocks, c.worst, base.c_str());
    }
    return 0;
}
