// The whole chain on an arrangement under the empty space's sources: assemble and bind
// the cells (bind), the lamp side, the solve, the differences, the read at e = 0, at
// the
// default e and at e = infinity, each against the rays-only truth (the same cells
// followed by lines only), picture by picture and by blocks with standard errors.
// Usage: render_sources LAYOUT SOURCES WIDTH HEIGHT [key=value ...]
// LAYOUT floor | screen | corner; SOURCES point | spot | directional | constant | map
//   | sky | all (checks/frontend/empty/empty_scenes.hpp).
// Keys (every count is an argument; those not given take the value printed in the first
// line): e (the default e, 0.02), g, gd (the read's lattices), samples, truth (samples
// of
// the rays-only picture), lines, d (the lamp side's lines and direction side), n, K,
// hm,
// q, s, albedo (the screen's), events, steps. Writes
// out/NAME_{truth,e0,edefault,einf}.{npy,
// ppm,numerics} and their _error.npy, NAME = LAYOUT_SOURCES.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/walk.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/solve/differences.hpp"
#include "bolt/backend/solve/solve.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/io/npy.hpp"
#include "frontend/empty/empty_scenes.hpp"

using namespace bolt;
using namespace empty_check;

namespace {

    Real seconds_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count(
                );
    }

    std::string number(Real x) {
        char buffer[32];
        std::snprintf(buffer, sizeof buffer, "%g", x);
        return buffer;
    }

    Real sum3(Colour c) {
        return c.x + c.y + c.z;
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
    if (positional.size() != 4) {
        std::fprintf(stderr, "usage: %s LAYOUT SOURCES WIDTH HEIGHT [key=value ...]\n",
                argv[0]);
        return 2;
    }
    const std::string layout = positional[0], sources = positional[1];
    const int width = std::atoi(positional[2].c_str()), height = std::atoi(
            positional[3].c_str());
    const auto key = [&](const char* k, int fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atoi(it->second.c_str());
    };
    const auto real_key = [&](const char* k, Real fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : static_cast<Real>(std::atof(
                it->second.c_str()));
    };
    const Real e_default = real_key("e", 0.02), albedo = real_key("albedo", 0.5);
    const int g = key("g", 4), gd = key("gd", 4), samples = key("samples", 16),
              truth_samples = key("truth", 64), events = key("events", 128),
              steps = key("steps", 1024), lines = key("lines", 400000), d = key("d", 8);
    ArrangementCounts counts;
    counts.n = key("n", 6);
    counts.K = key("K", 4);
    counts.passage = {3, 3, 64, 1};
    counts.handover_m = key("hm", 4);
    counts.table_q = key("q", 4);
    counts.table_s = key("s", 8);
    std::printf("counts: e %s, g %d, gd %d, samples %d, truth %d, lamp lines %d "
                "(d %d), n %d, K %d, "
                "assembly m %d q %d s %d, cuts %d events %d steps, screen albedo %s\n",
                number(e_default).c_str(), g, gd, samples, truth_samples, lines, d,
                        counts.n, counts.K,
                counts.handover_m, counts.table_q, counts.table_s, events, steps,
                number(albedo).c_str());

    auto t0 = std::chrono::steady_clock::now();
    BoundArrangement b = bind(make_layout(layout, make_sources(sources), width, height,
            counts, albedo),
                              counts);
    std::printf("bound %zu cells: %d entries, %ld built, %ld expressed, %.1f s\n",
            b.cells.size(),
                b.scene.numbering.entry_count, b.operators.builds,
                        b.operators.expressed,
                seconds_since(t0));
    const Carrier carrier(b.pointers());

    WalkOptions walk;
    walk.max_events = events;
    walk.max_steps = steps;
    walk.stream = 7;
    t0 = std::chrono::steady_clock::now();
    const CarryPicture truth = carry_render(carrier, b.camera, truth_samples, walk);
    std::printf("truth (the rays-only walk) %d spp: %.1f s\n", truth_samples,
            seconds_since(t0));

    LampCounts lc;
    lc.lines = lines;
    lc.direction_side = d;
    lc.max_events = events;
    lc.max_steps = steps;
    lc.stream = 1;
    t0 = std::chrono::steady_clock::now();
    const LampSide lamp = lamp_side(carrier, b.scene, lc);
    const LampLedger& L = lamp.ledger;
    std::printf("lamp side: %ld lines, emitted %.4e: sink %.3f absorbed %.3f cut %.3f "
            "lost %.3f S %.3f "
                "laid %.3f (closes to %+.1e), %.1f s\n",
                L.lines, sum3(L.emitted), sum3(L.sink) / sum3(L.emitted), sum3(
                        L.absorbed) / sum3(L.emitted),
                sum3(L.cut) / sum3(L.emitted), sum3(L.lost) / sum3(L.emitted),
                sum3(L.s_power()) / sum3(L.emitted), sum3(L.laid_in) / sum3(L.emitted),
                sum3(L.out() - L.emitted) / sum3(L.emitted), seconds_since(t0));
    t0 = std::chrono::steady_clock::now();
    SolveOptions so;
    so.max_rounds = 400;
    FieldSolution solution = solve(b.cells, b.operators, b.scene, lamp.S, lamp.laid_in,
            so);
    DifferenceReport report;
    make_differences(b.scene, b.operators, solution, &report);
    const FieldLedger& F = solution.ledger;
    std::printf("solve: %d rounds, coarse block %d, residual %+.2e of the put in %.4e; "
            "sink %.3f absorbed "
                "or taken %.3f; differences: %ld entries overfilled (%ld beyond "
                "noise), %ld unreadable, "
                "%.1f s\n",
                solution.rounds, solution.coarse_block, sum3(F.residual) / sum3(F.S
                        + F.laid_in),
                sum3(F.S + F.laid_in), sum3(F.sink) / sum3(F.S + F.laid_in),
                sum3(F.absorbed + F.taken) / sum3(F.S + F.laid_in), report.overfilled,
                        report.beyond_noise,
                report.unreadable, seconds_since(t0));

    ReadInputs inputs;
    inputs.scene = &b.scene;
    inputs.solution = &solution;
    const std::string name = layout + "_" + sources;
    const std::vector<std::size_t> shape{static_cast<std::size_t>(height),
            static_cast<std::size_t>(width), 3};
    const std::string truth_base = std::string(BOLT_OUT_DIR) + "/" + name + "_truth";
    write_picture(truth_base, width, height, truth.mean);
    write_npy(truth_base + "_error.npy", truth.error, shape);

    std::printf("%-10s %7s %9s %9s %8s %18s %8s %10s %9s %9s\n", "read", "time s",
            "dev", "dev/mean",
                "z (se)", "blocks > 3 se", "worst", "reads", "refused", "lines");
    const Real INF = std::numeric_limits<Real>::infinity();
    const std::pair<std::string, Real> reads[] = {{"e0", 0.0},
                                                  {"edefault", e_default},
                                                  {"einf", INF}};
    for (const auto& [tag, e] : reads) {
        ReadOptions options;
        options.e = e;
        options.g = g;
        options.g_direct = gd;
        options.max_events = events;
        options.max_steps = steps;
        options.stream = 11;
        t0 = std::chrono::steady_clock::now();
        const Reader reader(carrier, inputs, options);
        const ReadPicture picture = read_render(reader, b.camera, samples);
        const Real t = seconds_since(t0);
        const PictureComparison c = compare_pictures({width, height, picture.mean,
                picture.error},
                                                     {width, height, truth.mean,
                                                             truth.error}, 8);
        std::printf("%-10s %7.1f %+9.2e %+8.3f%% %+8.2f %8d of %-6d %8.2f %10ld %9ld "
                "%9ld\n",
                    (tag + (tag == "edefault" ? "=" + number(e) : std::string())).c_str(
                            ), t, c.deviation,
                    100.0 * c.relative, c.z, c.beyond3, c.blocks, c.worst,
                            picture.stats.reads,
                    picture.stats.refused, picture.stats.lattice_lines);
        const std::string base = std::string(BOLT_OUT_DIR) + "/" + name + "_" + tag;
        write_picture(base, width, height, picture.mean);
        write_npy(base + "_error.npy", picture.error, shape);
    }
    std::printf("pictures under %s/%s_*\n", BOLT_OUT_DIR, name.c_str());
    return 0;
}
