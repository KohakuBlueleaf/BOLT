// The whole chain on a hand-written arrangement (handmade/arrangements.hpp): assemble the
// unified cells, make the operators, the lamp side and the solve (not on main yet: the
// program stops after the assembly when e is not 0), read, write the picture and its
// standard error; and beside it the rays-only truth's picture by carry_render with the
// same camera, held against it by blocks.
// Usage: render_unified [--numerics=FILE] ARRANGEMENT WIDTH HEIGHT [e [g [samples]]]
//        [key=value ...]
// e: the boundary between field and rays (0: path tracing through the cells; inf: the
// bare field); g: the lattice of lines g x g at a camera event; samples: a pixel's samples
// of the read. Keys (every count is an argument; those not given take the value printed
// in the first line of the output): gd (lattice of points a source), truth (samples of
// the rays-only truth), n, K (the cells' bins), hm, q, s (the assembly's lattices),
// events, steps (the walks' cuts). Writes out/NAME_unified_e<e>_g<g>_<samples>.{npy,ppm,
// numerics} and ..._error.npy, and out/NAME_unified_truth_<truth>.* (linear, height x
// width x 3).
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
#include "bolt/backend/solve/operators.hpp"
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
                     "usage: %s ARRANGEMENT WIDTH HEIGHT [e [g [samples]]] [key=value ...]\n",
                     argv[0]);
        return 2;
    }
    const std::string name = positional[0];
    const int width = std::atoi(positional[1].c_str());
    const int height = std::atoi(positional[2].c_str());
    const Real e = positional.size() > 3 ? static_cast<Real>(std::atof(positional[3].c_str()))
                                         : Real(0.0);
    const int g = positional.size() > 4 ? std::atoi(positional[4].c_str()) : 4;
    const int samples = positional.size() > 5 ? std::atoi(positional[5].c_str()) : 16;
    const auto key = [&](const char* k, int fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atoi(it->second.c_str());
    };
    const int gd = key("gd", g), truth_samples = key("truth", 4 * samples);
    ArrangementCounts counts;
    counts.n = key("n", 6);
    counts.K = key("K", 4);
    counts.passage = {2, 2, 4, 1};
    const int hm = key("hm", 8), q = key("q", 4), s = key("s", 8);
    const int events = key("events", 128), steps = key("steps", 512);
    std::printf("counts: e %s, g %d, gd %d, samples %d, truth samples %d, n %d, K %d, "
                "assembly m %d q %d s %d, cuts %d events %d steps\n",
                number(e).c_str(), g, gd, samples, truth_samples, counts.n, counts.K, hm,
                q, s, events, steps);

    const Arrangement arrangement = make_arrangement(name, width, height, counts);
    std::vector<UnifiedCell> cells;
    for (const HandmadeCell& h : arrangement.cells) {
        cells.push_back(h.cell);
    }
    auto t0 = std::chrono::steady_clock::now();
    AssembledScene scene = assemble(cells, hm, q, s);
    std::printf("assembled %zu cells: %d entries, %.1f s\n", cells.size(),
                scene.numbering.entry_count, seconds_since(t0));
    // The stage that binds every cell to the assembly's entries (the read runs after
    // it, also at e = 0: the cells' rows name those entries).
    t0 = std::chrono::steady_clock::now();
    const Operators ops = prepare_operators(cells, scene, counts.passage);
    std::printf("operators: %ld built, %ld expressed, %.1f s\n", ops.builds,
                ops.expressed, seconds_since(t0));
    std::vector<const UnifiedCell*> pointers;
    for (const UnifiedCell& c : cells) {
        pointers.push_back(&c);
    }
    const Carrier carrier(pointers);

    if (e != 0.0) {
        std::printf("the lamp side and the solve are not on this branch yet: with e = "
                    "%s the read has no solution to read; stopping after the operators "
                    "(e = 0 reads nothing of the field)\n",
                    number(e).c_str());
        return 3;
    }

    // The solution the read is given: none (e = 0 never reads).
    FieldSolution solution;
    solution.u.assign(static_cast<std::size_t>(scene.numbering.unknown_count), Colour{});
    solution.xu = solution.u;
    solution.in_field = solution.u;
    solution.products.resize(cells.size());
    ReadInputs inputs;
    inputs.scene = &scene;
    inputs.solution = &solution;
    ReadOptions options;
    options.e = e;
    options.g = g;
    options.g_direct = gd;
    options.max_events = events;
    options.max_steps = steps;
    options.stream = 11;
    t0 = std::chrono::steady_clock::now();
    const Reader reader(carrier, inputs, options);
    const ReadPicture picture = read_render(reader, arrangement.camera, samples);
    std::printf("read %s %dx%d, %d spp: %.1f s; camera events %ld, lines %ld, line "
                "events %ld, reads %ld (refused %ld), connections %ld (blocked %ld)\n",
                name.c_str(), width, height, samples, seconds_since(t0),
                picture.stats.camera_events, picture.stats.lattice_lines,
                picture.stats.reader_events, picture.stats.reads, picture.stats.refused,
                picture.stats.connections, picture.stats.blocked);

    WalkOptions walk;
    walk.max_events = events;
    walk.max_steps = steps;
    walk.stream = 7;
    t0 = std::chrono::steady_clock::now();
    const CarryPicture truth =
        carry_render(carrier, arrangement.camera, truth_samples, walk);
    std::printf("truth (the rays-only walk) %d spp: %.1f s\n", truth_samples,
                seconds_since(t0));

    const std::string base = std::string(BOLT_OUT_DIR) + "/" + name + "_unified_e" +
                             number(e) + "_g" + std::to_string(g) + "_" +
                             std::to_string(samples);
    const std::string truth_base = std::string(BOLT_OUT_DIR) + "/" + name +
                                   "_unified_truth_" + std::to_string(truth_samples);
    const std::vector<std::size_t> shape{static_cast<std::size_t>(height),
                                         static_cast<std::size_t>(width), 3};
    write_picture(base, width, height, picture.mean);
    write_npy(base + "_error.npy", picture.error, shape);
    write_picture(truth_base, width, height, truth.mean);
    write_npy(truth_base + "_error.npy", truth.error, shape);

    const PictureComparison c = compare_pictures({width, height, picture.mean, picture.error},
                                                 {width, height, truth.mean, truth.error},
                                                 8);
    std::printf("against the truth: mean deviation %+.3e (%+.2f standard errors, %+.3f %% "
                "of the mean %.5f); blocks of 8 x 8 beyond 3 standard errors: %d of %d "
                "(%.2f %%; noise gives 0.27 %%), worst %.2f -> %s\n",
                c.deviation, c.z,
                100.0 * c.relative, c.truth_mean,
                c.beyond3, c.blocks, 100.0 * c.beyond3 / c.blocks,
                c.worst, base.c_str());
    return 0;
}
