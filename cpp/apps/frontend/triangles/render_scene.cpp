// A scene through the new back end: the scene by name (every name of scene/scenes.hpp and of
// the kit, or a glTF file with its regions file) is cut into its regions (the scene's own),
// each region a cell of the triangle kind and the empty space the hand-written empty cell
// (frontend/triangles/scene_unified.hpp), then assemble, prepare_operators, the lamp side, the
// solve, the first and second differences, and the read: the picture.
// Usage: render_scene [--numerics=FILE] SCENE WIDTH HEIGHT [e [g [samples]]] [key=value ...]
// e (default 0.02): the boundary between field and rays (0: path tracing through the cells, the lamp side and
// the solve are then not run, the read never reads the field; inf: the bare field); g: the
// lattice of lines g x g at a camera event; samples: a pixel's samples of the read.
// Keys (every count is an argument; those not given take the value printed in the first line):
// gd (the lattice of points a source), n, K (the cells' bins), hm, s (the assembly's
// lattices), lp, ld (the builder's positions and directions), events, steps (the walks' cuts;
// events 0 takes the scene's walk cut), lamp (the lamp side's lines), lampd (its direction
// lattice side), rounds (the solve's most rounds), coarse (-1 by the counts, -2 none, 0 a face
// part, else a power of two), stream, force (1: run the lamp side and the solve at e = 0).
// Writes out/NAME_tri_e<e>_g<g>_<samples>.{npy,ppm,numerics} and ..._error.npy (linear, height
// x width x 3) and prints a summary: cells, entries, unknowns, the ledgers, the read's refused
// share, the wall time of each stage and its counts.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/lamp/lamp_side.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/backend/solve/differences.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/solve.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/scenes.hpp"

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

    bool ends_with(const std::string& s, const std::string& tail) {
        return s.size() >= tail.size() &&
               s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
    }

    // The scene of that name: the kit's, a glTF file's, or one of scenes.hpp.
    Scene load_scene(const std::string& name, int width, int height) {
        const std::vector<std::string> kit = kit_scene_names();
        const bool is_kit =
            std::find(kit.begin(), kit.end(), name) != kit.end() ||
            ends_with(name, ".gltf") || ends_with(name, ".glb");
        return is_kit ? kit_scene_by_name(name, width, height)
                      : scene_by_name(name, width, height);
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
        if (eq && std::strncmp(argv[k], "--", 2) != 0) {
            keys[std::string(argv[k], static_cast<std::size_t>(eq - argv[k]))] = eq + 1;
        } else if (std::strncmp(argv[k], "--", 2) != 0) {
            positional.push_back(argv[k]);
        }
    }
    if (positional.size() < 3 || positional.size() > 6) {
        std::fprintf(stderr,
                     "usage: %s SCENE WIDTH HEIGHT [e [g [samples]]] [key=value ...]\n",
                     argv[0]);
        return 2;
    }
    const std::string name = positional[0];
    const int width = std::atoi(positional[1].c_str());
    const int height = std::atoi(positional[2].c_str());
    const Real e = positional.size() > 3 ? static_cast<Real>(std::atof(positional[3].c_str()))
                                         : Real(0.02);
    const int g = positional.size() > 4 ? std::atoi(positional[4].c_str()) : 4;
    const int samples = positional.size() > 5 ? std::atoi(positional[5].c_str()) : 16;
    const auto key = [&](const char* k, int fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atoi(it->second.c_str());
    };

    auto t0 = std::chrono::steady_clock::now();
    const std::shared_ptr<const Scene> scene =
        std::make_shared<const Scene>(load_scene(name, width, height));
    const int walk_events = walk_cut(largest_albedo(*scene));
    const int gd = key("gd", g), n = key("n", 8), K = key("K", 4);
    const int hm = key("hm", 8), s = key("s", 8);
    const int lp = key("lp", FieldBuildCounts().l_p), ld = key("ld", FieldBuildCounts().l_d);
    const int events = key("events", 0) > 0 ? key("events", 0) : walk_events;
    const int steps = key("steps", 0) > 0 ? key("steps", 0) : 4 * events;
    const int lamp_lines = key("lamp", 0), lamp_d = key("lampd", 4);
    const int rounds = key("rounds", 2000), coarse = key("coarse", COARSE_BY_COUNTS);
    const int stream = key("stream", 11);
    const bool run_field = e != 0.0 || key("force", 0) != 0;
    std::printf("counts: e %s, g %d, gd %d, samples %d, n %d, K %d, assembly m %d s %d, "
                "builder lp %d ld %d, cuts %d events %d steps, lamp %d lines d %d, solve %d "
                "rounds coarse %d, stream %d\n",
                number(e).c_str(), g, gd, samples, n, K, hm, s, lp, ld, events, steps,
                lamp_lines, lamp_d, rounds, coarse, stream);
    std::printf("scene %s: %zu regions, %zu triangles, %zu materials, loaded %.1f s\n",
                scene->name.c_str(), scene->regions.size(), scene->triangles.size(),
                scene->materials.size(), seconds_since(t0));

    // The front end: a cell of the triangle kind a region, the empty space.
    t0 = std::chrono::steady_clock::now();
    UnifiedScene unified = unified_scene(scene, n, K);
    std::vector<UnifiedCell>& cells = unified.cells;
    long pieces = 0, emitters = 0;
    for (std::size_t c = 0; c < unified.pieces.size(); ++c) {
        pieces += unified.pieces[c];
        emitters += unified.emitters[c];
    }
    std::printf("front end: %zu cells (%zu regions and the empty space), %ld pieces owned "
                "(dropped as slivers: area %.3e), %ld emitting pieces, %.1f s\n",
                cells.size(), scene->regions.size(), pieces, unified.dropped_area, emitters,
                seconds_since(t0));

    t0 = std::chrono::steady_clock::now();
    AssembledScene assembled = assemble(cells, hm, s);
    std::printf("assembly: %d entries, %d unknowns, %zu pieces, %.1f s\n",
                assembled.numbering.entry_count, assembled.numbering.unknown_count,
                assembled.faces.pieces.size(), seconds_since(t0));

    t0 = std::chrono::steady_clock::now();
    FieldBuildCounts build;
    build.l_p = lp;
    build.l_d = ld;
    build.max_events = events;
    build.stream = static_cast<std::uint64_t>(stream);
    const Operators ops = prepare_operators(cells, assembled, build);
    std::printf("operators: %ld built by the framework (%ld lines), %ld cache hits, %ld "
                "expressed, %.1f s; one application of F touches %ld values\n",
                ops.builds, ops.lines, ops.cache_hits, ops.expressed, seconds_since(t0),
                apply_count(ops));

    std::vector<const UnifiedCell*> pointers;
    for (const UnifiedCell& c : cells) {
        pointers.push_back(&c);
    }
    const Carrier carrier(pointers);

    FieldSolution solution;
    if (run_field) {
        t0 = std::chrono::steady_clock::now();
        LampCounts lc;
        lc.lines = lamp_lines;
        lc.lines_a_entry = declared_lines_a_entry(carrier, assembled, ops.built);
        lc.direction_side = lamp_d;
        lc.max_events = events;
        lc.max_steps = steps;
        lc.stream = static_cast<std::uint64_t>(stream);
        const LampSide lamp = lamp_side(carrier, assembled, lc);
        const LampLedger& l = lamp.ledger;
        std::printf("lamp side: %ld lines, %ld events, %ld steps, %ld passes, %.1f s; "
                    "emitted %.6g = sink %.4g + absorbed %.4g + cut %.4g + lost %.4g + S %.6g + "
                    "laid_in %.4g (sum of channels)\n",
                    l.lines, l.events, l.steps, l.passes, seconds_since(t0), sum3(l.emitted),
                    sum3(l.sink), sum3(l.absorbed), sum3(l.cut), sum3(l.lost),
                    sum3(l.s_power()), sum3(l.laid_in));

        t0 = std::chrono::steady_clock::now();
        SolveOptions so;
        so.max_rounds = rounds;
        so.coarse_block = coarse;
        solution = solve(cells, ops, assembled, lamp.S, lamp.laid_in, so);
        const FieldLedger& f = solution.ledger;
        std::printf("solve: %d rounds, %ld applications of T, coarse block %d (%d unknowns), "
                    "last change %.3e, %.1f s; ledger put in %.6g = absorbed %.4g + cut %.4g + "
                    "lost %.4g + unresolved %.4g + taken %.4g + sink %.4g + transport lost %.4g + to lines %.4g + "
                    "lost by lines %.4g + residual %.3e\n",
                    solution.rounds, solution.t_applications, solution.coarse_block,
                    solution.coarse_unknowns, solution.last_change, seconds_since(t0),
                    sum3(f.S) + sum3(f.laid_in) + sum3(f.correction), sum3(f.absorbed), sum3(f.cut),
                    sum3(f.lost_in_cell), sum3(f.unresolved), sum3(f.taken), sum3(f.sink),
                    sum3(f.lost_in_transport), sum3(f.to_lines), sum3(f.lost_by_lines),
                    sum3(f.residual));

        t0 = std::chrono::steady_clock::now();
        DifferenceReport report;
        make_differences(assembled, ops, solution, &report);
        std::printf("differences: %.1f s; overfilled out-entries %ld (beyond the noise %ld, "
                    "worst %.3g), unreadable %ld, laid light unplaced %ld\n",
                    seconds_since(t0), report.overfilled, report.beyond_noise,
                    report.worst_overfill, report.unreadable, report.laid_unplaced);
    } else {
        std::printf("e = 0: the read never reads the field; the lamp side and the solve are "
                    "not run\n");
        solution.u.assign(static_cast<std::size_t>(assembled.numbering.unknown_count),
                          Colour{});
        solution.xu = solution.u;
        solution.in_field = solution.u;
        solution.products.resize(cells.size());
    }

    ReadInputs inputs;
    inputs.scene = &assembled;
    inputs.solution = &solution;
    ReadOptions options;
    options.e = e;
    options.g = g;
    options.g_direct = gd;
    options.max_events = events;
    options.max_steps = steps;
    options.stream = static_cast<std::uint64_t>(stream);
    t0 = std::chrono::steady_clock::now();
    const Reader reader(carrier, inputs, options);
    const ReadPicture picture = read_render(reader, unified.camera, samples);
    const ReadStats& st = picture.stats;
    const long candidates = st.reads + st.refused;
    std::printf("read %dx%d, %d spp: %.1f s; camera events %ld, lattice lines %ld, line events "
                "%ld, steps %ld (+ %ld for the reader's own light), reads %ld, refused %ld "
                "(%.1f %% of %ld candidates), unreadable %ld, connections %ld (blocked %ld), "
                "cut by weight %ld by count %ld, unresolved (ended by a cell's work budget) %ld\n",
                width, height, samples, seconds_since(t0), st.camera_events,
                st.lattice_lines, st.reader_events, st.steps, st.bare_steps, st.reads,
                st.refused, candidates > 0 ? 100.0 * st.refused / candidates : 0.0,
                candidates, st.unreadable, st.connections, st.blocked, st.cut_by_weight,
                st.cut_by_count, st.unresolved_lines);

    if (st.refused > 0) {
        // The refusals by the cell of the entry (cell: by D_dir alone / by D_pos), the largest.
        std::vector<std::pair<long, std::size_t>> order;
        for (std::size_t k = 0; k < cells.size(); ++k) {
            const long d = k < st.refused_dir.size() ? st.refused_dir[k] : 0;
            const long ps = k < st.refused_pos.size() ? st.refused_pos[k] : 0;
            order.push_back({d + ps, k});
        }
        std::sort(order.rbegin(), order.rend());
        std::printf("  refused by the cell of the entry (cell: by D_dir alone / by D_pos):");
        for (std::size_t k = 0; k < std::min<std::size_t>(order.size(), 6); ++k) {
            const std::size_t c = order[k].second;
            std::printf(" %zu: %ld / %ld;", c, c < st.refused_dir.size() ? st.refused_dir[c] : 0,
                        c < st.refused_pos.size() ? st.refused_pos[c] : 0);
        }
        std::printf("\n");
    }

    const std::string stem = std::filesystem::path(name).stem().string();
    const std::string base = std::string(BOLT_OUT_DIR) + "/" + stem + "_tri_e" +
                             number(e) + "_g" + std::to_string(g) + "_" +
                             std::to_string(samples);
    const std::vector<std::size_t> shape{static_cast<std::size_t>(height),
                                         static_cast<std::size_t>(width), 3};
    write_picture(base, width, height, picture.mean);
    write_npy(base + "_error.npy", picture.error, shape);
    Real mean = 0.0;
    for (const Real v : picture.mean) {
        mean += v;
    }
    std::printf("picture: mean pixel %.6f -> %s.npy\n",
                mean / static_cast<Real>(picture.mean.size()), base.c_str());
    return 0;
}
