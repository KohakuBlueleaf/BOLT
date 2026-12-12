// The rays-only walk on a hand-written arrangement (handmade/arrangements.hpp): every
// operator followed by lines alone, the truth the other stages are held to.
// Usage: trace_handmade [--numerics=FILE] NAME WIDTH HEIGHT SAMPLES [N K]  (NAME: room,
// mirror_wall, room_rays_only, room_field_only, room_point, room_env, room_glass,
// room_glossy, room_fog, slab_point, slab_env; writes out/NAME_handmade_SAMPLES.{npy,
// ppm,numerics} and ..._error.npy, linear, height x width x 3).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/walk.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/io/npy.hpp"
#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (!bolt::setup::take_arguments(argc, argv, {"NAME WIDTH HEIGHT SAMPLES [N K]", 6, {}}, nullptr)) {
        return 2;
    }
    if (argc != 5 && argc != 7) {
        std::fprintf(stderr, "usage: %s NAME WIDTH HEIGHT SAMPLES [N K]\n", argv[0]);
        return 2;
    }
    const std::string name = argv[1];
    const int width = std::atoi(argv[2]), height = std::atoi(argv[3]);
    const int samples = std::atoi(argv[4]);
    // The counts of this program: the cells' bins and the lines through a slab's empty
    // box (the field part is built from them), the walk's cuts and its run key.
    ArrangementCounts counts;
    // The cells' bins: n positions and K x K squares (6 and 4 unless given).
    counts.n = argc == 7 ? std::atoi(argv[5]) : 6;
    counts.K = argc == 7 ? std::atoi(argv[6]) : 4;
    counts.passage = {2, 2, 16, 1};
    counts.handover_m = 8;
    counts.table_s = 8;
    WalkOptions walk;
    walk.max_events = 128;
    walk.max_steps = 512;
    walk.stream = 7;

    const auto t0 = std::chrono::steady_clock::now();
    const BoundArrangement arrangement =
        bind(make_arrangement(name, width, height, counts), counts);
    const Carrier carrier(arrangement.pointers());
    const CarryPicture r = carry_render(carrier, arrangement.camera, samples, walk);
    const Real secs =
        std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    Real mean = 0.0, var = 0.0;
    for (std::size_t k = 0; k < r.mean.size(); ++k) {
        mean += r.mean[k];
        var += r.error[k] * r.error[k];
    }
    const Real N = static_cast<Real>(r.mean.size());
    const std::string base =
        std::string(BOLT_OUT_DIR) + "/" + name + "_handmade_" +
        std::to_string(samples) +
        (argc == 7 ? "_n" + std::to_string(counts.n) + "_K" + std::to_string(counts.K)
                   : "");
    const std::vector<std::size_t> shape{static_cast<std::size_t>(r.height),
                                         static_cast<std::size_t>(r.width), 3};
    write_picture(base, r.width, r.height, r.mean);
    write_npy(base + "_error.npy", r.error, shape);
    const Ledger& l = r.ledger;
    std::printf(
        "carried %s %dx%d %d spp: mean pixel %.6f +- %.6f; %.1f s -> %s.npy\n",
        name.c_str(), r.width, r.height, samples, mean / N, std::sqrt(var) / N, secs,
        base.c_str());
    std::printf(
        "ledger (weight per path, mean of the channels): in %.9f = absorbed %.9f + "
        "emitted %.9f + cut %.3e + left %.3e + unresolved %.3e\n",
        (l.in.x + l.in.y + l.in.z) / (3.0 * l.paths),
        (l.absorbed.x + l.absorbed.y + l.absorbed.z) / (3.0 * l.paths),
        (l.emitted.x + l.emitted.y + l.emitted.z) / (3.0 * l.paths),
        (l.cut.x + l.cut.y + l.cut.z) / (3.0 * l.paths),
        (l.left.x + l.left.y + l.left.z) / (3.0 * l.paths),
        (l.unresolved.x + l.unresolved.y + l.unresolved.z) / (3.0 * l.paths));
    std::printf(
        "paths %ld, events %ld, steps %ld, connections %ld (blocked %ld), cut by "
        "weight %ld, by count %ld, unresolved (a cell's work budget) %ld lines, %.3e weight per path\n",
        l.paths, l.events, l.steps, l.connections, l.blocked, l.cut_by_weight,
        l.cut_by_count, l.unresolved_lines,
        (l.unresolved.x + l.unresolved.y + l.unresolved.z) / (3.0 * l.paths));
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
