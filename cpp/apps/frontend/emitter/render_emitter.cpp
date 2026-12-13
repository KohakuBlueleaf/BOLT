// The whole chain on a floor or a room under an emitter box (the surface emitter's
// whole face or half of it, or the volume emitter): assemble and bind the cells, the
// lamp side, the solve, the differences, the read at e = 0, at the default e and at
// e = infinity, each against the rays-only truth (the same cells followed by lines
// only), picture by picture and by blocks with standard errors.
// Usage: render_emitter LAYOUT KIND WIDTH HEIGHT [key=value ...]
//   LAYOUT  floor | room;  KIND  face | half | volume
//   (checks/frontend/emitter/emitter_scenes.hpp).
//   The emitter's light is carried by its rays (the default) or by its field form
//   (field_sources=1): one carrier a source, handed to the read.
// Keys: every count of common/chain_run.hpp (the values not given are printed in the
// first line; field_sources is the carrier). Writes out/emitter_LAYOUT_KIND_{rays,
// field}_{truth,e0,edefault,einf}.{npy,ppm,numerics} and their _error.npy.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/core/numerics.hpp"
#include "common/chain_run.hpp"
#include "frontend/emitter/emitter_scenes.hpp"
#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (!bolt::setup::take_arguments(argc, argv,
                                     {"LAYOUT KIND WIDTH HEIGHT [key=value ...]",
                                      4,
                                      {"e", "g", "gd", "samples", "truth", "lines", "d", "events", "steps",
                                       "field_sources", "n", "K", "hm", "q", "s"}},
                                     nullptr)) {
        return 2;
    }
    const chain_run::Options o = chain_run::parse(argc, argv);
    if (o.positional.size() != 4) {
        std::fprintf(stderr, "usage: %s LAYOUT KIND WIDTH HEIGHT [key=value ...]\n", argv[0]);
        return 2;
    }
    const std::string layout = o.positional[0], kind = o.positional[1];
    const int width = std::atoi(o.positional[2].c_str());
    const int height = std::atoi(o.positional[3].c_str());
    chain_run::print_counts(o);
    const ArrangementCounts counts = chain_run::counts_of(o);
    BoundArrangement b = bind(emitter_check::make_scene(layout, kind, width, height, counts, 6), counts);
    std::printf("bound %zu cells: %d entries, %ld built, %ld expressed\n", b.cells.size(),
                b.scene.numbering.entry_count, b.operators.builds, b.operators.expressed);
    const CarryPicture truth = chain_run::truth_of(b, o);
    const CarryCamera camera = b.camera;
    const FrameResult frame = chain_run::solve_chain(b, o);
    const std::string name = "emitter_" + layout + "_" + kind;
    chain_run::read_chain(frame, camera, truth, name + (o.field_sources ? "_field" : "_rays"), o);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
