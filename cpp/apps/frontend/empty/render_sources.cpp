// The whole chain on an arrangement under the empty space's sources: assemble and bind
// the cells (bind), the lamp side, the solve, the differences, the read at e = 0, at
// the default e and at e = infinity, each against the rays-only truth (the same cells
// followed by lines only), picture by picture and by blocks with standard errors.
// Usage: render_sources LAYOUT SOURCES WIDTH HEIGHT [key=value ...]
//   LAYOUT  floor | screen | corner;  SOURCES  point | spot | directional | constant |
//   map | sky | all | mix (checks/frontend/empty/empty_scenes.hpp).
// Keys: every count of common/chain_run.hpp (the values not given are printed in the
// first line) and albedo (the screen's). Writes out/NAME_{truth,e0,edefault,einf}.
// {npy,ppm,numerics} and their _error.npy, NAME = LAYOUT_SOURCES.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/core/numerics.hpp"
#include "common/chain_run.hpp"
#include "frontend/empty/empty_scenes.hpp"
#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (!bolt::setup::take_arguments(argc, argv,
                                     {"LAYOUT SOURCES WIDTH HEIGHT [key=value ...]",
                                      4,
                                      {"e", "g", "gd", "samples", "truth", "lines", "d", "events", "steps",
                                       "field_sources", "n", "K", "hm", "q", "s"}},
                                     nullptr)) {
        return 2;
    }
    const chain_run::Options o = chain_run::parse(argc, argv);
    if (o.positional.size() != 4) {
        std::fprintf(stderr, "usage: %s LAYOUT SOURCES WIDTH HEIGHT [key=value ...]\n", argv[0]);
        return 2;
    }
    const std::string layout = o.positional[0], sources = o.positional[1];
    const int width = std::atoi(o.positional[2].c_str());
    const int height = std::atoi(o.positional[3].c_str());
    chain_run::print_counts(o);
    const ArrangementCounts counts = chain_run::counts_of(o);
    const EmptySpace space = empty_check::make_sources(sources);
    BoundArrangement b = bind(empty_check::make_layout(layout, space, width, height, counts, 0.5), counts);
    std::printf("bound %zu cells: %d entries, %ld built, %ld expressed\n", b.cells.size(),
                b.scene.numbering.entry_count, b.operators.builds, b.operators.expressed);
    const CarryPicture truth = chain_run::truth_of(b, o);
    const CarryCamera camera = b.camera;
    const FrameResult frame = chain_run::solve_chain(b, o);
    chain_run::read_chain(frame, camera, truth, layout + "_" + sources, o);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
