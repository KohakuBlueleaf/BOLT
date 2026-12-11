// The whole chain on a floor or a room under an emitter box (the surface emitter's
// whole face or half of it, or the volume emitter): assemble and bind the cells, the
// lamp side, the solve, the differences, the read at e = 0, at the default e and at
// e = infinity, each against the rays-only truth (the same cells followed by lines
// only), picture by picture and by blocks with standard errors.
// Usage: render_emitter LAYOUT KIND WIDTH HEIGHT [lines] [key=value ...]
//   The emitter's light enters the solve by its field form (the cell's express_source,
//   filled by prepare_operators); `lines` takes the ability SOURCE_FIELD off the
//   cell, so the lamp side draws its lines instead.
//   LAYOUT  floor | room;  KIND  face | half | volume
//   (checks/frontend/emitter/emitter_scenes.hpp).
// Keys: every count of common/chain_run.hpp (the values not given are printed in the
// first line). Writes out/emitter_LAYOUT_KIND_{truth,e0,edefault,einf}.{npy,ppm,
// numerics} and their _error.npy.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/core/numerics.hpp"
#include "common/chain_run.hpp"
#include "frontend/emitter/emitter_scenes.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const chain_run::Options o = chain_run::parse(argc, argv);
    const bool lines = o.positional.size() == 5 && o.positional[4] == "lines";
    if (o.positional.size() != 4 && !lines) {
        std::fprintf(stderr, "usage: %s LAYOUT KIND WIDTH HEIGHT [key=value ...]\n",
                     argv[0]);
        return 2;
    }
    const std::string layout = o.positional[0], kind = o.positional[1];
    const int width = std::atoi(o.positional[2].c_str());
    const int height = std::atoi(o.positional[3].c_str());
    chain_run::print_counts(o);
    const ArrangementCounts counts = chain_run::counts_of(o);
    Arrangement scene =
        emitter_check::make_scene(layout, kind, width, height, counts, 6);
    if (lines) {
        scene.cells.back().cell.abilities.flags &=
            ~(1u << static_cast<unsigned>(Ability::SOURCE_FIELD));
    }
    BoundArrangement b = bind(std::move(scene), counts);
    std::printf("bound %zu cells: %d entries, %ld built, %ld expressed\n",
                b.cells.size(),
                b.scene.numbering.entry_count, b.operators.builds,
                        b.operators.expressed);
    const Carrier carrier(b.pointers());
    const CarryPicture truth = chain_run::truth_of(b, o);
    const chain_run::Solved solved = chain_run::solve_chain(b, carrier, o);
    const std::string name = "emitter_" + layout + "_" + kind;
    chain_run::read_chain(b, carrier, solved, truth,
                          name + (lines ? "_lines" : "_field"), o);
    return 0;
}
