// The whole chain on a handmade room with cells replaced by the analytic kind (its
// twin): assemble and bind the cells, the lamp side, the solve, the differences, the
// read
// at e = 0, at the default e and at e = infinity, each against the rays-only picture of
// the HANDMADE room (the original cells followed by lines only: another route), picture
// by picture and by blocks with standard errors.
// Usage: render_analytic ROOM WIDTH HEIGHT [key=value ...]
//   ROOM  room | mirror_wall | room_glass | all (checks/frontend/analytic/
//   analytic_scenes.hpp).
// Keys: every count of common/chain_run.hpp (the values not given are printed in the
// first line). Writes out/analytic_ROOM_{truth,e0,edefault,einf}.{npy,ppm,numerics} and
// their _error.npy.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/core/numerics.hpp"
#include "common/chain_run.hpp"
#include "frontend/analytic/analytic_scenes.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const chain_run::Options o = chain_run::parse(argc, argv);
    if (o.positional.size() != 3) {
        std::fprintf(stderr, "usage: %s ROOM WIDTH HEIGHT [key=value ...]\n", argv[0]);
        return 2;
    }
    const std::string room = o.positional[0];
    const int width = std::atoi(o.positional[1].c_str());
    const int height = std::atoi(o.positional[2].c_str());
    chain_run::print_counts(o);
    const ArrangementCounts counts = chain_run::counts_of(o);
    BoundArrangement b = bind(analytic_check::twin_room(room, width, height, counts),
                              counts);
    std::printf("bound %zu cells: %d entries, %ld built, %ld expressed\n",
                b.cells.size(),
                b.scene.numbering.entry_count, b.operators.builds,
                        b.operators.expressed);
    const Carrier carrier(b.pointers());
    const BoundArrangement original =
        bind(analytic_check::original_room(room, width, height, counts), counts);
    const CarryPicture truth = chain_run::truth_of(original, o);
    const chain_run::Solved solved = chain_run::solve_chain(b, carrier, o);
    chain_run::read_chain(b, carrier, solved, truth, "analytic_" + room, o);
    return 0;
}
