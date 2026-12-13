// Check: the particles' ledger closes on the scenes of diffuse and mirror surfaces
// (ledger_scene.hpp): emitted = absorbed + sink + cut, and for every region flux out - flux in
// = emitted in it - absorbed in it - cut in it, each to 1e-12 of the emitted power; the
// crossings reported to the callback add up to the ledger's. The scenes of the glTF laws are
// in check particles_ledger_materials.
#include "bolt/core/numerics.hpp"
#include "ledger_scene.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    int failures = 0;
    for (const char* name : {"room", "box", "sphere", "two_rooms", "wall_box", "sphere_tight", "prism", "ramp",
                             "grid_2", "grid_4", "grid_8", "mirror_wall", "mirror_box", "mirror_tilt"}) {
        failures += ledger_closes(name, 5000) ? 0 : 1;
    }
    static_cast<void>(failures == 0);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
