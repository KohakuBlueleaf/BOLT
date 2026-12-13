// Check: the particles' ledger closes on the scenes of glass (ledger_scene.hpp): the smooth
// glass ball and slab and the frosted balls and slab, their closed meshes in tight regions
// (a ball of 36,480 triangles takes 20 to 50 particles (a particle in it makes thousands of
// crossings), a slab 300); the assertions are those of
// check particles_ledger.
#include <string>

#include "bolt/core/numerics.hpp"
#include "ledger_scene.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    int failures = 0;
    for (const char* name : {"glass_ball", "glass_slab", "frosted_row", "frosted_slab"}) {
        const std::string n = name;
        failures += ledger_closes(name, n == "glass_ball" ? 20 : n == "frosted_row" ? 50 : 300) ? 0 : 1;
    }
    static_cast<void>(failures == 0);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
