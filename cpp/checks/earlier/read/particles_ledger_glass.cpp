// Check: the particles' ledger closes on the scenes of glass (ledger_scene.hpp): the smooth
// glass ball and slab and the frosted balls and slab, their closed meshes in tight regions
// (a ball of 36,480 triangles takes 4000 particles, a slab 20000); the assertions are those of
// check particles_ledger.
#include <string>

#include "bolt/core/numerics.hpp"
#include "ledger_scene.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    int failures = 0;
    for (const char* name : {"glass_ball", "glass_slab", "frosted_row", "frosted_slab"}) {
        const std::string n = name;
        failures += ledger_closes(name, n == "glass_ball" || n == "frosted_row" ? 4000 : 20000)
                        ? 0
                        : 1;
    }
    return failures == 0 ? 0 : 1;
}
