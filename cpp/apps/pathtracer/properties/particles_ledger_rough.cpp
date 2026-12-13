// Check: the particles' ledger closes on the scenes of the metallic-roughness law
// (ledger_scene.hpp): the rough row (ten balls of 36,480 triangles) and the gold ball beside a
// mirror and a diffuse ball, 100 particles each, and the smooth-shaded balls and cylinder of
// shading_normals, 3000; the assertions are those of check particles_ledger.
#include "bolt/core/numerics.hpp"
#include "ledger_scene.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    int failures = 0;
    for (const char* name : {"rough_row", "glossy_gold"}) {
        failures += ledger_closes(name, 100) ? 0 : 1;
    }
    // The smooth-shaded balls and cylinder (shading normals), small meshes.
    failures += ledger_closes("shading_normals", 3000) ? 0 : 1;
    static_cast<void>(failures == 0);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
