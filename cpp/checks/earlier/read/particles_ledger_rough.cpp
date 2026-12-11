// Check: the particles' ledger closes on the scenes of the metallic-roughness law
// (ledger_scene.hpp): the rough row (ten balls of 36,480 triangles) and the gold ball beside a
// mirror and a diffuse ball, 4000 particles each, and the smooth-shaded balls and cylinder of
// shading_normals, 50000; the assertions are those of check particles_ledger.
#include "bolt/core/numerics.hpp"
#include "ledger_scene.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    int failures = 0;
    for (const char* name : {"rough_row", "glossy_gold"}) {
        failures += ledger_closes(name, 4000) ? 0 : 1;
    }
    // The smooth-shaded balls and cylinder (shading normals), small meshes.
    failures += ledger_closes("shading_normals", 50000) ? 0 : 1;
    return failures == 0 ? 0 : 1;
}
