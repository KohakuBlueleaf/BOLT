// Check: the walk's cut (docs/implementation.md 5). On every scene N = walk_cut is the
// least number with rho_max^N <= 1e-9 for the scene's largest albedo, the control and
// the cells give the same N, and the weight a path carries at the cut is below 1e-9 (a
// small traced picture, its cut weight per path). Arguments: [WIDTH HEIGHT SAMPLES]
// (16 9 2).
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/earlier/read/world.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int w = argc > 3 ? std::atoi(argv[1]) : 16;
    const int h = argc > 3 ? std::atoi(argv[2]) : 9;
    const int spp = argc > 3 ? std::atoi(argv[3]) : 2;
    int failures = 0;
    for (const char* name :
         {"room", "box", "sphere", "two_rooms", "wall_box", "furnace", "big_lamp",
          "small_lamp", "two_lamps", "steps", "slit", "three_rooms", "two_boxes",
          "enclosure", "emitting_box", "open_sky", "sphere_tight", "prism", "ramp"}) {
        const Scene s = scene_by_name(name, w, h);
        const Real rho = largest_albedo(s);
        const int n = walk_cut(rho);
        const ControlTracer control(s);
        const World world(s, make_cells(s, own_scene(s)));
        const bool least =
            std::pow(rho, n) <= numerics().walk_cut_weight &&
            (n == 1 || std::pow(rho, n - 1) > numerics().walk_cut_weight);
        const Rendering r = render(world, s.camera, spp);
        const Real cut = r.stats.cut / static_cast<Real>(r.stats.paths);
        const bool ok = least && control.cut() == n && world.cut() == n &&
                        cut <= numerics().walk_cut_weight;
        std::printf(
            "%-12s rho_max %.3f  N %3d (rho^N %.2e)  control %3d  cells %3d  cut "
            "weight per path %.2e  %s\n",
            name, rho, n, std::pow(rho, n), control.cut(), world.cut(), cut,
            ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
    }
    return failures == 0 ? 0 : 1;
}
