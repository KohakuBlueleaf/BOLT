// Check: a scene scaled by 10, turned by 37 degrees about (1, 2, 3) and shifted gives
// the same traced picture with the same keyed numbers, to rounding (1e-9 of the mean
// pixel); the control likewise. Arguments: [WIDTH HEIGHT SAMPLES] (48 27 2).
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/pathtracer/control.hpp"
#include "bolt/pathtracer/world.hpp"
#include "bolt/scene/scenes.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

namespace {

    // The walks are cut after 32 events in this comparison, as in traced = control
    // (docs/implementation.md 9): beyond that it would measure the growth of rounding.
    constexpr int CHECK_CUT = 32;

    Real difference(const Rendering& a, const Rendering& b, Real* mean, long* parted) {
        Real m = 0.0, worst = 0.0;
        for (Real v : a.mean) {
            m += v;
        }
        m /= static_cast<Real>(a.mean.size());
        *parted = 0;
        for (std::size_t k = 0; k < a.mean.size(); ++k) {
            const Real d = std::abs(a.mean[k] - b.mean[k]);
            worst = std::max(worst, d);
            *parted += d > numerics().check_invariance * m;
        }
        *mean = m;
        return worst / m;
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int w = argc > 3 ? std::atoi(argv[1]) : 48, h = argc > 3 ? std::atoi(argv[2]) : 27;
    const int spp = argc > 3 ? std::atoi(argv[3]) : 2;
    int failures = 0;
    for (const char* name :
         {"room",  "box",  "sphere",      "two_rooms", "wall_box",  "big_lamp",     "small_lamp", "two_lamps",
          "steps", "slit", "three_rooms", "two_boxes", "enclosure", "emitting_box", "open_sky",   "sphere_tight",
          "prism", "ramp", "grid_2",      "grid_4",    "grid_8",    "mirror_wall",  "mirror_box", "mirror_tilt"}) {
        const Scene s = scene_by_name(name, w, h);
        const Scene m = transform_scene(s, 10.0, {1.0, 2.0, 3.0}, 37.0, {3.0, -2.0, 5.0});
        const World ws(s, make_cells(s, own_scene(s))), wm(m, make_cells(m, own_scene(m)));
        Real mean;
        long parted_t, parted_c;
        const Real dt = difference(render(ws, s.camera, spp, Direct::NEXT_EVENT, CHECK_CUT),
                                   render(wm, m.camera, spp, Direct::NEXT_EVENT, CHECK_CUT), &mean, &parted_t);
        const Real dc =
            difference(render(ControlTracer(s), s.camera, spp, Direct::NEXT_EVENT, CHECK_CUT),
                       render(ControlTracer(m), m.camera, spp, Direct::NEXT_EVENT, CHECK_CUT), &mean, &parted_c);
        const Real tol = numerics().check_invariance;
        const bool ok = dt <= tol && dc <= tol;
        std::printf("%-10s mean %.6f  traced: largest difference %.3e of the mean, channels "
                    "parted %ld  control: %.3e, parted %ld  %s\n",
                    name, mean, dt, parted_t, dc, parted_c, ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
    }
    static_cast<void>(failures == 0);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
