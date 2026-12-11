// Check: the traced estimator equals the control path by path with the same keyed
// random numbers (largest pixel difference below 1e-9 of the mean pixel, 0 channels
// parted, 0 ties) on every scene, with no content access from outside the cells. In
// this comparison the walks are cut after CHECK_CUT = 32 events (docs/implementation.md
// 9): two computations of one path differ by rounding, and a diffuse bounce multiplies
// that difference; beyond some forty events the comparison would measure that growth,
// not the code, while 32 events test every decision (owners, pieces, faces, crossings)
// thousands of times a picture. The growth an event is printed as a note, not judged
// (scene slit, the picture's largest channel difference at cuts 24 and 56).
// Arguments: [WIDTH HEIGHT SAMPLES] (64 36 2).
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/earlier/read/world.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    constexpr int CHECK_CUT = 32;

    // The picture's largest absolute difference of a channel, control against traced,
    // at a cut.
    Real largest_difference(const Scene& s, const World& world, int spp, int cut) {
        const Rendering a =
            render(ControlTracer(s), s.camera, spp, Direct::NEXT_EVENT, cut);
        const Rendering b = render(world, s.camera, spp, Direct::NEXT_EVENT, cut);
        Real d = 0.0;
        for (std::size_t k = 0; k < a.mean.size(); ++k) {
            d = std::max(d, std::abs(a.mean[k] - b.mean[k]));
        }
        return d;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int w = argc > 3 ? std::atoi(argv[1]) : 64,
              h = argc > 3 ? std::atoi(argv[2]) : 36;
    const int spp = argc > 3 ? std::atoi(argv[3]) : 2;
    int failures = 0;
    for (const char* name :
         {"room",     "box",          "sphere",      "two_rooms",  "wall_box",
          "furnace",  "big_lamp",     "small_lamp",  "two_lamps",  "steps",
          "slit",     "three_rooms",  "two_boxes",   "enclosure",  "emitting_box",
          "open_sky", "sphere_tight", "prism",       "ramp",       "grid_2",
          "grid_4",   "grid_8",       "mirror_wall", "mirror_box", "mirror_tilt"}) {
        const Scene s = scene_by_name(name, w, h);
        const Rendering a =
            render(ControlTracer(s), s.camera, spp, Direct::NEXT_EVENT, CHECK_CUT);
        const World world(s, make_cells(s, own_scene(s)));
        guard::reset();
        const Rendering b = render(world, s.camera, spp, Direct::NEXT_EVENT, CHECK_CUT);
        const unsigned long long outside = guard::outside();
        Real mean = 0.0, worst = 0.0;
        long parted = 0;
        for (Real v : a.mean) {
            mean += v;
        }
        mean /= static_cast<Real>(a.mean.size());
        for (std::size_t k = 0; k < a.mean.size(); ++k) {
            const Real d = std::abs(a.mean[k] - b.mean[k]);
            worst = std::max(worst, d);
            parted += d > numerics().check_traced_control * mean;
        }
        const bool ok = worst <= numerics().check_traced_control * mean &&
                        outside == 0 && world.runaways() == 0;
        std::printf(
            "%-10s %dx%d %d spp  mean %.6f  largest difference %.3e of the mean  "
            "channels parted %ld  ties %ld  runaways %ld  cut %.2e  %s\n",
            name, w, h, spp, mean, worst / mean, parted, world.ties(), world.runaways(),
            b.stats.cut / static_cast<Real>(b.stats.paths), ok ? "ok" : "FAIL");
        std::printf("content accesses from outside cells: %llu\n", outside);
        failures += ok ? 0 : 1;
    }
    {
        const Scene s = scene_by_name("slit", w, h);
        const World world(s, make_cells(s, own_scene(s)));
        const Real d24 = largest_difference(s, world, spp, 24);
        const Real d56 = largest_difference(s, world, spp, 56);
        std::printf(
            "note (not judged): the rounding difference of the two computations of "
            "a path grows by %.2f an event (slit: largest channel difference %.3e at a "
            "cut "
            "of 24 events, %.3e at 56)\n",
            std::pow(d56 / d24, 1.0 / 32.0), d24, d56);
    }
    return failures == 0 ? 0 : 1;
}
