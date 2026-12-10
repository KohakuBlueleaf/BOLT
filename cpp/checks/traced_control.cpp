// Check: the traced estimator equals the control path by path with the same keyed
// random numbers (largest pixel difference below 1e-9 of the mean pixel) on every
// scene, with no content access from outside the cells. Arguments: [WIDTH HEIGHT
// SAMPLES] (64 36 2).
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "bolt/cells/guard.hpp"
#include "bolt/cells/make_cells.hpp"
#include "bolt/read/control.hpp"
#include "bolt/read/world.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    const int w = argc > 3 ? std::atoi(argv[1]) : 64,
              h = argc > 3 ? std::atoi(argv[2]) : 36;
    const int spp = argc > 3 ? std::atoi(argv[3]) : 2;
    int failures = 0;
    for (const char* name :
         {"room", "box", "sphere", "two_rooms", "wall_box", "furnace", "big_lamp",
          "small_lamp", "two_lamps", "steps", "slit", "three_rooms", "two_boxes",
          "enclosure", "emitting_box", "open_sky"}) {
        const Scene s = scene_by_name(name, w, h);
        const Rendering a = render(ControlTracer(s), s.camera, spp);
        const World world(s, make_cells(s, own_scene(s)));
        guard::reset();
        const Rendering b = render(world, s.camera, spp);
        const unsigned long long outside = guard::outside();
        double mean = 0.0, worst = 0.0;
        long parted = 0;
        for (double v : a.mean) {
            mean += v;
        }
        mean /= static_cast<double>(a.mean.size());
        for (std::size_t k = 0; k < a.mean.size(); ++k) {
            const double d = std::abs(a.mean[k] - b.mean[k]);
            worst = std::max(worst, d);
            parted += d > 1e-9 * mean;
        }
        const bool ok = worst <= 1e-9 * mean && outside == 0 && world.runaways() == 0;
        std::printf(
            "%-10s %dx%d %d spp  mean %.6f  largest difference %.3e of the mean  "
            "channels parted %ld  ties %ld  runaways %ld  cut %.2e  %s\n",
            name, w, h, spp, mean, worst / mean, parted, world.ties(), world.runaways(),
            b.stats.cut / static_cast<double>(b.stats.paths), ok ? "ok" : "FAIL");
        std::printf("content accesses from outside cells: %llu\n", outside);
        failures += ok ? 0 : 1;
    }
    return failures == 0 ? 0 : 1;
}
