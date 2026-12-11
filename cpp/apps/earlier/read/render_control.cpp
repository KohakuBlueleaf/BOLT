// The control: path tracing over one list of all surfaces.
// Usage: render_control [--numerics=FILE] SCENE WIDTH HEIGHT SAMPLES  (writes
// out/SCENE_control.{npy,ppm,numerics}).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s SCENE WIDTH HEIGHT SAMPLES\n", argv[0]);
        return 2;
    }
    const Scene scene = scene_by_name(argv[1], std::atoi(argv[2]), std::atoi(argv[3]));
    const int samples = std::atoi(argv[4]);
    const auto t0 = std::chrono::steady_clock::now();
    const ControlTracer tracer(scene);
    const Rendering r = render(tracer, scene.camera, samples);
    const Real secs =
        std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    Real mean = 0.0;
    for (Real v : r.mean) {
        mean += v;
    }
    mean /= static_cast<Real>(r.mean.size());
    const std::string base = std::string(BOLT_OUT_DIR) + "/" + scene.name + "_control";
    write_picture(base, r.width, r.height, r.mean);
    std::printf(
        "control %s %dx%d %d spp: mean pixel %.6f  cut weight per path %.3e  "
        "%.1f s  -> %s.ppm\n",
        scene.name.c_str(), r.width, r.height, samples, mean,
        r.stats.cut / static_cast<Real>(r.stats.paths), secs, base.c_str());
    return 0;
}
