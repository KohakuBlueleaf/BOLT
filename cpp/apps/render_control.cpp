// The control: path tracing over one list of all surfaces.
// Usage: render_control SCENE WIDTH HEIGHT SAMPLES  (writes
// out/SCENE_control.{npy,ppm}).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/io/npy.hpp"
#include "bolt/read/control.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s SCENE WIDTH HEIGHT SAMPLES\n", argv[0]);
        return 2;
    }
    const Scene scene = scene_by_name(argv[1], std::atoi(argv[2]), std::atoi(argv[3]));
    const int samples = std::atoi(argv[4]);
    const auto t0 = std::chrono::steady_clock::now();
    const ControlTracer tracer(scene);
    const Rendering r = render(tracer, scene.camera, samples);
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double mean = 0.0;
    for (double v : r.mean) {
        mean += v;
    }
    mean /= static_cast<double>(r.mean.size());
    const std::string base = std::string(BOLT_OUT_DIR) + "/" + scene.name + "_control";
    write_picture(base, r.width, r.height, r.mean);
    std::printf(
        "control %s %dx%d %d spp: mean pixel %.6f  cut weight per path %.3e  "
        "%.1f s  -> %s.ppm\n",
        scene.name.c_str(), r.width, r.height, samples, mean,
        r.stats.cut / static_cast<double>(r.stats.paths), secs, base.c_str());
    return 0;
}
