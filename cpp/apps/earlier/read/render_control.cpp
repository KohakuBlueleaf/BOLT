// The control: path tracing over one list of all surfaces.
// Usage: render_control [--numerics=FILE] SCENE WIDTH HEIGHT SAMPLES [ROW0 ROW1]  (writes
// out/SCENE_control.{npy,ppm,numerics} and SCENE_control_error.npy). With rows, only the
// band of rows [ROW0, ROW1) of that picture, to out/SCENE_control_rows_ROW0_ROW1.*: the
// pixels' directions are the picture's own (a camera over the band), so bands rendered on
// several machines stack into the picture.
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
    if (argc != 5 && argc != 7) {
        std::fprintf(stderr, "usage: %s SCENE WIDTH HEIGHT SAMPLES [ROW0 ROW1]\n", argv[0]);
        return 2;
    }
    Scene scene = scene_by_name(argv[1], std::atoi(argv[2]), std::atoi(argv[3]));
    std::string rows;
    if (argc == 7) {
        const int r0 = std::atoi(argv[5]), r1 = std::atoi(argv[6]);
        if (!(0 <= r0 && r0 < r1 && r1 <= scene.camera.height)) {
            std::fprintf(stderr, "rows must satisfy 0 <= ROW0 < ROW1 <= HEIGHT\n");
            return 2;
        }
        // The band's camera: the rows' centre as the forward direction (not unit: the
        // pixels' directions are normalised), the half-height of the band.
        Camera& c = scene.camera;
        const Real full = static_cast<Real>(c.height);
        const Real centre = c.tan_half_y * ((r0 + r1) / full - Real(1));
        c.forward = c.forward - centre * c.up;
        c.tan_half_y = c.tan_half_y * static_cast<Real>(r1 - r0) / full;
        c.height = r1 - r0;
        rows = "_rows_" + std::to_string(r0) + "_" + std::to_string(r1);
    }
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
    const std::string base =
        std::string(BOLT_OUT_DIR) + "/" + scene.name + "_control" + rows;
    write_picture(base, r.width, r.height, r.mean);
    write_npy(base + "_error.npy", r.error,
              {static_cast<std::size_t>(r.height), static_cast<std::size_t>(r.width), 3});
    std::printf(
        "control %s %dx%d %d spp: mean pixel %.6f  cut weight per path %.3e  "
        "%.1f s  -> %s.ppm\n",
        scene.name.c_str(), r.width, r.height, samples, mean,
        r.stats.cut / static_cast<Real>(r.stats.paths), secs, base.c_str());
    return 0;
}
