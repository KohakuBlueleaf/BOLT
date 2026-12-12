// The traced estimator: the control's estimator with every ray followed through the
// cells.
// Usage: render_traced [--numerics=FILE] SCENE WIDTH HEIGHT SAMPLES  (writes
// out/SCENE_traced.{npy,ppm,numerics}).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/pathtracer/world.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "../common/camera_key.hpp"
#include "../common/arguments.hpp"
#include "../common/entry.hpp"

using namespace bolt;

static int run(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (!bolt::setup::take_arguments(argc, argv, {"SCENE WIDTH HEIGHT SAMPLES [cam=...]", 4, {"cam"}}, nullptr)) {
        return 2;
    }
    const std::string camera_key = take_camera_key(argc, argv);

    if (argc != 5) {
        std::fprintf(stderr, "usage: %s SCENE WIDTH HEIGHT SAMPLES\n", argv[0]);
        return 2;
    }
    Scene scene = load_scene(argv[1], std::atoi(argv[2]), std::atoi(argv[3]));
    if (!camera_key.empty()) {
        apply_camera_key(scene, camera_key, std::atoi(argv[2]), std::atoi(argv[3]));
    }
    const int samples = std::atoi(argv[4]);
    const auto t0 = std::chrono::steady_clock::now();
    const World world(scene, make_cells(scene, own_scene(scene)));
    guard::reset();
    const Rendering r = render(world, scene.camera, samples);
    const Real secs =
        std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    Real mean = 0.0;
    for (Real v : r.mean) {
        mean += v;
    }
    mean /= static_cast<Real>(r.mean.size());
    const std::string base = std::string(BOLT_OUT_DIR) + "/" + scene.name + "_traced";
    write_picture(base, r.width, r.height, r.mean);
    std::printf(
        "traced %s %dx%d %d spp: mean pixel %.6f  cut weight per path %.3e  "
        "ties %ld  %.1f s  -> %s.ppm\n",
        scene.name.c_str(), r.width, r.height, samples, mean,
        r.stats.cut / static_cast<Real>(r.stats.paths), world.ties(), secs,
        base.c_str());
    std::printf("content accesses from outside cells: %llu (inside: %llu)\n",
                static_cast<unsigned long long>(guard::outside()),
                static_cast<unsigned long long>(guard::inside()));
    return guard::outside() == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(run, argc, argv);
}
