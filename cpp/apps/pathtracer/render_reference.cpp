// The reference for the field read: the traced estimator (every ray through the cells
// by the contract; equal to the control path by path), with each pixel's standard
// error.
// Usage: render_reference [--numerics=FILE] SCENE WIDTH HEIGHT SAMPLES [cam=...]  (any name of the scenes, the
// kit, the toys or a glTF path; cam= as read_scene's; writes
// out/SCENE_reference_<SAMPLES>.npy, its .numerics and ..._error.npy, linear, height x
// width x 3).
#include <chrono>
#include <cmath>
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
    const Real secs = std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    // The mean pixel and its error: the pixels' errors of their channels' mean (the channels of a path are one sample).
    Real mean = 0.0, var = 0.0;
    for (const Real v : r.mean) {
        mean += v;
    }
    for (const Real e : r.pixel_error) {
        var += e * e;
    }
    const Real N = static_cast<Real>(r.mean.size());
    const std::string base = std::string(BOLT_OUT_DIR) + "/" + scene.name + "_reference_" + std::to_string(samples);
    const std::vector<std::size_t> shape{static_cast<std::size_t>(r.height), static_cast<std::size_t>(r.width), 3};
    write_picture(base, r.width, r.height, r.mean);
    write_npy(base + "_error.npy", r.error, shape);
    write_npy(base + "_pixel_error.npy", r.pixel_error, {shape[0], shape[1]});
    std::printf("reference %s %dx%d %d spp: mean pixel %.6f +- %.6f; %.1f s -> %s.npy\n", scene.name.c_str(), r.width,
                r.height, samples, mean / N, std::sqrt(var) / static_cast<Real>(r.pixel_error.size()), secs,
                base.c_str());
    return guard::outside() == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(run, argc, argv);
}
