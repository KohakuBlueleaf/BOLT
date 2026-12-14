// The reference with the caustic's truth (docs/implementation.md 11): the traced
// estimator without the family F where its vertex is seen directly (Count
// WITHOUT_FAMILY_DIRECT), plus F there by light tracing connected to the pinhole
// (read/caustic.hpp). The error picture adds the two parts' variances (the
// estimator's from its samples, the particles' from their batches).
// Usage: render_reference_caustic [--numerics=FILE] SCENE WIDTH HEIGHT SAMPLES
// PARTICLES (writes out/SCENE_caustic_<SAMPLES>_<PARTICLES>.{npy,ppm,numerics},
// ..._error.npy, and the light-traced part alone as ..._family.npy and
// ..._family_error.npy; linear, height x width x 3).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <cstdlib>
#include <string>

#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/pathtracer/caustic.hpp"
#include "bolt/pathtracer/control.hpp"
#include "bolt/pathtracer/world.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "../common/camera_key.hpp"
#include "../common/arguments.hpp"
#include "../common/entry.hpp"

using namespace bolt;

static int run(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (!bolt::setup::take_arguments(argc, argv, {"SCENE WIDTH HEIGHT SAMPLES PARTICLES [cam=...]", 5, {"cam"}},
                                     nullptr)) {
        return 2;
    }
    const std::string camera_key = take_camera_key(argc, argv);

    if (argc != 6) {
        std::fprintf(stderr,
                     "usage: %s [--numerics=FILE] SCENE WIDTH HEIGHT SAMPLES "
                     "PARTICLES\n",
                     argv[0]);
        return 2;
    }
    Scene scene = load_scene(argv[1], std::atoi(argv[2]), std::atoi(argv[3]));
    if (!camera_key.empty()) {
        apply_camera_key(scene, camera_key, std::atoi(argv[2]), std::atoi(argv[3]));
    }
    const int samples = std::atoi(argv[4]);
    const long particles = std::atol(argv[5]);
    const auto t0 = std::chrono::steady_clock::now();
    const World world(scene, make_cells(scene, own_scene(scene)));
    const ControlTracer control(scene);
    guard::reset();
    const Rendering r = render(world, scene.camera, samples, Direct::NEXT_EVENT, 0, Count::WITHOUT_FAMILY_DIRECT);
    const auto t1 = std::chrono::steady_clock::now();
    const CausticPicture c = trace_caustic(scene, control, world, particles);
    const auto t2 = std::chrono::steady_clock::now();
    std::vector<Real> mean(r.mean.size()), error(r.mean.size());
    Real total = 0.0, var = 0.0, family = 0.0, family_var = 0.0;
    for (std::size_t k = 0; k < r.mean.size(); ++k) {
        mean[k] = r.mean[k] + c.mean[k];
        error[k] = std::sqrt(r.error[k] * r.error[k] + c.error[k] * c.error[k]);
        total += mean[k];
        family += c.mean[k];
    }
    // The printed error of the mean pixel: the pixels' errors of their channels' mean (the channels of a sample and of
    // a particle are one sample), the camera's samples and the particles' batches independent.
    for (std::size_t p = 0; p < r.pixel_error.size(); ++p) {
        const Real family_pixel = c.error_sum[p] / 3.0;
        var += r.pixel_error[p] * r.pixel_error[p] + family_pixel * family_pixel;
        family_var += family_pixel * family_pixel;
    }
    const Real N = static_cast<Real>(r.mean.size());
    const Real P = static_cast<Real>(r.pixel_error.size());
    const std::string base = std::string(BOLT_OUT_DIR) + "/" + scene.name + "_caustic_" + std::to_string(samples) +
                             "_" + std::to_string(particles);
    const std::vector<std::size_t> shape{static_cast<std::size_t>(r.height), static_cast<std::size_t>(r.width), 3};
    write_picture(base, r.width, r.height, mean);
    write_npy(base + "_error.npy", error, shape);
    write_npy(base + "_family.npy", c.mean, shape);
    write_npy(base + "_family_error.npy", c.error, shape);
    const auto secs = [](auto a, auto b) { return std::chrono::duration<Real>(b - a).count(); };
    std::printf("caustic %s %dx%d %d spp + %ld particles: mean pixel %.6f +- %.6f, of it "
                "the light-traced family %.6f +- %.6f; family particles %ld, connected "
                "%ld; %.1f s + %.1f s -> %s.npy\n",
                scene.name.c_str(), r.width, r.height, samples, particles, total / N, std::sqrt(var) / P, family / N,
                std::sqrt(family_var) / P, c.family, c.connected, secs(t0, t1), secs(t1, t2), base.c_str());
    return guard::outside() == 0 ? 0 : 1;
}

// A scene the path tracer refuses (what it does not read, a rule of the scene's data) ends the
// program with the sentence and the status 2.
int main(int argc, char** argv) {
    return bolt::setup::run_program(run, argc, argv);
}
