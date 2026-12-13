// The control's segments a pixel at a number of samples: the control's own estimator over
// a tracer that counts its calls (the continuation and the shadow rays apart), for a cost
// line beside a picture of the field read.
// Usage: control_segments [--roulette-from=N (default ROULETTE_FROM_DEFAULT, 3)] SCENE WIDTH HEIGHT SAMPLES
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <cstdlib>
#include <cstring>

#include "bolt/pathtracer/control.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "../common/camera_key.hpp"
#include "../common/arguments.hpp"
#include "../common/entry.hpp"

using namespace bolt;

namespace {

    struct Counting {
        const ControlTracer& tr;
        mutable std::atomic<long> segments{0};
        // The control's own calls, as the estimator makes them for the control (the branch's keyed number, the
        // weight the path carries for the roulette): each counted as one segment.
        PathEvent trace_camera(Vec3 o, Vec3 d, Real depth = TRANSMITTANCE, Real branch = 0.0,
                               Roulette* roulette = nullptr) const {
            segments += 1;
            return tr.trace_camera(o, d, depth, branch, roulette);
        }
        PathEvent trace_from(const PathEvent& from, Vec3 d, Real depth = TRANSMITTANCE, Real branch = 0.0,
                             Real carried = 0.0, Roulette* roulette = nullptr) const {
            segments += 1;
            return tr.trace_from(from, d, depth, branch, carried, roulette);
        }
        int roulette_from() const { return tr.roulette_from(); }
        PathEvent shadow_from(const PathEvent& from, Vec3 d, const LightPoint& to) const {
            segments += 1;
            return tr.shadow_from(from, d, to);
        }
        bool coplanar(int a, int b) const { return tr.coplanar(a, b); }
        Vec3 sample(const PathEvent& at, Vec2 u) const { return tr.sample(at, u); }
        Real response(const PathEvent& at, Vec3 toward) const { return tr.response(at, toward); }
        LightPoint light(Real u, Vec2 uv, Vec3 x) const { return tr.light(u, uv, x); }
        int cut() const { return tr.cut(); }
        Real total_light_area() const { return tr.total_light_area(); }
        bool is(const PathEvent& e, const LightPoint& l) const { return tr.is(e, l); }
        Colour environment() const { return tr.environment(); }
    };

}  // namespace

static int run(int argc, char** argv) {
    if (!bolt::setup::take_arguments(
            argc, argv,
            {"[--roulette-from=N] SCENE WIDTH HEIGHT SAMPLES [cam=...]", 4, {"cam"}, {"roulette-from"}, false},
            nullptr)) {
        return 2;
    }
    int roulette_from = ROULETTE_FROM_DEFAULT;
    {
        int kept = 1;
        for (int i = 1; i < argc; ++i) {
            if (std::strncmp(argv[i], "--roulette-from=", 16) == 0) {
                roulette_from = std::atoi(argv[i] + 16);
            } else {
                argv[kept++] = argv[i];
            }
        }
        argc = kept;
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
    ControlTracer control(scene);
    control.set_roulette_from(roulette_from);
    const Counting counting{control};
    const auto t0 = std::chrono::steady_clock::now();
    const Rendering r = render(counting, scene.camera, samples);
    const Real secs = std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    const Real pixels = static_cast<Real>(r.width) * r.height;
    const Real shadow = static_cast<Real>(r.stats.shadow_rays) / pixels;
    std::printf("control %s %dx%d %d spp: a pixel %.1f segments (%.1f of them shadow rays) per %d samples, %.1f a "
                "sample; %.1f s; the sharp chains' stop absorbed %.3e of the camera weight\n",
                scene.name.c_str(), r.width, r.height, samples, static_cast<Real>(counting.segments.load()) / pixels,
                shadow, samples, static_cast<Real>(counting.segments.load()) / (pixels * samples), secs,
                r.stats.cut / static_cast<Real>(r.stats.paths));
    return 0;
}

// A scene the path tracer refuses (what it does not read, a rule of the scene's data) ends the
// program with the sentence and the status 2.
int main(int argc, char** argv) {
    return bolt::setup::run_program(run, argc, argv);
}
