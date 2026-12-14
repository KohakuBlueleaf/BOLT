// The control's segments a pixel at a number of samples: the control's own estimator over
// a tracer that counts its calls (the continuation and the shadow rays apart), for a cost
// line beside a picture of the field read.
// Usage: control_segments [--roulette-from=N (default ROULETTE_FROM_DEFAULT, 3)] SCENE WIDTH HEIGHT SAMPLES
#include <omp.h>
#include <vector>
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

    struct Worker {
        ControlCounts camera, bounce, shadow;
    };

    // Inherit the control's full estimator interface, including its material laws and lamps.
    // Only the entry points that launch searches need to select a counter.
    struct Counting : ControlTracer {
        using ControlTracer::ControlTracer;
        mutable std::vector<Worker> workers{static_cast<std::size_t>(omp_get_max_threads())};
        Worker& local() const { return workers[static_cast<std::size_t>(omp_get_thread_num())]; }

        ControlCounts sum(ControlCounts Worker::* member) const {
            ControlCounts total;
            for (const auto& worker : workers) {
                const auto& c = worker.*member;
                total.requests += c.requests;
                total.traces += c.traces;
                total.nodes += c.nodes;
                total.tests += c.tests;
            }
            return total;
        }

        PathEvent trace_camera(Vec3 o, Vec3 d, Real depth = TRANSMITTANCE, Real branch = 0.0,
                               Roulette* roulette = nullptr) const {
            return ControlTracer::trace_camera(o, d, depth, branch, roulette, &local().camera);
        }
        PathEvent trace_from(const PathEvent& from, Vec3 d, Real depth = TRANSMITTANCE, Real branch = 0.0,
                             Real carried = 0.0, Roulette* roulette = nullptr) const {
            return ControlTracer::trace_from(from, d, depth, branch, carried, roulette, &local().bounce);
        }
        PathEvent shadow_from(const PathEvent& from, Vec3 d, const LightPoint& to) const {
            return ControlTracer::shadow_from(from, d, to, &local().shadow);
        }
        Colour unoccluded(const PathEvent& from, Vec3 d, Real t_max) const {
            return ControlTracer::unoccluded(from, d, t_max, &local().shadow);
        }
    };

    void print_counts(const char* kind, const ControlCounts& c) {
        std::printf("PT_COUNTS kind=%s requests=%lld traces=%lld nodes=%lld tests=%lld\n", kind, c.requests, c.traces,
                    c.nodes, c.tests);
    }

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
    Counting counting(scene);
    counting.set_roulette_from(roulette_from);
    const auto t0 = std::chrono::steady_clock::now();
    const Rendering r = render(counting, scene.camera, samples);
    const Real secs = std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    const auto camera = counting.sum(&Worker::camera);
    const auto bounce = counting.sum(&Worker::bounce);
    const auto shadows = counting.sum(&Worker::shadow);
    const auto segments = camera.requests + bounce.requests + shadows.requests;
    const Real pixels = static_cast<Real>(r.width) * r.height;
    const Real shadow = static_cast<Real>(r.stats.shadow_rays) / pixels;
    std::printf("control %s %dx%d %d spp: a pixel %.1f segments (%.1f of them shadow rays) per %d samples, %.1f a "
                "sample; %.1f s; the sharp chains' stop absorbed %.3e of the camera weight\n",
                scene.name.c_str(), r.width, r.height, samples, static_cast<Real>(segments) / pixels, shadow, samples,
                static_cast<Real>(segments) / (pixels * samples), secs, r.stats.cut / static_cast<Real>(r.stats.paths));
    print_counts("camera", camera);
    print_counts("bounce", bounce);
    print_counts("shadow", shadows);
    return 0;
}

// A scene the path tracer refuses (what it does not read, a rule of the scene's data) ends the
// program with the sentence and the status 2.
int main(int argc, char** argv) {
    return bolt::setup::run_program(run, argc, argv);
}
