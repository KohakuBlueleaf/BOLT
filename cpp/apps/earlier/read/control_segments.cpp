// The control's segments a pixel at a number of samples: the control's own estimator over
// a tracer that counts its calls (the continuation and the shadow rays apart), for a cost
// line beside a picture of the field read.
// Usage: control_segments SCENE WIDTH HEIGHT SAMPLES
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <cstdlib>

#include "bolt/earlier/read/control.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    struct Counting {
        const ControlTracer& tr;
        mutable std::atomic<long> segments{0};
        PathEvent trace_camera(Vec3 o, Vec3 d, Real depth = TRANSMITTANCE) const {
            segments += 1;
            return tr.trace_camera(o, d, depth);
        }
        PathEvent trace_from(const PathEvent& from, Vec3 d,
                             Real depth = TRANSMITTANCE) const {
            segments += 1;
            return tr.trace_from(from, d, depth);
        }
        Vec3 sample(const PathEvent& at, Vec2 u) const { return tr.sample(at, u); }
        Real response(const PathEvent& at, Vec3 toward) const {
            return tr.response(at, toward);
        }
        LightPoint light(double u, Vec2 uv, Vec3 x) const { return tr.light(u, uv, x); }
        int cut() const { return tr.cut(); }
        double total_light_area() const { return tr.total_light_area(); }
        bool is(const PathEvent& e, const LightPoint& l) const { return tr.is(e, l); }
        Colour environment() const { return tr.environment(); }
    };

}  // namespace

static int run(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s SCENE WIDTH HEIGHT SAMPLES\n", argv[0]);
        return 2;
    }
    const Scene scene = scene_by_name(argv[1], std::atoi(argv[2]), std::atoi(argv[3]));
    const int samples = std::atoi(argv[4]);
    const ControlTracer control(scene);
    const Counting counting{control};
    const auto t0 = std::chrono::steady_clock::now();
    const Rendering r = render(counting, scene.camera, samples);
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double pixels = static_cast<double>(r.width) * r.height;
    const double shadow = static_cast<double>(r.stats.shadow_rays) / pixels;
    std::printf("control %s %dx%d %d spp: a pixel %.1f segments (%.1f of them shadow rays); "
                "%.1f s\n",
                scene.name.c_str(), r.width, r.height, samples,
                static_cast<double>(counting.segments.load()) / pixels, shadow, secs);
    return 0;
}

// A scene the path tracer refuses (what it does not read, a rule of the scene's data) ends the
// program with the sentence and the status 2.
int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
}
