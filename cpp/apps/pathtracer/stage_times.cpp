// The time of each stage of a reference picture and the walk's count of segments and of
// primitive tests: reading the scene (a glTF file included), ownership, the cells (their
// trees), the world, and the walk with its segments a second.
// Usage: stage_times SCENE WIDTH HEIGHT SAMPLES
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/pathtracer/world.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "../common/camera_key.hpp"
#include "../common/arguments.hpp"
#include "../common/entry.hpp"

using namespace bolt;

namespace {

    using Clock = std::chrono::steady_clock;

    Real since(Clock::time_point t0) {
        return std::chrono::duration<Real>(Clock::now() - t0).count();
    }

    // The world's tracer with a count of its segments (the continuation and the shadow
    // lines).
    struct Counting {
        const World& w;
        mutable std::atomic<long> segments{0};
        PathEvent trace_camera(Vec3 o, Vec3 d, Real depth = TRANSMITTANCE) const {
            ++segments;
            return w.trace_camera(o, d, depth);
        }
        PathEvent trace_from(const PathEvent& from, Vec3 d,
                             Real depth = TRANSMITTANCE) const {
            ++segments;
            return w.trace_from(from, d, depth);
        }
        Vec3 sample(const PathEvent& at, Vec2 u) const { return w.sample(at, u); }
        Real response(const PathEvent& at, Vec3 toward) const {
            return w.response(at, toward);
        }
        LightPoint light(Real u, Vec2 uv, Vec3 x) const { return w.light(u, uv, x); }
        int cut() const { return w.cut(); }
        Real total_light_area() const { return w.total_light_area(); }
        bool is(const PathEvent& e, const LightPoint& l) const { return w.is(e, l); }
        Colour environment() const { return w.environment(); }
    };

}  // namespace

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
    auto t = Clock::now();
    Scene scene = load_scene(argv[1], std::atoi(argv[2]), std::atoi(argv[3]));
    if (!camera_key.empty()) {
        apply_camera_key(scene, camera_key, std::atoi(argv[2]), std::atoi(argv[3]));
    }
    std::printf("read the scene   %8.2f s  (%zu triangles, %zu regions)\n", since(t),
                scene.triangles.size(), scene.regions.size());
    t = Clock::now();
    const Ownership own = own_scene(scene);
    std::printf("own_scene        %8.2f s\n", since(t));
    t = Clock::now();
    auto cells = make_cells(scene, own);
    std::printf("make_cells       %8.2f s\n", since(t));
    t = Clock::now();
    const World world(scene, std::move(cells));
    std::printf("World            %8.2f s\n", since(t));
    guard::reset();
    t = Clock::now();
    const Counting counting{world};
    const Rendering r = render(counting, scene.camera, std::atoi(argv[4]));
    const Real secs = since(t);
    guard::flush();
    const Real segments = static_cast<Real>(counting.segments.load());
    const Real tests = static_cast<Real>(guard::inside() + guard::outside());
    std::printf("walk             %8.2f s  %.0f segments, %.0f segments/s, %.1f primitive "
                "tests a segment (%.0f in cells)\n",
                secs, segments, segments / secs, tests / segments,
                static_cast<Real>(guard::inside()));
    return r.width > 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(run, argc, argv);
}
