// The path tracer's own picture of the scenes the hand-written arrangements are held
// to (a program that knows nothing of unified cells): the scene room, mirror_wall, the
// room with the right wall black (room_zero_field), with both side walls alike
// (room_twice), the room under a constant environment, which is the scene open_sky
// without its box (room_env), and the scene fog with its medium made isotropic
// (room_fog; traced by the control, the one tracer with media).
// Usage: reference_variants [--numerics=FILE] NAME WIDTH HEIGHT SAMPLES  (writes
// out/NAME_pathtracer_SAMPLES.{npy,ppm,numerics} and ..._error.npy, linear, height x
// width x 3).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include <vector>

#include "bolt/pathtracer/control.hpp"
#include "bolt/pathtracer/world.hpp"
#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "../../common/arguments.hpp"

using namespace bolt;

static int run(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (!bolt::setup::take_arguments(argc, argv, {"NAME WIDTH HEIGHT SAMPLES", 4, {}}, nullptr)) {
        return 2;
    }
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s NAME WIDTH HEIGHT SAMPLES\n", argv[0]);
        return 2;
    }
    const std::string name = argv[1];
    const int w = std::atoi(argv[2]), h = std::atoi(argv[3]);
    const int samples = std::atoi(argv[4]);
    const auto t0 = std::chrono::steady_clock::now();
    Rendering r;
    if (name == "room_fog") {
        Scene scene = scene_by_name("fog", w, h);
        scene.media[0].g = 0.0;
        const ControlTracer tracer(scene);
        r = render(tracer, scene.camera, samples);
    } else {
        Scene scene;
        if (name == "room" || name == "mirror_wall") {
            scene = scene_by_name(name, w, h);
        } else if (name == "room_zero_field") {
            scene = scene_by_name("room", w, h);
            scene.materials[3].rho = Colour{};
        } else if (name == "room_twice") {
            scene = scene_by_name("room", w, h);
            scene.materials[3].rho = scene.materials[2].rho;
        } else if (name == "room_env") {
            scene = scene_by_name("open_sky", w, h);
            scene.regions.pop_back();
            std::vector<Triangle> kept;
            for (const Triangle& t : scene.triangles) {
                if (t.mesh != 0) {
                    kept.push_back(t);
                }
            }
            scene.triangles = kept;
        } else {
            // Any other name: the scene of that name (an unknown one throws with the known names).
            scene = load_scene(name, w, h);
        }
        const World world(scene, make_cells(scene, own_scene(scene)));
        guard::reset();
        r = render(world, scene.camera, samples);
    }
    const Real secs =
        std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    const std::string base = std::string(BOLT_OUT_DIR) + "/" + name + "_pathtracer_" +
                             std::to_string(samples);
    write_picture(base, r.width, r.height, r.mean);
    const std::vector<std::size_t> shape{static_cast<std::size_t>(r.height),
                                         static_cast<std::size_t>(r.width), 3};
    write_npy(base + "_error.npy", r.error, shape);
    Real mean = 0.0;
    for (const Real v : r.mean) {
        mean += v;
    }
    std::printf("path tracer %s %dx%d %d spp: mean pixel %.6f; %.1f s -> %s.npy\n",
                name.c_str(), w, h, samples, mean / static_cast<Real>(r.mean.size()),
                secs, base.c_str());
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
