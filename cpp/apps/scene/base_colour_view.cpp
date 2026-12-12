// The base colour of the surface seen at each pixel (base_colour of the nearest triangle
// along the pixel's centre ray): a picture of a scene's textures laid on its surfaces,
// with no lighting and not through the path tracer. Brute force over the triangles.
// Usage: base_colour_view SCENE WIDTH HEIGHT  (writes out/SCENE_base_colour.{npy,ppm}).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "bolt/io/npy.hpp"
#include "bolt/scene/base_colour.hpp"
#include "bolt/scene/scenes.hpp"
#include "../common/arguments.hpp"
#include "../common/entry.hpp"

using namespace bolt;

static int program_main(int argc, char** argv) {
    if (!bolt::setup::take_arguments(argc, argv, {"SCENE WIDTH HEIGHT", 3, {}, {}, false}, nullptr)) {
        return 2;
    }
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s SCENE WIDTH HEIGHT\n", argv[0]);
        return 2;
    }
    const int width = std::atoi(argv[2]), height = std::atoi(argv[3]);
    const Scene scene = scene_by_name(argv[1], width, height);
    const Camera& cam = scene.camera;
    std::vector<Real> rgb(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3, 0.0);
#pragma omp parallel for schedule(dynamic, 4)
    for (int j = 0; j < height; ++j) {
        for (int i = 0; i < width; ++i) {
            const Real sx = (2.0 * (i + 0.5) / width - 1.0) * cam.tan_half_x;
            const Real sy = (2.0 * (j + 0.5) / height - 1.0) * cam.tan_half_y;
            const Vec3 d = cam.forward + sx * cam.right - sy * cam.up;
            Real best = std::numeric_limits<Real>::max();
            int hit = -1;
            Vec3 w{};
            for (std::size_t k = 0; k < scene.triangles.size(); ++k) {
                const Triangle& t = scene.triangles[k];
                const Vec3 e1 = t.p[1] - t.p[0], e2 = t.p[2] - t.p[0];
                const Vec3 pv = cross(d, e2);
                const Real det = dot(e1, pv);
                if (det == 0.0) {
                    continue;
                }
                const Vec3 tv = cam.eye - t.p[0];
                const Real u = dot(tv, pv) / det;
                if (u < 0.0 || u > 1.0) {
                    continue;
                }
                const Vec3 qv = cross(tv, e1);
                const Real v = dot(d, qv) / det;
                if (v < 0.0 || u + v > 1.0) {
                    continue;
                }
                const Real dist = dot(e2, qv) / det;
                if (dist > 0.0 && dist < best) {
                    best = dist;
                    hit = static_cast<int>(k);
                    w = {Real(1.0 - u - v), u, v};
                }
            }
            if (hit >= 0) {
                const Colour c = base_colour(scene, hit, w);
                const std::size_t at =
                    (static_cast<std::size_t>(j) * static_cast<std::size_t>(width) +
                     static_cast<std::size_t>(i)) * 3;
                rgb[at] = c.x;
                rgb[at + 1] = c.y;
                rgb[at + 2] = c.z;
            }
        }
    }
    const std::string base = std::string(BOLT_OUT_DIR) + "/" + scene.name + "_base_colour";
    write_picture(base, width, height, rgb);
    std::printf("base_colour_view %s %dx%d -> %s.ppm\n", scene.name.c_str(), width, height,
                base.c_str());
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
