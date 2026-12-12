// The camera key of the programs that read a scene by name (`cam=ex,ey,ez,tx,ty,tz,fov[,v]`: the eye, the
// target and the field of view in degrees, horizontal or with a last `v` vertical, of a camera of our own,
// the world's y up, for a file with none) and the guard that lets no exception leave main.
#pragma once

#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

#include "bolt/core/vec.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // Sets `scene.camera` from the key's text for a picture of width x height.
    inline void apply_camera_key(Scene& scene, const std::string& text, int width, int height) {
        double v[7] = {0, 0, 0, 0, 0, 0, 60};
        char tail = 'h';
        std::sscanf(text.c_str(), "%lf,%lf,%lf,%lf,%lf,%lf,%lf,%c", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5],
                    &v[6], &tail);
        Camera cam;
        cam.eye = {static_cast<Real>(v[0]), static_cast<Real>(v[1]), static_cast<Real>(v[2])};
        cam.forward = normalize(Vec3{static_cast<Real>(v[3] - v[0]), static_cast<Real>(v[4] - v[1]),
                                     static_cast<Real>(v[5] - v[2])});
        cam.right = normalize(cross(cam.forward, Vec3{0.0, 1.0, 0.0}));
        cam.up = cross(cam.right, cam.forward);
        const Real t = std::tan(0.5 * v[6] * 3.14159265358979323846 / 180.0);
        cam.width = width;
        cam.height = height;
        cam.tan_half_x = tail == 'v' ? t * width / height : t;
        cam.tan_half_y = cam.tan_half_x * height / width;
        scene.camera = cam;
    }

    // Takes the argument `cam=...` out of argv (argc is reduced) and returns its text ("" if none).
    inline std::string take_camera_key(int& argc, char** argv) {
        std::string text;
        int kept = 1;
        for (int i = 1; i < argc; ++i) {
            if (std::strncmp(argv[i], "cam=", 4) == 0) {
                text = argv[i] + 4;
            } else {
                argv[kept++] = argv[i];
            }
        }
        argc = kept;
        return text;
    }

    // run(argc, argv) with every exception turned into one line on the error stream and the status 2.
    inline int guarded_main(int (*run)(int, char**), int argc, char** argv) {
        try {
            return run(argc, argv);
        } catch (const std::exception& e) {
            std::fflush(stdout);
            std::fprintf(stderr, "%s\n", e.what());
            return 2;
        }
    }

}  // namespace bolt
