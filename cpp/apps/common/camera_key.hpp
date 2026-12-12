// The camera key of the programs that read a scene by name (`cam=ex,ey,ez,tx,ty,tz,fov[,v]`: the eye, the
// target and the field of view in degrees, horizontal or with a last `v` vertical, of a camera of our own,
// the world's y up, for a file with none) and the guard that lets no exception leave main.
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

#include "bolt/core/vec.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // Reads up to `most` numbers separated by commas from `text` into `out` (the places of numbers not given keep
    // their value); returns the position after the last number read, where a program may read what follows.
    inline const char* parse_numbers(const char* text, Real* out, int most) {
        const char* at = text;
        for (int k = 0; k < most; ++k) {
            char* end = nullptr;
            const Real value = static_cast<Real>(std::strtod(at, &end));
            if (end == at) {
                break;
            }
            out[k] = value;
            at = end;
            if (k + 1 < most && *at == ',') {
                ++at;
            } else if (k + 1 < most) {
                break;
            }
        }
        return at;
    }

    // Sets `scene.camera` from the key's text for a picture of width x height.
    inline void apply_camera_key(Scene& scene, const std::string& text, int width, int height) {
        Real v[7] = {0, 0, 0, 0, 0, 0, 60};
        const char* rest = parse_numbers(text.c_str(), v, 7);
        const char tail = (rest[0] == ',' && rest[1] != '\0') ? rest[1] : 'h';
        Camera cam;
        cam.eye = {v[0], v[1], v[2]};
        cam.forward = normalize(Vec3{v[3] - v[0], v[4] - v[1], v[5] - v[2]});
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
