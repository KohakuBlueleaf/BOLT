// The kit's scenes lit by lamps with no geometry or by an area lamp: a point light, a spot, a sun through a window,
// a sky map, a constant environment.
#include "bolt/scene/kit_scenes.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include "bolt/core/squares.hpp"
#include "bolt/scene/gltf.hpp"
#include "bolt/scene/scenes.hpp"
#include "kit.hpp"
#include "complex/kit_complex.hpp"
#include "kit_gltf.hpp"
#include "kit_scene_parts.hpp"

namespace bolt {

    using namespace kit_detail;
    using namespace kit_scene_detail;

    namespace kit_scene_detail {

        // The dark stage (no ceiling panel) with the diffuse trio, lit by an area lamp: a
        // rectangle 0.7 x 0.7 at y = 2.3 facing down, radiance 10 x (1 .95 .88), in a thin
        // cell of its own.
        Scene light_rect(int w, int h) {
            Kit k("light_rect");
            stage(k, true, false);
            trio(k);
            k.quad({-0.35, 2.3, -0.35}, 0.7 * X, 0.7 * Z, -1.0 * Y,
                   k.emissive({1.0, 0.95, 0.88}, 10.0), -1);
            k.region("area_lamp", {-0.35, 2.28, -0.35}, {0.35, 2.32, 0.35});
            stage_camera(k, w, h);
            return k.scene;
        }

        // The stage lit by lamps with no geometry (docs/implementation.md 1.3), none of them a
        // surface: the dark stage and the trio under a point light, a spot, a sun through a
        // window, a sky map.
        Scene point_room(int w, int h) {
            Kit k("point_room");
            stage(k, true, false);
            trio(k);
            k.scene.points.push_back({vec(0.0, 2.2, 0.3), {8.0, 7.6, 7.04}});
            stage_camera(k, w, h);
            return k.scene;
        }

        // A spot at the ceiling pointing straight down: intensity 12 x (1 .95 .88), full
        // inside 0.25 rad, falling to nothing at 0.6.
        Scene spot_room(int w, int h) {
            Kit k("spot_room");
            stage(k, true, false);
            trio(k);
            k.scene.spots.push_back({vec(0.0, 2.4, -0.1), -1.0 * Y, 0.25, 0.6, {12.0, 11.4, 10.56}});
            stage_camera(k, w, h);
            return k.scene;
        }

        // The point light's stage with a box of fog on the floor under it (optical thickness 1
        // across it, albedo .9): the light's lines cross a medium before they meet a surface.
        Scene point_fog(int w, int h) {
            Kit k("point_fog");
            stage(k, true, false);
            trio(k);
            k.fog("fog", {-0.5, 0.0, -0.3}, {0.5, 1.4, 0.7}, 1.0, {0.9, 0.9, 0.9}, 0.0);
            // The ball stands across the fog's boundary plane z = -0.3 (its centre lies in it).
            // Its region is cut there: the dry cell holds the ball's part behind the plane, the
            // fog's cell the part in front of it (inside the fog), so that every point of the
            // ball has one owner. Neither is moved. The cut section (x within the ball
            // region's +-(0.33 + margin), y from 0 to 0.66 + margin) lies within the fog's
            // x in (-0.5, 0.5), y in (0, 1.4): the section is a face shared by the two cells
            // (the dry cell's face, whole, against the fog's face z = -0.3, a part of it). No
            // surface lies in the plane, so nothing is owned by the coplanar section.
            for (Region& r : k.scene.regions) {
                if (r.name == "ball") {
                    const Real lo_z = r.centre.z - r.half.z, cut_z = SLOT_Z;
                    r.centre.z = 0.5 * (lo_z + cut_z);
                    r.half.z = 0.5 * (cut_z - lo_z);
                }
            }
            k.scene.points.push_back({vec(0.0, 2.2, 0.3), {8.0, 7.6, 7.04}});
            stage_camera(k, w, h);
            return k.scene;
        }

        // A room (the stage's walls) whose left wall is cut into slabs around a window
        // (z in (-0.6, 0.6), y in (0.8, 1.9)), the sun outside travelling in +x, down and
        // a little back: irradiance 3 x (1 .95 .88), an angular half size of 0.02 rad.
        Scene sun_room(int w, int h) {
            Kit k("sun_room");
            const int grey = k.diffuse({0.7, 0.7, 0.7});
            k.slab("floor", {-1.6, -0.1, -1.6}, {1.6, 0.0, 2.2}, grey);
            k.slab("back", {-1.6, 0.0, -1.6}, {1.6, 2.5, -1.5}, grey);
            k.slab("right", {1.5, 0.0, -1.5}, {1.6, 2.5, 1.5}, k.diffuse({0.12, 0.45, 0.12}));
            k.slab("ceiling", {-1.6, 2.5, -1.6}, {1.6, 2.6, 1.5}, grey);
            k.wall("left", {-1.6, 0.0, -1.5}, {-1.5, 2.5, 1.5}, 2, {{-0.6, 0.6, 0.8, 1.9}},
                   k.diffuse({0.63, 0.08, 0.06}));
            const std::size_t first = k.mark();
            k.solid(vec(0.1 - 0.3, 0.0, -0.3), vec(0.1 + 0.3, 0.6, 0.3), k.diffuse({0.75, 0.45, 0.15}));
            k.object("box", first, true);
            const Vec3 d = normalize(vec(1.0, -0.7, -0.25));
            k.scene.directionals.push_back({d, {3.0, 2.85, 2.64}, 0.02});
            stage_camera(k, w, h);
            return k.scene;
        }

        // The floor and the trio under a sky map of 64 x 32 pixels: a blue zenith fading to
        // a pale horizon, a brown ground below it, and a sun glow (radiance 6 5 3.5 within
        // 0.18 rad of the direction (-.5, .55, -.65)).
        Scene sky_room(int w, int h) {
            Kit k("sky_room");
            stage(k, false, false);
            trio(k);
            const int W = 64, H = 32;
            const Vec3 sun = normalize(vec(-0.5, 0.55, -0.65));
            k.scene.sky.width = W;
            k.scene.sky.height = H;
            for (int j = 0; j < H; ++j) {
                for (int i = 0; i < W; ++i) {
                    const Real th = PI * (j + 0.5) / H, ph = 2.0 * PI * (i + 0.5) / W;
                    const Vec3 d = vec(std::sin(th) * std::cos(ph), std::cos(th), std::sin(th) * std::sin(ph));
                    Rgb c;
                    if (d.y >= 0.0) {
                        c = mix({0.8, 0.85, 0.9}, {0.2, 0.4, 0.85}, std::sqrt(d.y));
                    } else {
                        c = {0.25, 0.22, 0.2};
                    }
                    if (dot(d, sun) > std::cos(0.18)) {
                        c = {6.0, 5.0, 3.5};
                    }
                    k.scene.sky.rgb.push_back(c.r);
                    k.scene.sky.rgb.push_back(c.g);
                    k.scene.sky.rgb.push_back(c.b);
                }
            }
            k.camera({0.0, 1.6, 4.4}, {0.0, 0.4, -0.3}, 34.0, w, h);
            return k.scene;
        }

        // The floor alone and the trio under a constant environment.
        Scene env_constant(int w, int h) {
            Kit k("env_constant");
            stage(k, false, false);
            trio(k);
            k.camera({0.0, 1.6, 4.4}, {0.0, 0.4, -0.3}, 34.0, w, h);
            k.scene.environment = {0.55, 0.65, 0.85};
            return k.scene;
        }

    }  // namespace kit_scene_detail

}  // namespace bolt
