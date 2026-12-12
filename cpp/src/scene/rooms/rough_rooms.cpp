// The scenes of rough surfaces (docs/implementation.md 13.1).
#include "bolt/scene/scenes.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/scene/vertex_normals.hpp"
#include "bolt/core/numerics.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/regions.hpp"
#include "room_parts.hpp"

namespace bolt {

    using namespace room_detail;

    Scene scene_rough_row(int width, int height) {
        Scene s;
        s.name = "rough_row";
        RoomColours c;
        const Colour grey{0.5, 0.5, 0.5};
        c.left = SLATE;
        c.right = OCHRE;
        c.back = c.front = c.floor = c.ceiling = grey;
        add_room(s, -2.0, 2.0, 2.4, -1.5, 2.5, c,
                 {lamp_at(-0.4, 0.4, 0.5, 0.35, 10.0), lamp_at(1.1, -1.0, 0.05, 0.05, 60.0)});
        const Real rough[5] = {0.05, 0.15, 0.3, 0.5, 0.8};
        for (int k = 0; k < 5; ++k) {
            const Real x = -1.2 + 0.6 * k;
            add_ball_of(s, "metal_" + std::to_string(k), {x, 0.0, 0.2}, 0.25,
                        add_rough(s, {0.9, 0.9, 0.9}, 1.0, rough[k]));
            add_ball_of(s, "plastic_" + std::to_string(k), {x, 0.0, -0.6}, 0.25,
                        add_rough(s, {0.8, 0.12, 0.08}, 0.0, rough[k]));
        }
        shade_smooth(s, "metal_");
        shade_smooth(s, "plastic_");
        s.camera =
            look_at_vertical({0.0, 1.7, 2.4}, {0.0, 0.15, -0.2}, 40.0, width, height);
        return s;
    }

    Scene scene_glossy_gold(int width, int height) {
        Scene s;
        s.name = "glossy_gold";
        RoomColours c;
        const Colour base{0.73, 0.73, 0.73};
        c.left = RED;
        c.right = GREEN;
        c.back = c.front = c.floor = c.ceiling = base;
        add_room(s, -1.7, 1.7, 2.2, -1.3, 2.6, c, {lamp_at(0.0, 0.3, 0.3, 0.3, 15.0 / PI)});
        s.materials.push_back({{0.85, 0.85, 0.85}, {}, true});
        add_ball_of(s, "mirror", {-0.75, 0.0, -0.55}, 0.45,
                    static_cast<int>(s.materials.size()) - 1);
        add_ball_of(s, "gold", {0.95, 0.0, -0.6}, 0.35,
                    add_rough(s, {0.9, 0.65, 0.3}, 1.0, 0.2));
        add_ball(s, "blue", {-1.05, 0.0, 0.45}, 0.22, {0.08, 0.15, 0.75});
        shade_smooth(s, "mirror");
        shade_smooth(s, "gold");
        shade_smooth(s, "blue");
        s.camera =
            look_at_vertical({0.0, 1.15, 2.5}, {0.0, 0.45, -0.4}, 42.0, width, height);
        return s;
    }

    Scene scene_rough_furnace(int width, int height) {
        // The furnace room with Le = 1 and albedo 0 (every surface emits and none
        // reflects) and a rough ball resting on the floor: a point of the ball sees
        // radiance 1 from every direction above it, so it shows A(wo) (13.1).
        Scene s = scene_furnace(width, height, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0});
        s.name = "rough_furnace";
        // 32 x 64 facets: the control tests every triangle of a ball a ray may meet.
        add_ball_of(s, "ball", {2.0, 0.0, 2.2}, 0.8,
                    add_rough(s, {0.75, 0.3, 0.15}, 0.35, 0.4), 32, 64);
        s.camera = room_camera(width, height);
        return s;
    }

}  // namespace bolt
