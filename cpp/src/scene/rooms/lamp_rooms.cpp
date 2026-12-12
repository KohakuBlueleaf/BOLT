// The second set of docs/implementation.md section 10: rooms of slab regions, every object a tight
// region of its own, every lamp a rectangle lying in the ceiling's inner face.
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

    namespace {

        constexpr Colour BRIGHT{0.85, 0.85, 0.85};

        constexpr Colour TEAL{0.08, 0.42, 0.45}, ORANGE{0.8, 0.38, 0.08};

        constexpr Colour SKY{0.35, 0.55, 0.78};

    }  // namespace

    Scene scene_big_lamp(int width, int height) {
        Scene s;
        s.name = "big_lamp";
        RoomColours c;
        c.left = SLATE;
        c.right = OCHRE;
        add_room(s, -1.8, 1.8, 2.3, -1.4, 2.2, c, {lamp_at(0.0, 0.4, 1.55, 1.6, 2.2)});
        add_part(s, "crate", {-0.85, 0.0, -0.6}, {-0.25, 0.6, 0.0}, BRIGHT, "xzXYZ");
        add_ball(s, "ball", {0.55, 0.0, -0.2}, 0.35, BRIGHT);
        s.camera =
            look_at_vertical({0.0, 1.1, 2.05}, {0.0, 0.55, -0.4}, 44.0, width, height);
        return s;
    }

    Scene scene_small_lamp(int width, int height) {
        Scene s;
        s.name = "small_lamp";
        RoomColours c;
        c.right = TEAL;
        c.back = CREAM;
        add_room(s, -1.8, 1.8, 2.3, -1.4, 2.2, c,
                 {lamp_at(-0.7, 0.3, 0.04, 0.04, 600.0)});
        add_part(s, "crate", {-0.2, 0.0, -0.75}, {0.3, 0.7, -0.25}, BRIGHT, "xzXYZ");
        add_ball(s, "ball", {0.75, 0.0, 0.25}, 0.3, BRIGHT);
        s.camera = look_at_vertical({0.2, 1.15, 2.05}, {0.35, 0.35, -0.35}, 42.0, width,
                                    height);
        return s;
    }

    Scene scene_two_lamps(int width, int height) {
        Scene s;
        s.name = "two_lamps";
        const Colour grey{0.45, 0.45, 0.47};
        RoomColours c{grey, grey, {0.2, 0.32, 0.5}, grey, PLAIN, grey};
        add_room(s, -2.0, 2.0, 2.3, -1.3, 2.2, c,
                 {lamp_at(-1.3, -0.1, 0.06, 0.06, 160.0),
                  lamp_at(1.3, -0.1, 0.06, 0.06, 160.0)});
        add_part(s, "pillar", {-0.12, 0.0, -0.42}, {0.12, 1.1, -0.18}, BRIGHT, "xzXYZ");
        s.camera =
            look_at_vertical({0.0, 1.35, 2.05}, {0.0, 0.45, -0.3}, 46.0, width, height);
        return s;
    }

    Scene scene_steps(int width, int height) {
        Scene s;
        s.name = "steps";
        RoomColours c;
        c.right = ROSE;
        c.back = CREAM;
        add_room(s, -1.8, 1.8, 2.3, -1.4, 2.2, c,
                 {lamp_at(-0.5, 0.6, 0.25, 0.25, 18.0)});
        add_part(s, "step1", {-1.0, 0.0, -0.9}, {1.0, 0.25, -0.1}, BRIGHT, "xzXYZ");
        add_part(s, "step2", {-0.4, 0.25, -0.9}, {1.0, 0.5, -0.3}, BRIGHT, "xzXYZ");
        add_part(s, "step3", {0.2, 0.5, -0.9}, {1.0, 0.75, -0.5}, BRIGHT, "xzXYZ");
        add_part(s, "slab", {-0.3, 0.75, -0.9}, {1.0, 0.82, -0.45}, {0.55, 0.42, 0.3},
                 "xXyYzZ");
        s.camera = look_at_vertical({-0.6, 1.25, 1.95}, {0.15, 0.4, -0.5}, 42.0, width,
                                    height);
        return s;
    }

    Scene scene_slit(int width, int height) {
        Scene s;
        s.name = "slit";
        const Real x0 = -1.9, x1 = 1.9, y1 = 2.4, za = -0.65, zb = -0.55;
        RoomColours c;
        c.left = SKY;
        c.right = CREAM;
        add_room(s, x0, x1, y1, -2.0, 2.2, c, {lamp_at(0.0, -1.3, 0.05, 0.35, 150.0)});
        add_part(s, "wall_left", {x0, 0.0, za}, {-0.06, y1, zb}, PLAIN, "XzZ");
        add_part(s, "wall_right", {0.06, 0.0, za}, {x1, y1, zb}, PLAIN, "xzZ");
        s.camera = look_at_vertical({1.3, 1.1, 2.05}, {-0.25, 0.45, -0.35}, 50.0, width,
                                    height);
        return s;
    }

    Scene scene_three_rooms(int width, int height) {
        Scene s;
        s.name = "three_rooms";
        const Real x0 = -1.6, x1 = 1.6, y1 = 2.2;
        add_room(s, x0, x1, y1, -6.0, 2.0, RoomColours{},
                 {lamp_at(0.0, -5.0, 0.3, 0.3, 25.0)});
        const Colour colours[2] = {CREAM, OCHRE};
        const Real centres[2] = {-1.3, -3.9};
        for (int k = 0; k < 2; ++k) {
            const Real z0 = centres[k] - 0.06, z1 = centres[k] + 0.06;
            const std::string n = "door_wall_" + std::to_string(k);
            add_part(s, n + "_a", {x0, 0.0, z0}, {-0.45, y1, z1}, colours[k], "zZX");
            add_part(s, n + "_b", {0.45, 0.0, z0}, {x1, y1, z1}, colours[k], "zZx");
            add_part(s, n + "_top", {-0.45, 1.9, z0}, {0.45, y1, z1}, colours[k],
                     "zZy");
        }
        s.camera =
            look_at_vertical({0.5, 1.2, 1.85}, {0.0, 0.9, -4.0}, 44.0, width, height);
        return s;
    }

    Scene scene_two_boxes(int width, int height) {
        Scene s;
        s.name = "two_boxes";
        RoomColours c;
        c.left = RED;
        c.right = GREEN;
        add_room(s, -1.8, 1.8, 2.4, -1.4, 2.4, c,
                 {lamp_at(0.0, 0.1, 0.35, 0.35, 14.0)});
        add_part(s, "tall", {-0.95, 0.0, -0.95}, {-0.3, 1.35, -0.3}, BRIGHT, "xzXYZ");
        add_part(s, "short", {0.25, 0.0, -0.15}, {0.95, 0.65, 0.55}, BRIGHT, "xzXYZ");
        s.camera =
            look_at_vertical({0.0, 1.15, 2.3}, {0.0, 0.8, -1.4}, 46.0, width, height);
        return s;
    }

    Scene scene_enclosure(int width, int height) {
        Scene s;
        s.name = "enclosure";
        RoomColours c;
        c.left = TEAL;
        c.right = TEAL;
        c.floor = CREAM;
        add_room(s, -1.8, 1.8, 2.3, -1.4, 2.2, c, {lamp_at(0.0, 0.2, 0.3, 0.3, 18.0)});
        const Real xa = -0.55, xb = 0.55, ya = 0.0, yb = 0.8, za = -0.75, zb = 0.05,
                   t = 0.04;
        add_part(s, "bottom", {xa, ya, za}, {xb, ya + t, zb}, ORANGE, "xzXYZ");
        add_part(s, "top", {xa, yb - t, za}, {xb, yb, zb}, ORANGE, "xXyYzZ");
        add_part(s, "back", {xa, ya + t, za}, {xb, yb - t, za + t}, ORANGE, "xXzZ");
        add_part(s, "left", {xa, ya + t, za + t}, {xa + t, yb - t, zb}, ORANGE, "xXZ");
        add_part(s, "right", {xb - t, ya + t, za + t}, {xb, yb - t, zb}, ORANGE, "xXZ");
        add_ball(s, "ball", {0.0, ya + t, -0.33}, 0.25, BRIGHT);
        s.camera =
            look_at_vertical({0.0, 0.85, 2.05}, {0.0, 0.4, -0.3}, 40.0, width, height);
        return s;
    }

    Scene scene_emitting_box(int width, int height) {
        Scene s;
        s.name = "emitting_box";
        const RoomMaterials m = room_materials(s);
        add_room_slabs(s, W, H, D);
        add_floor_and_walls(s, W, H, D, m);
        add_ceiling(s, W, H, D, m.ceiling, 0.0, 0.0, 0.0, 0.0);
        // The box of scene box, its five visible faces emitting; its bottom (sealed on
        // the floor) only reflects.
        const Region r{"box", {1.2, 0.6, 2.2}, {X, Y, Z}, {0.5, 0.6, 0.45}};
        const int lit = add_material(s, {0.45, 0.50, 0.68}, {2.0, 2.0, 2.0});
        const int dark = add_material(s, {0.45, 0.50, 0.68});
        for (int f = 0; f < Region::FACES; ++f) {
            const RegionFace face = r.face(f);
            add_quad(s, face.origin, face.eu, face.ev, face.normal, f == 2 ? dark : lit,
                     0);
        }
        s.regions.push_back(r);
        s.camera = room_camera(width, height);
        return s;
    }

    Scene scene_open_sky(int width, int height) {
        Scene s;
        s.name = "open_sky";
        const RoomMaterials m = room_materials(s);
        add_room_slabs(s, W, H, D);
        s.regions.erase(s.regions.begin() + 1);  // no ceiling slab
        add_floor_and_walls(s, W, H, D, m);
        const int b = add_material(s, {0.45, 0.50, 0.68});
        add_box(s, "box", {1.2, 0.6, 2.2}, {X, Y, Z}, {0.5, 0.6, 0.45}, b, 0);
        s.environment = {1.0, 1.0, 1.0};
        s.camera = room_camera(width, height);
        return s;
    }

}  // namespace bolt
