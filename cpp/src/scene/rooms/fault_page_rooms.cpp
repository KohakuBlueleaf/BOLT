// The fault page's second group of scenes (docs/implementation.md 10.1): a glint, a patch of light, coloured
// balls close to a wall.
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

    // A rough metal ball (base colour .9, roughness .3) lit by a small lamp over a
    // diffuse floor: the glint of a non-smooth reflection.
    Scene scene_glint_ball(int width, int height) {
        Scene s;
        s.name = "glint_ball";
        RoomColours c;
        c.floor = c.back = c.left = c.right = c.front = c.ceiling = {0.6, 0.6, 0.6};
        add_room(s, -1.5, 1.5, 2.0, -1.5, 1.5, c, {lamp_at(0.5, -0.3, 0.04, 0.04, 300.0)});
        add_ball_of(s, "ball", {0.0, 0.0, 0.0}, 0.35, add_rough(s, {0.9, 0.9, 0.9}, 1.0, 0.3));
        s.camera = look_at_vertical({0.0, 1.0, 1.3}, {0.0, 0.3, 0.0}, 40.0, width, height);
        return s;
    }

    // A flat mirror (rho .9) turned to throw the light of a ceiling lamp onto the back
    // wall in a sharp patch: a screen under the ceiling keeps the lamp's own light off the
    // lower wall, and the room is dark, so the patch stands out.
    Scene scene_mirror_patch(int width, int height) {
        Scene s;
        s.name = "mirror_patch";
        RoomColours c;
        c.floor = c.left = c.right = c.front = c.ceiling = {0.15, 0.15, 0.15};
        c.back = {0.75, 0.75, 0.75};
        const Real lx = -0.5, lz = 0.4;
        add_room(s, -1.5, 1.5, 2.0, -1.5, 1.5, c, {lamp_at(lx, lz, 0.1, 0.1, 110.0)});
        add_part(s, "screen", {-1.5, 1.2, -0.25}, {1.5, 2.0, -0.2}, {0.5, 0.5, 0.5}, "xXyYzZ");
        const Vec3 centre{0.5, 0.9, 0.6}, lamp{lx, 2.0, lz}, target{0.3, 0.8, -1.5};
        const Vec3 n = normalize(normalize(lamp - centre) + normalize(target - centre));
        const Vec3 u = normalize(cross(n, Y)), v = cross(n, u);
        add_box(s, "mirror", centre, {u, v, n}, {0.25, 0.25, 0.01},
                add_mirror(s, {0.9, 0.9, 0.9}), 0);
        s.camera = look_at_vertical({1.2, 1.3, 1.3}, {0.0, 0.9, -0.6}, 60.0, width, height);
        return s;
    }

    // Red, green and blue diffuse balls 5 cm from a white wall: the outline of a coloured
    // ball against the wall.
    Scene scene_colour_balls_wall(int width, int height) {
        Scene s;
        s.name = "colour_balls_wall";
        RoomColours c;
        c.floor = c.left = c.right = c.front = c.ceiling = {0.6, 0.6, 0.6};
        c.back = {0.73, 0.73, 0.73};
        add_room(s, -1.5, 1.5, 2.0, -1.5, 1.5, c, {lamp_at(0.0, 0.2, 0.3, 0.3, 15.0)});
        const Real z = -1.5 + 0.05;
        add_ball(s, "red", Vec3{-0.7, 0.0, Real(z + 0.3)}, 0.3, {0.8, 0.1, 0.1});
        add_ball(s, "green", Vec3{0.0, 0.0, Real(z + 0.3)}, 0.3, {0.1, 0.6, 0.1});
        add_ball(s, "blue", Vec3{0.7, 0.0, Real(z + 0.3)}, 0.3, {0.1, 0.15, 0.75});
        s.camera = look_at_vertical({0.0, 0.9, 1.4}, {0.0, 0.35, -1.2}, 40.0, width, height);
        return s;
    }

}  // namespace bolt
