// The scenes of the smooth and the frosted dielectric (docs/implementation.md 13.2, 13.3).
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

        // Frosted glass (13.3): the same with a roughness.
        int add_frosted(Scene& s, Colour c, Real ior, Colour attenuation, Real roughness) {
            const int m = add_glass(s, c, ior, attenuation);
            s.materials[static_cast<std::size_t>(m)].roughness = roughness;
            return m;
        }

        // A slab of glass: the closed box (a mesh of its own, in its own region).
        void add_slab(Scene& s, const std::string& name, Vec3 centre, Vec3 half, int m) {
            add_box(s, name, centre, {X, Y, Z}, half, m, static_cast<int>(s.regions.size()));
        }

    }  // namespace

    Scene scene_glass_ball(int width, int height) {
        Scene s;
        s.name = "glass_ball";
        RoomColours c;
        const Colour base{0.7, 0.7, 0.7};
        c.left = SLATE;
        c.right = OCHRE;
        c.back = c.front = c.floor = c.ceiling = base;
        add_room(s, -1.7, 1.7, 2.2, -1.3, 2.6, c, {lamp_at(0.0, -0.1, 0.2, 0.2, 30.0)});
        add_ball_of(s, "glass", {0.0, 0.0, -0.1}, 0.5, add_glass(s, {0.97, 0.99, 0.97}, 1.5, {}));
        add_ball(s, "red", {-1.0, 0.0, 0.5}, 0.28, {0.7, 0.1, 0.08});
        add_ball(s, "blue", {1.05, 0.0, 0.35}, 0.25, {0.1, 0.2, 0.7});
        shade_smooth(s, "glass");
        shade_smooth(s, "red");
        shade_smooth(s, "blue");
        s.camera = look_at_vertical({0.0, 1.0, 2.5}, {0.0, 0.3, -0.2}, 42.0, width, height);
        return s;
    }

    Scene scene_glass_caustic(int width, int height) {
        // glass_ball with a lamp wide enough that the estimator resolves the bright spot.
        Scene s;
        s.name = "glass_caustic";
        RoomColours c;
        const Colour base{0.7, 0.7, 0.7};
        c.left = SLATE;
        c.right = OCHRE;
        c.back = c.front = c.floor = c.ceiling = base;
        add_room(s, -1.7, 1.7, 2.2, -1.3, 2.6, c, {lamp_at(0.0, -0.1, 0.5, 0.5, 6.0)});
        // 32 x 64 facets: the light tracer follows millions of particles through it.
        add_ball_of(s, "glass", {0.0, 0.0, -0.1}, 0.5, add_glass(s, {0.97, 0.99, 0.97}, 1.5, {}), 32, 64);
        shade_smooth(s, "glass");
        s.camera = look_at_vertical({0.0, 1.6, 1.9}, {0.0, 0.0, -0.1}, 42.0, width, height);
        return s;
    }

    Scene scene_glass_slab(int width, int height) {
        Scene s;
        s.name = "glass_slab";
        RoomColours c;
        const Colour base{0.7, 0.7, 0.7};
        c.left = SLATE;
        c.right = OCHRE;
        c.back = c.front = c.floor = c.ceiling = base;
        add_room(s, -1.8, 1.8, 2.2, -1.4, 2.6, c, {lamp_at(0.0, 0.5, 0.5, 0.5, 8.0)});
        add_part(s, "red_box", {-0.7, 0.0, -0.7}, {-0.1, 0.7, -0.1}, {0.7, 0.1, 0.08}, "xzXYZ");
        add_ball(s, "green", {0.55, 0.0, -0.6}, 0.35, {0.1, 0.55, 0.15});
        // A slab 0.3 thick that takes red and blue by Beer-Lambert (sigma 1.5, 0.1, 1.5).
        add_slab(s, "glass", {0.0, 0.55, 0.45}, {0.9, 0.5, 0.15},
                 add_glass(s, {0.98, 0.98, 0.98}, 1.5, {1.5, 0.1, 1.5}));
        s.camera = look_at_vertical({0.3, 1.0, 2.3}, {0.0, 0.5, -0.2}, 44.0, width, height);
        return s;
    }

    Scene scene_glass_furnace(int width, int height) {
        // The furnace room (every surface emits 1, none reflects) and a clear glass ball
        // on the floor: a point of it shows what 13.2 says.
        Scene s = scene_furnace(width, height, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0});
        s.name = "glass_furnace";
        // 32 x 64 facets: the control tests every triangle of a ball a ray may meet.
        add_ball_of(s, "glass", {2.0, 0.0, 2.2}, 0.8, add_glass(s, {0.9, 0.9, 0.9}, 1.5, {}), 32, 64);
        s.camera = room_camera(width, height);
        return s;
    }

    Scene scene_glass_slab_furnace(int width, int height) {
        // The same room and a slab of attenuating glass standing before the camera.
        Scene s = scene_furnace(width, height, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0});
        s.name = "glass_slab_furnace";
        add_slab(s, "slab", {2.0, 0.9, 2.0}, {0.9, 0.7, 0.15}, add_glass(s, {0.85, 0.85, 0.85}, 1.5, {0.5, 1.0, 2.0}));
        s.camera = room_camera(width, height);
        return s;
    }

    Scene scene_frosted_row(int width, int height) {
        // Three frosted balls (roughness 0.1, 0.3, 0.6) before a red box and a green
        // ball, under a ceiling panel.
        Scene s;
        s.name = "frosted_row";
        RoomColours c;
        const Colour base{0.7, 0.7, 0.7};
        c.left = SLATE;
        c.right = OCHRE;
        c.back = c.front = c.floor = c.ceiling = base;
        add_room(s, -2.0, 2.0, 2.4, -1.5, 2.5, c, {lamp_at(0.0, 0.2, 0.6, 0.4, 10.0)});
        add_part(s, "red_box", {-1.4, 0.0, -1.1}, {-0.8, 0.8, -0.5}, {0.7, 0.1, 0.08}, "xzXYZ");
        add_ball(s, "green", {0.9, 0.0, -1.0}, 0.45, {0.1, 0.55, 0.15});
        const Real rough[3] = {0.1, 0.3, 0.6};
        for (int k = 0; k < 3; ++k) {
            add_ball_of(s, "frosted_" + std::to_string(k), {Real(-0.9 + 0.9 * k), 0.0, 0.2}, 0.4,
                        add_frosted(s, {0.97, 0.99, 0.97}, 1.5, {}, rough[k]));
        }
        shade_smooth(s, "frosted_");
        shade_smooth(s, "green");
        s.camera = look_at_vertical({0.0, 1.0, 2.4}, {0.0, 0.4, -0.3}, 42.0, width, height);
        return s;
    }

    namespace {

        // The frosted slab's room with the slab's attenuation, its law (frosted of roughness 0.25, or the smooth
        // dielectric of the same body) and the gap between the slab and its region (0: the region is the slab's box,
        // its faces the slab's faces).
        Scene frosted_slab_variant(const std::string& name, Colour attenuation, bool frosted, Real gap, int width,
                                   int height, Real roughness = 0.25) {
            Scene s;
            s.name = name;
            RoomColours c;
            const Colour base{0.7, 0.7, 0.7};
            c.left = SLATE;
            c.right = OCHRE;
            c.back = c.front = c.floor = c.ceiling = base;
            add_room(s, -1.8, 1.8, 2.2, -1.4, 2.6, c, {lamp_at(0.0, 0.5, 0.5, 0.5, 8.0)});
            add_part(s, "red_box", {-0.7, 0.0, -0.7}, {-0.1, 0.7, -0.1}, {0.7, 0.1, 0.08}, "xzXYZ");
            add_ball(s, "green", {0.55, 0.0, -0.6}, 0.35, {0.1, 0.55, 0.15});
            const int m = frosted ? add_frosted(s, {0.98, 0.98, 0.98}, 1.5, attenuation, roughness)
                                  : add_glass(s, {0.98, 0.98, 0.98}, 1.5, attenuation);
            const Vec3 centre{0.0, 0.55, 0.45}, half{0.9, 0.5, 0.15};
            if (gap > 0.0) {
                // The slab (a closed mesh) inside a region a gap larger on every side: no face of the region is a face
                // of the slab.
                const Region body{"frosted", centre, {X, Y, Z}, half};
                for (int f = 0; f < Region::FACES; ++f) {
                    const RegionFace face = body.face(f);
                    add_quad(s, face.origin, face.eu, face.ev, face.normal, m, static_cast<int>(s.regions.size()));
                }
                s.regions.push_back(Region{"frosted", centre, {X, Y, Z}, half + Vec3{gap, gap, gap}});
            } else {
                add_slab(s, "frosted", centre, half, m);
            }
            s.camera = look_at_vertical({0.3, 1.0, 2.3}, {0.0, 0.5, -0.2}, 44.0, width, height);
            return s;
        }

    }  // namespace

    Scene scene_frosted_slab(int width, int height) {
        // glass_slab with a frosted slab (roughness 0.25, tinted a little).
        return frosted_slab_variant("frosted_slab", {0.6, 0.2, 0.6}, true, 0.0, width, height);
    }

    Scene scene_frosted_slab_clear(int width, int height) {
        // frosted_slab with no attenuation: the same body and law, no volume.
        return frosted_slab_variant("frosted_slab_clear", {}, true, 0.0, width, height);
    }

    Scene scene_frosted_slab_smooth(int width, int height) {
        // frosted_slab with the smooth dielectric of the same body and attenuation.
        return frosted_slab_variant("frosted_slab_smooth", {0.6, 0.2, 0.6}, false, 0.0, width, height);
    }

    Scene scene_frosted_slab_inset(int width, int height) {
        // frosted_slab with the slab 3 cm inside its region on every side: no face of the region is a face of the slab.
        return frosted_slab_variant("frosted_slab_inset", {0.6, 0.2, 0.6}, true, 0.03, width, height);
    }

    Scene scene_frosted_slab_narrow(int width, int height) {
        // frosted_slab with roughness 0.05: a lobe narrower than a direction square, every line of the response a first
        // ray.
        return frosted_slab_variant("frosted_slab_narrow", {0.6, 0.2, 0.6}, true, 0.0, width, height, 0.05);
    }

    Scene scene_frosted_furnace(int width, int height) {
        // The furnace room (every surface emits 1, none reflects) and a frosted ball of
        // base colour 0.9: no pixel is above what the smooth ball shows.
        Scene s = scene_furnace(width, height, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0});
        s.name = "frosted_furnace";
        add_ball_of(s, "frosted", {2.0, 0.0, 2.2}, 0.8, add_frosted(s, {0.9, 0.9, 0.9}, 1.5, {}, 0.3), 32, 64);
        s.camera = room_camera(width, height);
        return s;
    }

}  // namespace bolt
