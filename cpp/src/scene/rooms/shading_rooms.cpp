// The scenes of shading normals and of a ball of one material held on its own (docs/implementation.md 13.4).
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

        // A closed cylinder (a mesh of its own, in its tight region) standing on `bottom`, the
        // axis along y, `sides` sides; with `smooth` its side has vertex normals (13.4), its
        // caps stay flat.
        void add_cylinder(Scene& s, const std::string& name, Vec3 bottom, Real radius,
                          Real height, int m, int sides, bool smooth) {
            const int mesh = static_cast<int>(s.regions.size());
            const Vec3 up{0.0, height, 0.0};
            const Vec3 top_centre = bottom + up;
            auto ring = [&](int j, bool top) {
                const Real phi = 2.0 * PI * (j % sides) / sides;
                const Vec3 b = bottom + Vec3{radius * std::cos(phi), 0.0, radius * std::sin(phi)};
                return top ? b + up : b;
            };
            const std::size_t first = s.triangles.size();
            for (int j = 0; j < sides; ++j) {
                s.triangles.push_back({{ring(j, false), ring(j + 1, true), ring(j + 1, false)},
                                       m, false, mesh});
                s.triangles.push_back({{ring(j, false), ring(j, true), ring(j + 1, true)}, m,
                                       false, mesh});
                s.triangles.push_back({{top_centre, ring(j + 1, true), ring(j, true)}, m,
                                       false, mesh});
                s.triangles.push_back({{bottom, ring(j, false), ring(j + 1, false)}, m, false,
                                       mesh});
            }
            if (smooth) {
                smooth_shade(s, mesh, 60.0);
            }
            Vec3 lo = bottom, hi = top_centre;
            for (std::size_t t = first; t < s.triangles.size(); ++t) {
                for (const Vec3& p : s.triangles[t].p) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
            }
            s.regions.push_back(box_region(name, lo, hi));
        }

    }  // namespace

    Scene scene_law_ball(int width, int height, const Material& ball, int n_lat, int n_lon) {
        // A room of slabs with a panel lamp wide enough that a few rays find it, and a ball
        // of the given material in the air (its region touches no surface).
        Scene s;
        s.name = "law_ball";
        RoomColours c;
        const Colour base{0.7, 0.7, 0.7};
        c.left = SLATE;
        c.right = OCHRE;
        c.back = c.front = c.floor = c.ceiling = base;
        add_room(s, -1.5, 1.5, 2.4, -1.5, 1.5, c, {lamp_at(0.0, 0.0, 0.9, 0.9, 6.0)});
        s.materials.push_back(ball);
        add_ball_of(s, "ball", {0.0, 0.6, 0.0}, 0.5, static_cast<int>(s.materials.size()) - 1,
                    n_lat, n_lon);
        s.camera = look_at_vertical({0.0, 1.2, 1.4}, {0.0, 0.9, 0.0}, 50.0, width, height);
        return s;
    }

    Scene scene_shading_normals(int width, int height, bool smooth) {
        // A coarse smooth-shaded Lambert ball (12 x 24 facets), a smooth-shaded cylinder (24
        // sides) and a smooth-shaded rough ball (12 x 24 facets) in a lit room.
        Scene s;
        s.name = smooth ? "shading_normals" : "shading_normals_flat";
        RoomColours c;
        const Colour base{0.7, 0.7, 0.7};
        c.left = SLATE;
        c.right = OCHRE;
        c.back = c.front = c.floor = c.ceiling = base;
        add_room(s, -2.0, 2.0, 2.4, -1.4, 2.4, c, {lamp_at(0.0, 0.2, 0.5, 0.4, 9.0)});
        add_ball_of(s, "lambert", {-1.0, 0.0, 0.1}, 0.45, add_material(s, {0.7, 0.35, 0.1}), 12, 24,
                    smooth);
        add_cylinder(s, "cylinder", {0.0, 0.0, -0.3}, 0.4, 0.9, add_material(s, {0.2, 0.55, 0.65}),
                     24, smooth);
        add_ball_of(s, "rough", {1.0, 0.0, 0.1}, 0.45, add_rough(s, {0.8, 0.12, 0.08}, 0.0, 0.3), 12,
                    24, smooth);
        s.camera =
            look_at_vertical({0.0, 1.3, 2.4}, {0.0, 0.35, -0.1}, 48.0, width, height);
        return s;
    }

    Scene scene_shaded_furnace(int width, int height, FurnaceBall kind, int n_lat, int n_lon,
                               bool smooth) {
        // The furnace room (every surface emits 1, none reflects) and a ball of radius 0.8
        // on its floor: a Lambert one of albedo 0.6, a mirror of weight 0.8 or a clear glass
        // of base colour 0.9.
        Scene s = scene_furnace(width, height, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0});
        s.name = "shaded_furnace";
        const int m = kind == FurnaceBall::LAMBERT ? add_material(s, {0.6, 0.6, 0.6})
                      : kind == FurnaceBall::MIRROR ? add_mirror(s, {0.8, 0.8, 0.8})
                                                    : add_glass(s, {0.9, 0.9, 0.9}, 1.5, {});
        add_ball_of(s, "ball", {2.0, 0.0, 2.2}, 0.8, m, n_lat, n_lon, smooth);
        s.camera = room_camera(width, height);
        return s;
    }

}  // namespace bolt
