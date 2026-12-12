// The scenes of sharp surfaces (docs/implementation.md 11): mirrors in a wall, a mirror box, a tilted mirror.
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

        // The rectangle corner + a ea + b eb, (a, b) in [0, 1]^2, facing `front`, with
        // the hole [a0, a1] x [b0, b1] left out (four rectangles about it); the hole
        // filled with `fill` (a material, or -1 to leave it open).
        void add_holed_wall(Scene& s, Vec3 corner, Vec3 ea, Vec3 eb, Vec3 front,
                            int material, Real a0, Real a1, Real b0, Real b1,
                            int fill) {
            add_quad(s, corner, ea, b0 * eb, front, material);
            add_quad(s, corner + b1 * eb, ea, (1.0 - b1) * eb, front, material);
            add_quad(s, corner + b0 * eb, a0 * ea, (b1 - b0) * eb, front, material);
            add_quad(s, corner + a1 * ea + b0 * eb, (1.0 - a1) * ea, (b1 - b0) * eb,
                     front, material);
            if (fill >= 0) {
                add_quad(s, corner + a0 * ea + b0 * eb, (a1 - a0) * ea, (b1 - b0) * eb,
                         front, fill);
            }
        }

        // The triangles of material m left out.
        void drop_material(Scene& s, int m) {
            std::vector<Triangle> kept;
            for (const Triangle& t : s.triangles) {
                if (t.material != m) {
                    kept.push_back(t);
                }
            }
            s.triangles = kept;
        }

        // Scene mirror_tilt with a square lamp of half side lh whose emitted radiance
        // is scaled so its power is the small lamp's (half side 0.07, radiance 300 290
        // 270).
        Scene mirror_tilt(const char* name, Real lh, int width, int height) {
            Scene s;
            s.name = name;
            const RoomMaterials m = room_materials(s);
            add_room_slabs(s, W, H, D);
            // A bright lamp in the ceiling.
            const Real lx = 1.0, lz = 1.2;
            const Real power = (0.07 / lh) * (0.07 / lh);
            add_quad(s, {0.0, 0.0, 0.0}, W * X, D * Z, Y, m.floor);
            add_quad(s, {W, 0.0, 0.0}, H * Y, D * Z, -1.0 * X, m.x1);
            add_quad(s, {0.0, 0.0, 0.0}, W * X, H * Y, Z, m.z0);
            add_quad(s, {0.0, 0.0, D}, W * X, H * Y, -1.0 * Z, m.z1);
            add_ceiling(s, W, H, D, m.ceiling, lx - lh, lx + lh, lz - lh, lz + lh);
            const int lamp =
                add_material(s, {0.0, 0.0, 0.0}, power * Colour{300.0, 290.0, 270.0});
            add_quad(s, {lx - lh, H, lz - lh}, 2.0 * lh * X, 2.0 * lh * Z, -1.0 * Y,
                     lamp);
            // The second mirror, lying in the left wall's face.
            const int wall_mirror = add_mirror(s, {0.84, 0.84, 0.84});
            add_holed_wall(s, {0.0, 0.0, 0.0}, D * Z, H * Y, X, m.x0, 0.2, 0.8, 0.07,
                           0.6, wall_mirror);
            // The tilted plate: a thin prism whose top is a mirror turned to send the
            // lamp's light to the floor point `target`.
            const Vec3 c{2.4, 1.5, 1.4}, lamp_point{lx, H, lz}, target{3.0, 0.0, 3.0};
            const Vec3 n = normalize(normalize(lamp_point - c) + normalize(target - c));
            const Vec3 u = normalize(cross(n, Y)), v = cross(n, u);
            const Real a = 0.35, b = 0.22, thick = 0.03;
            const Vec3 base = c - thick * n;
            std::vector<Vec3> rect{base - a * u - b * v, base + a * u - b * v,
                                   base + a * u + b * v, base - a * u + b * v};
            if (dot(cross(rect[1] - rect[0], rect[2] - rect[0]), n) < 0.0) {
                std::reverse(rect.begin(), rect.end());
            }
            const Region plate = prism_region("plate", rect, n, thick);
            const int mirror = add_mirror(s, {0.86, 0.86, 0.86});
            const int back = add_material(s, {0.3, 0.3, 0.32});
            add_faces(s, plate, {1}, mirror, 0);
            add_faces(s, plate, {0, 2, 3, 4, 5}, back, 0);
            s.regions.push_back(plate);
            s.camera = look_at({2.2, 1.7, 4.85}, {2.0, 0.6, 1.6}, 72.0, width, height);
            return s;
        }

    }  // namespace

    Scene scene_mirror_wall(int width, int height) {
        Scene s = room_content("mirror_wall");
        // The back wall (material 4 of the room) again, with a mirror lying in its
        // face.
        drop_material(s, 4);
        const int mirror = add_mirror(s, {0.82, 0.84, 0.86});
        add_holed_wall(s, {0.0, 0.0, 0.0}, W * X, H * Y, Z, 4, 0.25, 0.75, 0.2, 0.75,
                       mirror);
        s.camera = room_camera(width, height);
        return s;
    }

    Scene scene_mirror_box(int width, int height) {
        Scene s = room_content("mirror_box");
        const int mirror = add_mirror(s, {0.84, 0.84, 0.84});
        const int diffuse = add_material(s, {0.45, 0.50, 0.68});
        add_box(s, "mirror_box", {2.7, 0.55, 2.0}, {X, Y, Z}, {0.45, 0.55, 0.45},
                mirror, 0);
        add_box(s, "box", {1.1, 0.4, 2.4}, {X, Y, Z}, {0.4, 0.4, 0.4}, diffuse, 1);
        s.camera = room_camera(width, height);
        return s;
    }

    Scene scene_mirror_tilt(int width, int height) {
        return mirror_tilt("mirror_tilt", 0.07, width, height);
    }

    Scene scene_mirror_tilt_wide(int width, int height) {
        return mirror_tilt("mirror_tilt_wide", 0.6, width, height);
    }

}  // namespace bolt
