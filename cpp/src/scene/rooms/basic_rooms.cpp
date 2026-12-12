// The first scenes of docs/implementation.md section 10: the room and what stands in it, the furnace.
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

    Camera look_at(Vec3 eye, Vec3 target, Real fov_x_degrees, int width, int height) {
        Camera c;
        c.eye = eye;
        c.forward = normalize(target - eye);
        // The reference is +Y; looking exactly along it (cross(forward, Y) is exactly zero: no threshold) the reference
        // is -Z looking down and +Z looking up, so that right = +X in both.
        Vec3 side = cross(c.forward, Y);
        if (side.x == 0.0 && side.y == 0.0 && side.z == 0.0) {
            side = cross(c.forward, c.forward.y < 0.0 ? Vec3{0.0, 0.0, -1.0} : Vec3{0.0, 0.0, 1.0});
        }
        c.right = normalize(side);
        c.up = cross(c.right, c.forward);
        c.tan_half_x = std::tan(0.5 * fov_x_degrees * PI / 180.0);
        c.tan_half_y =
            c.tan_half_x * static_cast<Real>(height) / static_cast<Real>(width);
        c.width = width;
        c.height = height;
        return c;
    }

    Scene scene_room(int width, int height) {
        Scene s = room_content("room");
        s.camera = room_camera(width, height);
        return s;
    }

    Scene scene_box(int width, int height) {
        Scene s = room_content("box");
        const int m = add_material(s, {0.45, 0.50, 0.68});
        add_box(s, "box", {1.2, 0.6, 2.2}, {X, Y, Z}, {0.5, 0.6, 0.45}, m, 0);
        s.camera = room_camera(width, height);
        return s;
    }

    Scene scene_sphere(int width, int height) {
        Scene s = room_content("sphere");
        const int m = add_material(s, {0.68, 0.62, 0.40});
        const Vec3 c{2.5, 0.7, 2.6};
        const Real r = 0.7;
        const int n_lat = 96, n_lon = 192;
        // Rings 1 .. n_lat - 1 of latitude, the poles apart, exactly at c -+ r y.
        auto ring = [&](int i, int j) {
            const Real th = PI * i / n_lat, ph = 2.0 * PI * (j % n_lon) / n_lon;
            return c + Vec3{r * std::sin(th) * std::cos(ph), r * std::cos(th),
                            -r * std::sin(th) * std::sin(ph)};
        };
        const Vec3 top = c + Vec3{0.0, r, 0.0}, bottom = c - Vec3{0.0, r, 0.0};
        for (int j = 0; j < n_lon; ++j) {
            s.triangles.push_back({{top, ring(1, j), ring(1, j + 1)}, m, false, 0});
            s.triangles.push_back(
                {{bottom, ring(n_lat - 1, j + 1), ring(n_lat - 1, j)}, m, false, 0});
            for (int i = 1; i < n_lat - 1; ++i) {
                const Vec3 a = ring(i, j), b = ring(i, j + 1), cc = ring(i + 1, j + 1),
                           d = ring(i + 1, j);
                s.triangles.push_back({{a, d, cc}, m, false, 0});
                s.triangles.push_back({{a, cc, b}, m, false, 0});
            }
        }
        // The tight region: the box of the vertices.
        Vec3 lo = bottom, hi = top;
        for (const Triangle& t : s.triangles) {
            if (t.mesh != 0) {
                continue;
            }
            for (const Vec3& p : t.p) {
                lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
            }
        }
        s.regions.push_back(box_region("sphere", lo, hi));
        s.camera = room_camera(width, height);
        return s;
    }

    Scene scene_two_rooms(int width, int height) {
        Scene s;
        s.name = "two_rooms";
        const Real d = 8.2, zw = 4.0, zw1 = zw + T;
        const Real door_x0 = 1.5, door_x1 = 2.5, door_h = 2.2;
        const RoomMaterials m = room_materials(s);
        const int wall = add_material(s, {0.62, 0.58, 0.52});
        add_room_slabs(s, W, H, d);
        s.regions.push_back(box_region("mid_left", {0.0, 0.0, zw}, {door_x0, H, zw1}));
        s.regions.push_back(box_region("mid_right", {door_x1, 0.0, zw}, {W, H, zw1}));
        s.regions.push_back(
            box_region("mid_lintel", {door_x0, door_h, zw}, {door_x1, H, zw1}));
        add_floor_and_walls(s, W, H, d, m);
        add_ceiling(s, W, H, d, m.ceiling, 1.5, 2.5, 1.5, 2.5);
        add_panel(s, H, 1.5, 2.5, 1.5, 2.5);
        // The middle wall's two sides, each three rectangles around the door.
        for (const auto& [z, front] : {std::pair{zw, -1.0 * Z}, std::pair{zw1, Z}}) {
            add_quad(s, {0.0, 0.0, z}, door_x0 * X, H * Y, front, wall);
            add_quad(s, {door_x1, 0.0, z}, (W - door_x1) * X, H * Y, front, wall);
            add_quad(s, {door_x0, door_h, z}, (door_x1 - door_x0) * X, (H - door_h) * Y,
                     front, wall);
        }
        // The door's jambs and the lintel's underside.
        add_quad(s, {door_x0, 0.0, zw}, door_h * Y, T * Z, X, wall);
        add_quad(s, {door_x1, 0.0, zw}, door_h * Y, T * Z, -1.0 * X, wall);
        add_quad(s, {door_x0, door_h, zw}, (door_x1 - door_x0) * X, T * Z, -1.0 * Y,
                 wall);
        s.camera = look_at({2.6, 1.5, 8.05}, {1.8, 1.0, 0.0}, 70.0, width, height);
        return s;
    }

    Scene scene_wall_box(int width, int height) {
        Scene s = room_content("wall_box");
        const int wall = add_material(s, {0.58, 0.62, 0.66});
        const int box = add_material(s, {0.66, 0.50, 0.42});
        // The wall's closed mesh spans both regions; its region is cut at x = 2.1.
        const Vec3 lo{0.6, 0.0, 3.3}, hi{3.4, 1.1, 3.5};
        Region whole = box_region("wall", lo, hi);
        for (int f = 0; f < Region::FACES; ++f) {
            const RegionFace face = whole.face(f);
            add_quad(s, face.origin, face.eu, face.ev, face.normal, wall, 0);
        }
        s.regions.push_back(box_region("wall_a", lo, {2.1, hi.y, hi.z}));
        s.regions.push_back(box_region("wall_b", {2.1, lo.y, lo.z}, hi));
        const Real a = 30.0 * PI / 180.0;
        const Vec3 u{std::cos(a), 0.0, -std::sin(a)}, w{std::sin(a), 0.0, std::cos(a)};
        add_box(s, "turned_box", {2.6, 0.45, 1.6}, {u, Y, w}, {0.45, 0.45, 0.45}, box,
                1);
        s.camera = look_at({2.0, 1.9, 4.85}, {2.0, 0.6, 1.0}, 70.0, width, height);
        return s;
    }

    Scene scene_furnace(int width, int height, Colour le, Colour rho) {
        Scene s;
        s.name = "furnace";
        const int m = add_material(s, rho, le);
        add_room_slabs(s, W, H, D);
        add_floor_and_walls(s, W, H, D, {m, m, m, m, m, m});
        add_ceiling(s, W, H, D, m, 0.0, 0.0, 0.0, 0.0);
        s.camera = room_camera(width, height);
        return s;
    }

}  // namespace bolt
