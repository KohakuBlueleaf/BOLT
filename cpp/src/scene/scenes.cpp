#include "bolt/scene/scenes.hpp"

#include <cmath>
#include <stdexcept>

#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        constexpr Vec3 X{1.0, 0.0, 0.0};
        constexpr Vec3 Y{0.0, 1.0, 0.0};
        constexpr Vec3 Z{0.0, 0.0, 1.0};

        // The room's interior is [0, W] x [0, H] x [0, D]; walls are T thick.
        constexpr double W = 4.0, H = 3.0, D = 5.0, T = 0.2;

        int add_material(Scene& s, Colour rho, Colour emitted = {}) {
            s.materials.push_back({rho, emitted});
            return static_cast<int>(s.materials.size()) - 1;
        }

        // The rectangle corner + a * ea + b * eb, (a, b) in [0, 1]^2, as two triangles
        // whose front side looks along `front` (which must be +-(ea x eb) up to
        // length).
        void add_quad(Scene& s, Vec3 corner, Vec3 ea, Vec3 eb, Vec3 front, int material,
                      int mesh = -1) {
            if (dot(cross(ea, eb), front) < 0.0) {
                std::swap(ea, eb);
            }
            const Vec3 p0 = corner, p1 = corner + ea, p2 = corner + ea + eb,
                       p3 = corner + eb;
            s.triangles.push_back({{p0, p1, p2}, material, false, mesh});
            s.triangles.push_back({{p0, p2, p3}, material, false, mesh});
        }

        // The axis-aligned box [lo, hi] as a region.
        Region box_region(const std::string& name, Vec3 lo, Vec3 hi) {
            const Vec3 c = 0.5 * (lo + hi), h = 0.5 * (hi - lo);
            return {name, c, {X, Y, Z}, h};
        }

        // A closed box mesh (outward, one-sided) of the oriented box, and its tight
        // region.
        void add_box(Scene& s, const std::string& name, Vec3 centre,
                     std::array<Vec3, 3> axis, Vec3 half, int material, int mesh) {
            Region r{name, centre, axis, half};
            for (int f = 0; f < Region::FACES; ++f) {
                const RegionFace face = r.face(f);
                add_quad(s, face.origin, face.eu, face.ev, face.normal, material, mesh);
            }
            s.regions.push_back(r);
        }

        // The six slabs around the interior [0, w] x [0, h] x [0, d].
        void add_room_slabs(Scene& s, double w, double h, double d) {
            s.regions.push_back(box_region("floor", {-T, -T, -T}, {w + T, 0.0, d + T}));
            s.regions.push_back(
                box_region("ceiling", {-T, h, -T}, {w + T, h + T, d + T}));
            s.regions.push_back(box_region("wall_x0", {-T, 0.0, -T}, {0.0, h, d + T}));
            s.regions.push_back(box_region("wall_x1", {w, 0.0, -T}, {w + T, h, d + T}));
            s.regions.push_back(box_region("wall_z0", {0.0, 0.0, -T}, {w, h, 0.0}));
            s.regions.push_back(box_region("wall_z1", {0.0, 0.0, d}, {w, h, d + T}));
        }

        // The materials of the room's surfaces, in the order floor, ceiling, x0, x1,
        // z0, z1.
        struct RoomMaterials {
            int floor, ceiling, x0, x1, z0, z1;
        };

        RoomMaterials room_materials(Scene& s) {
            return {add_material(s, {0.60, 0.55, 0.50}),
                    add_material(s, {0.70, 0.70, 0.70}),
                    add_material(s, {0.65, 0.30, 0.25}),
                    add_material(s, {0.30, 0.60, 0.35}),
                    add_material(s, {0.60, 0.60, 0.60}),
                    add_material(s, {0.55, 0.55, 0.62})};
        }

        // The ceiling's surface at y = h over [0, w] x [0, d] looking down, leaving out
        // the panel [x0, x1] x [z0, z1] (empty to leave nothing out).
        void add_ceiling(Scene& s, double w, double h, double d, int material,
                         double x0, double x1, double z0, double z1) {
            if (x0 >= x1) {
                add_quad(s, {0.0, h, 0.0}, w * X, d * Z, -1.0 * Y, material);
                return;
            }
            add_quad(s, {0.0, h, 0.0}, w * X, z0 * Z, -1.0 * Y, material);
            add_quad(s, {0.0, h, z1}, w * X, (d - z1) * Z, -1.0 * Y, material);
            add_quad(s, {0.0, h, z0}, x0 * X, (z1 - z0) * Z, -1.0 * Y, material);
            add_quad(s, {x1, h, z0}, (w - x1) * X, (z1 - z0) * Z, -1.0 * Y, material);
        }

        // The floor and the four walls' inner surfaces of the interior [0, w] x [0, h]
        // x [0, d].
        void add_floor_and_walls(Scene& s, double w, double h, double d,
                                 const RoomMaterials& m) {
            add_quad(s, {0.0, 0.0, 0.0}, w * X, d * Z, Y, m.floor);
            add_quad(s, {0.0, 0.0, 0.0}, h * Y, d * Z, X, m.x0);
            add_quad(s, {w, 0.0, 0.0}, h * Y, d * Z, -1.0 * X, m.x1);
            add_quad(s, {0.0, 0.0, 0.0}, w * X, h * Y, Z, m.z0);
            add_quad(s, {0.0, 0.0, d}, w * X, h * Y, -1.0 * Z, m.z1);
        }

        // The panel [x0, x1] x [z0, z1] lying in the ceiling's face at y = h, looking
        // down.
        void add_panel(Scene& s, double h, double x0, double x1, double z0, double z1) {
            const int lamp = add_material(s, {0.5, 0.5, 0.5}, {12.0, 11.0, 9.5});
            add_quad(s, {x0, h, z0}, (x1 - x0) * X, (z1 - z0) * Z, -1.0 * Y, lamp);
        }

        // Scene 1 without its camera.
        Scene room_content(const std::string& name) {
            Scene s;
            s.name = name;
            const RoomMaterials m = room_materials(s);
            add_room_slabs(s, W, H, D);
            add_floor_and_walls(s, W, H, D, m);
            add_ceiling(s, W, H, D, m.ceiling, 1.5, 2.5, 2.0, 3.0);
            add_panel(s, H, 1.5, 2.5, 2.0, 3.0);
            return s;
        }

        Camera room_camera(int width, int height) {
            return look_at({2.0, 1.6, 4.85}, {2.0, 0.9, 0.0}, 70.0, width, height);
        }

        Vec3 rotate(Vec3 p, Vec3 k, double c, double sn) {
            return c * p + sn * cross(k, p) + ((1.0 - c) * dot(k, p)) * k;
        }

    }  // namespace

    Camera look_at(Vec3 eye, Vec3 target, double fov_x_degrees, int width, int height) {
        Camera c;
        c.eye = eye;
        c.forward = normalize(target - eye);
        c.right = normalize(cross(c.forward, Y));
        c.up = cross(c.right, c.forward);
        c.tan_half_x = std::tan(0.5 * fov_x_degrees * PI / 180.0);
        c.tan_half_y =
            c.tan_half_x * static_cast<double>(height) / static_cast<double>(width);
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
        const double r = 0.7;
        const int n_lat = 96, n_lon = 192;
        // Rings 1 .. n_lat - 1 of latitude, the poles apart, exactly at c -+ r y.
        auto ring = [&](int i, int j) {
            const double th = PI * i / n_lat, ph = 2.0 * PI * (j % n_lon) / n_lon;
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
        const double d = 8.2, zw = 4.0, zw1 = zw + T;
        const double door_x0 = 1.5, door_x1 = 2.5, door_h = 2.2;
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
        const double a = 30.0 * PI / 180.0;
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

    Scene scene_by_name(const std::string& name, int width, int height) {
        if (name == "room") {
            return scene_room(width, height);
        }
        if (name == "box") {
            return scene_box(width, height);
        }
        if (name == "sphere") {
            return scene_sphere(width, height);
        }
        if (name == "two_rooms") {
            return scene_two_rooms(width, height);
        }
        if (name == "wall_box") {
            return scene_wall_box(width, height);
        }
        if (name == "furnace") {
            return scene_furnace(width, height, {1.0, 1.0, 1.0}, {0.5, 0.5, 0.5});
        }
        throw std::invalid_argument("unknown scene: " + name);
    }

    Scene transform_scene(const Scene& scene, double scale, Vec3 axis,
                          double angle_degrees, Vec3 shift) {
        const Vec3 k = normalize(axis);
        const double a = angle_degrees * PI / 180.0, c = std::cos(a), sn = std::sin(a);
        auto point = [&](Vec3 p) { return rotate(scale * p, k, c, sn) + shift; };
        auto dir = [&](Vec3 v) { return rotate(v, k, c, sn); };
        Scene out = scene;
        for (Triangle& t : out.triangles) {
            for (Vec3& p : t.p) {
                p = point(p);
            }
        }
        for (Region& r : out.regions) {
            r.centre = point(r.centre);
            for (Vec3& ax : r.axis) {
                ax = dir(ax);
            }
            r.half = scale * r.half;
        }
        out.camera.eye = point(out.camera.eye);
        out.camera.forward = dir(out.camera.forward);
        out.camera.right = dir(out.camera.right);
        out.camera.up = dir(out.camera.up);
        return out;
    }

}  // namespace bolt
