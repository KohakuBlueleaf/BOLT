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

namespace bolt {

    namespace {

        constexpr Vec3 X{1.0, 0.0, 0.0};
        constexpr Vec3 Y{0.0, 1.0, 0.0};
        constexpr Vec3 Z{0.0, 0.0, 1.0};

        // The room's interior is [0, W] x [0, H] x [0, D]; walls are T thick.
        constexpr Real W = 4.0, H = 3.0, D = 5.0, T = 0.2;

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
        void add_room_slabs(Scene& s, Real w, Real h, Real d) {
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
        void add_ceiling(Scene& s, Real w, Real h, Real d, int material, Real x0,
                         Real x1, Real z0, Real z1) {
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
        void add_floor_and_walls(Scene& s, Real w, Real h, Real d,
                                 const RoomMaterials& m) {
            add_quad(s, {0.0, 0.0, 0.0}, w * X, d * Z, Y, m.floor);
            add_quad(s, {0.0, 0.0, 0.0}, h * Y, d * Z, X, m.x0);
            add_quad(s, {w, 0.0, 0.0}, h * Y, d * Z, -1.0 * X, m.x1);
            add_quad(s, {0.0, 0.0, 0.0}, w * X, h * Y, Z, m.z0);
            add_quad(s, {0.0, 0.0, d}, w * X, h * Y, -1.0 * Z, m.z1);
        }

        // The panel [x0, x1] x [z0, z1] lying in the ceiling's face at y = h, looking
        // down.
        void add_panel(Scene& s, Real h, Real x0, Real x1, Real z0, Real z1) {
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

        Vec3 rotate(Vec3 p, Vec3 k, Real c, Real sn) {
            return c * p + sn * cross(k, p) + ((1.0 - c) * dot(k, p)) * k;
        }

    }  // namespace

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

    // The second set (docs/implementation.md 10): rooms of any extent, objects as tight
    // regions, lamps lying in the ceiling's inner face.
    namespace {

        // A colour of the descriptions where none is named.
        constexpr Colour PLAIN{0.8, 0.8, 0.8};
        constexpr Colour BRIGHT{0.85, 0.85, 0.85};

        // A rectangle [x0, x1] x [z0, z1] lying in the ceiling, emitting radiance le.
        struct Lamp {
            Real x0, x1, z0, z1, le;
        };

        // A lamp by its centre, its half-sizes and its radiance (grey).
        Lamp lamp_at(Real cx, Real cz, Real hx, Real hz, Real le) {
            return {cx - hx, cx + hx, cz - hz, cz + hz, le};
        }

        struct RoomColours {
            Colour left = PLAIN, right = PLAIN, back = PLAIN, front = PLAIN,
                   floor = PLAIN, ceiling = PLAIN;
        };

        // The room [x0, x1] x [0, y1] x [z0, z1]: its slabs (the ceiling's only when
        // `ceiling`), its inner surfaces, the ceiling's leaving out the lamps, the
        // lamps.
        void add_room(Scene& s, Real x0, Real x1, Real y1, Real z0, Real z1,
                      const RoomColours& c, const std::vector<Lamp>& lamps,
                      bool ceiling = true) {
            s.regions.push_back(
                box_region("floor", {x0 - T, -T, z0 - T}, {x1 + T, 0.0, z1 + T}));
            if (ceiling) {
                s.regions.push_back(box_region("ceiling", {x0 - T, y1, z0 - T},
                                               {x1 + T, y1 + T, z1 + T}));
            }
            s.regions.push_back(
                box_region("wall_x0", {x0 - T, 0.0, z0 - T}, {x0, y1, z1 + T}));
            s.regions.push_back(
                box_region("wall_x1", {x1, 0.0, z0 - T}, {x1 + T, y1, z1 + T}));
            s.regions.push_back(box_region("wall_z0", {x0, 0.0, z0 - T}, {x1, y1, z0}));
            s.regions.push_back(box_region("wall_z1", {x0, 0.0, z1}, {x1, y1, z1 + T}));
            const Real w = x1 - x0, d = z1 - z0;
            add_quad(s, {x0, 0.0, z0}, w * X, d * Z, Y, add_material(s, c.floor));
            add_quad(s, {x0, 0.0, z0}, y1 * Y, d * Z, X, add_material(s, c.left));
            add_quad(s, {x1, 0.0, z0}, y1 * Y, d * Z, -1.0 * X,
                     add_material(s, c.right));
            add_quad(s, {x0, 0.0, z0}, w * X, y1 * Y, Z, add_material(s, c.back));
            add_quad(s, {x0, 0.0, z1}, w * X, y1 * Y, -1.0 * Z,
                     add_material(s, c.front));
            if (!ceiling) {
                return;
            }
            // The ceiling cut by every lamp's edges into rectangles; those not a lamp.
            std::vector<Real> xs{x0, x1}, zs{z0, z1};
            for (const Lamp& l : lamps) {
                xs.insert(xs.end(), {l.x0, l.x1});
                zs.insert(zs.end(), {l.z0, l.z1});
            }
            std::sort(xs.begin(), xs.end());
            std::sort(zs.begin(), zs.end());
            xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
            zs.erase(std::unique(zs.begin(), zs.end()), zs.end());
            const int m = add_material(s, c.ceiling);
            for (std::size_t i = 0; i + 1 < xs.size(); ++i) {
                for (std::size_t k = 0; k + 1 < zs.size(); ++k) {
                    const Real xm = 0.5 * (xs[i] + xs[i + 1]),
                               zm = 0.5 * (zs[k] + zs[k + 1]);
                    bool lit = false;
                    for (const Lamp& l : lamps) {
                        lit = lit || (xm > l.x0 && xm < l.x1 && zm > l.z0 && zm < l.z1);
                    }
                    if (!lit) {
                        add_quad(s, {xs[i], y1, zs[k]}, (xs[i + 1] - xs[i]) * X,
                                 (zs[k + 1] - zs[k]) * Z, -1.0 * Y, m);
                    }
                }
            }
            for (const Lamp& l : lamps) {
                const int e = add_material(s, {0.0, 0.0, 0.0}, {l.le, l.le, l.le});
                add_quad(s, {l.x0, y1, l.z0}, (l.x1 - l.x0) * X, (l.z1 - l.z0) * Z,
                         -1.0 * Y, e);
            }
        }

        // An axis box [lo, hi] as a tight region with the faces named in `faces` ("x"
        // the low face of x, "X" the high one, ...); a box with all six is a closed
        // mesh.
        void add_part(Scene& s, const std::string& name, Vec3 lo, Vec3 hi, Colour rho,
                      const std::string& faces) {
            const Region r = box_region(name, lo, hi);
            const int m = add_material(s, rho);
            const int mesh =
                faces.size() == 6 ? static_cast<int>(s.regions.size()) : -1;
            const char* names[6] = {"x", "X", "y", "Y", "z", "Z"};
            for (int f = 0; f < Region::FACES; ++f) {
                if (faces.find(names[f]) != std::string::npos) {
                    const RegionFace face = r.face(f);
                    add_quad(s, face.origin, face.eu, face.ev, face.normal, m, mesh);
                }
            }
            s.regions.push_back(r);
        }

        // A ball of radius r resting with its lowest point exactly at `bottom`: a
        // closed mesh of 96 x 192 (36,480 triangles) in the tight box of its vertices.
        void add_ball_of(Scene& s, const std::string& name, Vec3 bottom, Real r, int m,
                         int n_lat = 96, int n_lon = 192, bool smooth = false);

        void add_ball(Scene& s, const std::string& name, Vec3 bottom, Real r,
                      Colour rho) {
            add_ball_of(s, name, bottom, r, add_material(s, rho));
        }

        // The same ball of material m.
        void add_ball_of(Scene& s, const std::string& name, Vec3 bottom, Real r, int m,
                         int n_lat, int n_lon, bool smooth) {
            const int mesh = static_cast<int>(s.regions.size());
            const Vec3 c = bottom + Vec3{0.0, r, 0.0},
                       top = bottom + Vec3{0.0, Real(2.0 * r), 0.0};
            auto ring = [&](int i, int j) {
                const Real th = PI * i / n_lat, ph = 2.0 * PI * (j % n_lon) / n_lon;
                return c + Vec3{r * std::sin(th) * std::cos(ph), r * std::cos(th),
                                -r * std::sin(th) * std::sin(ph)};
            };
            const std::size_t first = s.triangles.size();
            for (int j = 0; j < n_lon; ++j) {
                s.triangles.push_back(
                    {{top, ring(1, j), ring(1, j + 1)}, m, false, mesh});
                s.triangles.push_back(
                    {{bottom, ring(n_lat - 1, j + 1), ring(n_lat - 1, j)},
                     m,
                     false,
                     mesh});
                for (int i = 1; i < n_lat - 1; ++i) {
                    const Vec3 a = ring(i, j), b = ring(i, j + 1),
                               cc = ring(i + 1, j + 1), d = ring(i + 1, j);
                    s.triangles.push_back({{a, d, cc}, m, false, mesh});
                    s.triangles.push_back({{a, cc, b}, m, false, mesh});
                }
            }
            if (smooth) {
                smooth_shade(s, mesh, 60.0);
            }
            Vec3 lo = bottom, hi = top;
            for (std::size_t t = first; t < s.triangles.size(); ++t) {
                for (const Vec3& p : s.triangles[t].p) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y),
                          std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y),
                          std::max(hi.z, p.z)};
                }
            }
            s.regions.push_back(box_region(name, lo, hi));
        }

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

        // Vertex normals (13.4) on the balls of the regions whose names begin with prefix.
        void shade_smooth(Scene& s, const std::string& prefix) {
            for (std::size_t r = 0; r < s.regions.size(); ++r) {
                if (s.regions[r].name.rfind(prefix, 0) == 0) {
                    smooth_shade(s, static_cast<int>(r), 60.0);
                }
            }
        }

        // A camera with a vertical field of view, as the descriptions give it.
        Camera look_at_vertical(Vec3 eye, Vec3 target, Real fov_y_degrees, int width,
                                int height) {
            const Real tan_y = std::tan(0.5 * fov_y_degrees * PI / 180.0);
            const Real fov_x = 2.0 * std::atan(tan_y * width / height) * 180.0 / PI;
            return look_at(eye, target, fov_x, width, height);
        }

        constexpr Colour RED{0.63, 0.065, 0.05}, GREEN{0.14, 0.45, 0.091};
        constexpr Colour TEAL{0.08, 0.42, 0.45}, ORANGE{0.8, 0.38, 0.08};
        constexpr Colour CREAM{0.78, 0.7, 0.55}, SLATE{0.32, 0.36, 0.42};
        constexpr Colour OCHRE{0.7, 0.5, 0.15}, ROSE{0.72, 0.3, 0.36};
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

    // Regions as convex polyhedra (docs/implementation.md 1.1).
    namespace {

        // Surfaces lying in faces of a region: each listed face's polygon as a fan of
        // triangles facing out of the region (counter-clockwise about the face's
        // normal).
        void add_faces(Scene& s, const Region& r, const std::vector<int>& faces,
                       int material, int mesh) {
            for (int f : faces) {
                const std::vector<Vec3> poly = r.polygon(f);
                for (std::size_t k = 1; k + 1 < poly.size(); ++k) {
                    s.triangles.push_back(
                        {{poly[0], poly[k], poly[k + 1]}, material, false, mesh});
                }
            }
        }

    }  // namespace

    Scene scene_sphere_tight(int width, int height) {
        Scene s = scene_sphere(width, height);
        s.name = "sphere_tight";
        Region& box = s.regions.back();
        // Each corner cut by the plane across its diagonal through the ball's farthest
        // vertex that way: as close as leaves the ball inside.
        std::vector<std::pair<Vec3, Vec3>> cuts;
        for (int k = 0; k < 8; ++k) {
            const Vec3 n = normalize(((k & 1) ? 1.0 : -1.0) * box.axis[0] +
                                     ((k & 2) ? 1.0 : -1.0) * box.axis[1] +
                                     ((k & 4) ? 1.0 : -1.0) * box.axis[2]);
            Vec3 far = s.triangles.back().p[0];
            for (const Triangle& t : s.triangles) {
                if (t.mesh != 0) {
                    continue;
                }
                for (const Vec3& p : t.p) {
                    if (dot(n, p) > dot(n, far)) {
                        far = p;
                    }
                }
            }
            cuts.push_back({n, far});
        }
        box = cut_box_region(box, cuts);
        return s;
    }

    Scene scene_prism(int width, int height) {
        Scene s = room_content("prism");
        const int m = add_material(s, {0.62, 0.48, 0.66});
        const Real cx = 1.4, cz = 1.8, r = 0.38, h = 1.1;
        std::vector<Vec3> base;
        for (int k = 0; k < 8; ++k) {
            const Real a = 2.0 * PI * k / 8.0 + PI / 8.0;
            base.push_back({cx + r * std::cos(a), 0.0, cz - r * std::sin(a)});
        }
        const Region pillar = prism_region("pillar", base, Y, h);
        // The pillar: a closed mesh of its region's ten faces.
        std::vector<int> all;
        for (int f = 0; f < pillar.face_count(); ++f) {
            all.push_back(f);
        }
        add_faces(s, pillar, all, m, 0);
        s.regions.push_back(pillar);
        s.camera = room_camera(width, height);
        return s;
    }

    Scene scene_ramp(int width, int height) {
        Scene s = room_content("ramp");
        const int slope = add_material(s, {0.66, 0.58, 0.40});
        const int sides = add_material(s, {0.50, 0.56, 0.62});
        const Real x0 = 0.6, x1 = 2.2, h = 0.9, z0 = 1.2, z1 = 2.6;
        // A wedge: the right triangle (x0, 0), (x1, 0), (x0, h) across z, from z0 to
        // z1.
        const Region wedge = prism_region(
            "wedge", {{x0, 0.0, z0}, {x1, 0.0, z0}, {x0, h, z0}}, Z, z1 - z0);
        // Faces: 0 the end at z0, 1 the end at z1, 2 the bottom (sealed on the floor),
        // 3 the slanted face, 4 the back.
        add_faces(s, wedge, {3}, slope, -1);
        add_faces(s, wedge, {0, 1, 4}, sides, -1);
        s.regions.push_back(wedge);
        s.camera = look_at({3.6, 1.7, 4.6}, {1.2, 0.4, 1.8}, 70.0, width, height);
        return s;
    }

    // Sharp surfaces (docs/implementation.md 11).
    namespace {

        int add_mirror(Scene& s, Colour k) {
            s.materials.push_back({k, {}, true});
            return static_cast<int>(s.materials.size()) - 1;
        }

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

    }  // namespace

    // Rough surfaces (docs/implementation.md 13.1).
    namespace {

        int add_rough(Scene& s, Colour c, Real metallic, Real roughness) {
            Material m;
            m.rho = c;
            m.gltf = true;
            m.metallic = metallic;
            m.roughness = roughness;
            s.materials.push_back(m);
            return static_cast<int>(s.materials.size()) - 1;
        }

    }  // namespace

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

    // The smooth dielectric (docs/implementation.md 13.2).
    namespace {

        int add_glass(Scene& s, Colour c, Real ior, Colour attenuation) {
            Material m;
            m.rho = c;
            m.gltf = true;
            m.transmission = 1.0;
            m.roughness = 0.0;
            m.ior = ior;
            m.attenuation = attenuation;
            s.materials.push_back(m);
            return static_cast<int>(s.materials.size()) - 1;
        }

        // Frosted glass (13.3): the same with a roughness.
        int add_frosted(Scene& s, Colour c, Real ior, Colour attenuation, Real roughness) {
            const int m = add_glass(s, c, ior, attenuation);
            s.materials[static_cast<std::size_t>(m)].roughness = roughness;
            return m;
        }

        // A slab of glass: the closed box (a mesh of its own, in its own region).
        void add_slab(Scene& s, const std::string& name, Vec3 centre, Vec3 half, int m) {
            add_box(s, name, centre, {X, Y, Z}, half, m,
                    static_cast<int>(s.regions.size()));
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
        s.camera =
            look_at_vertical({0.0, 1.0, 2.5}, {0.0, 0.3, -0.2}, 42.0, width, height);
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
        add_ball_of(s, "glass", {0.0, 0.0, -0.1}, 0.5,
                    add_glass(s, {0.97, 0.99, 0.97}, 1.5, {}), 32, 64);
        shade_smooth(s, "glass");
        s.camera =
            look_at_vertical({0.0, 1.6, 1.9}, {0.0, 0.0, -0.1}, 42.0, width, height);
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
        s.camera =
            look_at_vertical({0.3, 1.0, 2.3}, {0.0, 0.5, -0.2}, 44.0, width, height);
        return s;
    }

    Scene scene_glass_furnace(int width, int height) {
        // The furnace room (every surface emits 1, none reflects) and a clear glass ball
        // on the floor: a point of it shows what 13.2 says.
        Scene s = scene_furnace(width, height, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0});
        s.name = "glass_furnace";
        // 32 x 64 facets: the control tests every triangle of a ball a ray may meet.
        add_ball_of(s, "glass", {2.0, 0.0, 2.2}, 0.8,
                    add_glass(s, {0.9, 0.9, 0.9}, 1.5, {}), 32, 64);
        s.camera = room_camera(width, height);
        return s;
    }

    Scene scene_glass_slab_furnace(int width, int height) {
        // The same room and a slab of attenuating glass standing before the camera.
        Scene s = scene_furnace(width, height, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0});
        s.name = "glass_slab_furnace";
        add_slab(s, "slab", {2.0, 0.9, 2.0}, {0.9, 0.7, 0.15},
                 add_glass(s, {0.85, 0.85, 0.85}, 1.5, {0.5, 1.0, 2.0}));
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
        s.camera =
            look_at_vertical({0.0, 1.0, 2.4}, {0.0, 0.4, -0.3}, 42.0, width, height);
        return s;
    }

    Scene scene_frosted_slab(int width, int height) {
        // glass_slab with a frosted slab (roughness 0.25, tinted a little).
        Scene s;
        s.name = "frosted_slab";
        RoomColours c;
        const Colour base{0.7, 0.7, 0.7};
        c.left = SLATE;
        c.right = OCHRE;
        c.back = c.front = c.floor = c.ceiling = base;
        add_room(s, -1.8, 1.8, 2.2, -1.4, 2.6, c, {lamp_at(0.0, 0.5, 0.5, 0.5, 8.0)});
        add_part(s, "red_box", {-0.7, 0.0, -0.7}, {-0.1, 0.7, -0.1}, {0.7, 0.1, 0.08}, "xzXYZ");
        add_ball(s, "green", {0.55, 0.0, -0.6}, 0.35, {0.1, 0.55, 0.15});
        add_slab(s, "frosted", {0.0, 0.55, 0.45}, {0.9, 0.5, 0.15},
                 add_frosted(s, {0.98, 0.98, 0.98}, 1.5, {0.6, 0.2, 0.6}, 0.25));
        s.camera =
            look_at_vertical({0.3, 1.0, 2.3}, {0.0, 0.5, -0.2}, 44.0, width, height);
        return s;
    }

    Scene scene_frosted_furnace(int width, int height) {
        // The furnace room (every surface emits 1, none reflects) and a frosted ball of
        // base colour 0.9: no pixel is above what the smooth ball shows.
        Scene s = scene_furnace(width, height, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0});
        s.name = "frosted_furnace";
        add_ball_of(s, "frosted", {2.0, 0.0, 2.2}, 0.8,
                    add_frosted(s, {0.9, 0.9, 0.9}, 1.5, {}, 0.3), 32, 64);
        s.camera = room_camera(width, height);
        return s;
    }

    // The fault page's second group: small scenes of our own, each isolating one thing.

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

    namespace {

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

    Scene scene_mirror_tilt(int width, int height) {
        return mirror_tilt("mirror_tilt", 0.07, width, height);
    }

    Scene scene_mirror_tilt_wide(int width, int height) {
        return mirror_tilt("mirror_tilt_wide", 0.6, width, height);
    }

    Scene scene_fog(int width, int height) {
        Scene s = room_content("fog");
        s.regions.push_back(box_region("fog", {1.25, 0.0, 1.75}, {2.75, 1.5, 3.25}));
        s.media.push_back({static_cast<int>(s.regions.size()) - 1, 1.2,
                           {0.8, 0.8, 0.8}, 0.3, {}});
        s.camera = room_camera(width, height);
        return s;
    }

    Scene scene_grid(int k, int width, int height) {
        if (k < 1 || k > 16 || (k & (k - 1)) != 0) {
            throw std::invalid_argument(
                "grid: K must be a power of two up to 16, not " + std::to_string(k));
        }
        Scene s = room_content("grid_" + std::to_string(k));
        // Three albedos; a box's height and albedo by numbers keyed by its index.
        const int albedo[3] = {add_material(s, {0.62, 0.58, 0.52}),
                               add_material(s, {0.45, 0.52, 0.66}),
                               add_material(s, {0.66, 0.48, 0.42})};
        // The lattice spans [0.4, 3.6] x [0.6, 3.8] of the floor: K sides and K - 1
        // gaps of half a side.
        const Real span = 3.2, x0 = 0.4, z0 = 0.6;
        const Real side = span / (1.5 * k - 0.5);
        for (int j = 0; j < k; ++j) {
            for (int i = 0; i < k; ++i) {
                const std::uint64_t index = static_cast<std::uint64_t>(j * k + i);
                const Real h = side * (0.5 + 1.5 * keyed_uniform(index, k, 0, 1));
                const int m =
                    albedo[static_cast<int>(3.0 * keyed_uniform(index, k, 0, 2))];
                const Vec3 centre{Real(x0 + side * (1.5 * i + 0.5)), Real(0.5 * h),
                                  Real(z0 + side * (1.5 * j + 0.5))};
                add_box(s, "box_" + std::to_string(i) + "_" + std::to_string(j), centre,
                        {X, Y, Z}, {Real(0.5 * side), Real(0.5 * h), Real(0.5 * side)}, m,
                        static_cast<int>(index));
            }
        }
        s.camera = room_camera(width, height);
        return s;
    }

    namespace {

        using Builder = Scene (*)(int, int);
        // The scenes of this file by name (the first set and the second set), one table for the lookup and the list.
        const std::vector<std::pair<const char*, Builder>>& named_builders() {
            static const std::vector<std::pair<const char*, Builder>> table = {
                {"room", scene_room},
                {"box", scene_box},
                {"sphere", scene_sphere},
                {"two_rooms", scene_two_rooms},
                {"wall_box", scene_wall_box},
            {"big_lamp", scene_big_lamp},
            {"small_lamp", scene_small_lamp},
            {"two_lamps", scene_two_lamps},
            {"steps", scene_steps},
            {"slit", scene_slit},
            {"three_rooms", scene_three_rooms},
            {"two_boxes", scene_two_boxes},
            {"enclosure", scene_enclosure},
            {"emitting_box", scene_emitting_box},
            {"open_sky", scene_open_sky},
            {"sphere_tight", scene_sphere_tight},
            {"prism", scene_prism},
            {"ramp", scene_ramp},
            {"mirror_wall", scene_mirror_wall},
            {"mirror_box", scene_mirror_box},
            {"mirror_tilt", scene_mirror_tilt},
            {"mirror_tilt_wide", scene_mirror_tilt_wide},
            {"fog", scene_fog},
            {"rough_row", scene_rough_row},
            {"glossy_gold", scene_glossy_gold},
            {"rough_furnace", scene_rough_furnace},
            {"glass_ball", scene_glass_ball},
            {"glass_slab", scene_glass_slab},
            {"glass_caustic", scene_glass_caustic},
            {"glass_furnace", scene_glass_furnace},
            {"glass_slab_furnace", scene_glass_slab_furnace},
            {"frosted_row", scene_frosted_row},
            {"frosted_slab", scene_frosted_slab},
            {"frosted_furnace", scene_frosted_furnace},
            {"glint_ball", scene_glint_ball},
            {"mirror_patch", scene_mirror_patch},
            {"colour_balls_wall", scene_colour_balls_wall},
            {"shading_normals", [](int w, int h) { return scene_shading_normals(w, h, true); }},
            {"shading_normals_flat",
             [](int w, int h) { return scene_shading_normals(w, h, false); }}
            };
            return table;
        }

    }  // namespace

    std::vector<std::string> scene_names() {
        std::vector<std::string> names;
        for (const auto& entry : named_builders()) {
            names.push_back(entry.first);
        }
        names.push_back("grid_K");
        names.push_back("furnace");
        return names;
    }

    Scene scene_by_name(const std::string& name, int width, int height) {
        for (const auto& [n, build] : named_builders()) {
            if (name == n) {
                return build(width, height);
            }
        }
        if (name.rfind("grid_", 0) == 0) {
            return scene_grid(std::stoi(name.substr(5)), width, height);
        }
        if (name == "furnace") {
            return scene_furnace(width, height, {1.0, 1.0, 1.0}, {0.5, 0.5, 0.5});
        }
        return kit_scene_by_name(name, width, height);
    }

    int walk_cut(Real rho_max) {
        return walk_cut(rho_max, numerics().walk_cut_weight);
    }

    int sharp_chain_cut(Real k_max) {
        return walk_cut(k_max, numerics().sharp_chain_cut_weight);
    }

    int walk_cut(Real rho_max, Real weight) {
        if (!(rho_max >= 0.0 && rho_max < 1.0)) {
            throw std::invalid_argument("walk_cut: an albedo must lie in [0, 1), not " +
                                        std::to_string(rho_max));
        }
        int n = 1;
        for (Real w = rho_max; w > weight; w *= rho_max) {
            ++n;
        }
        return n;
    }

    Real largest_albedo(const Scene& scene) {
        // Each material a surface uses, once: rho's largest channel, or the rough law's
        // largest directional albedo (docs/implementation.md 13.1).
        std::vector<char> used(scene.materials.size(), 0);
        for (const Triangle& t : scene.triangles) {
            used[static_cast<std::size_t>(t.material)] = 1;
        }
        Real rho = 0.0;
        for (std::size_t m = 0; m < used.size(); ++m) {
            if (used[m]) {
                rho = std::max(rho, albedo_bound(scene.materials[m]));
            }
        }
        // A medium that can scatter (docs/implementation.md 13).
        for (const Medium& m : scene.media) {
            if (m.extinction > 0.0) {
                rho = std::max({rho, m.albedo.x, m.albedo.y, m.albedo.z});
            }
        }
        return rho;
    }

    Scene transform_scene(const Scene& scene, Real scale, Vec3 axis, Real angle_degrees,
                          Vec3 shift) {
        const Vec3 k = normalize(axis);
        const Real a = angle_degrees * PI / 180.0, c = std::cos(a), sn = std::sin(a);
        auto point = [&](Vec3 p) { return rotate(scale * p, k, c, sn) + shift; };
        auto dir = [&](Vec3 v) { return rotate(v, k, c, sn); };
        Scene out = scene;
        for (Triangle& t : out.triangles) {
            for (Vec3& p : t.p) {
                p = point(p);
            }
        }
        for (Region& r : out.regions) {
            if (!r.is_box()) {
                // A region of planes moves by its planes, its polygons made again.
                std::vector<RegionPlane> planes = r.planes;
                for (RegionPlane& p : planes) {
                    p = {dir(p.normal), point(p.point), dir(p.u)};
                }
                const int n = r.n, K = r.K;
                r = make_region(r.name, planes);
                r.n = n;
                r.K = K;
                continue;
            }
            r.centre = point(r.centre);
            for (Vec3& ax : r.axis) {
                ax = dir(ax);
            }
            r.half = scale * r.half;
        }
        // An extinction is per unit length: it scales inversely.
        for (Medium& m : out.media) {
            m.extinction = m.extinction / scale;
        }
        out.camera.eye = point(out.camera.eye);
        out.camera.forward = dir(out.camera.forward);
        out.camera.right = dir(out.camera.right);
        out.camera.up = dir(out.camera.up);
        return out;
    }

}  // namespace bolt
