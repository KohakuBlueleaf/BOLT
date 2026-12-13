// The furnace of crossings (toy_scenes.hpp): a closed room whose every surface reflects rho and emits e, with
// what stands in it by variant. For the control path tracer; it holds no regions.
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

#include "bolt/core/squares.hpp"
#include "bolt/scene/toy_scenes.hpp"
#include "bolt/scene/vertex_normals.hpp"

namespace bolt {

    namespace {

        constexpr Real X0 = -1.5, X1 = 1.5, Y0 = 0.0, Y1 = 2.0, Z0 = -2.0, Z1 = 1.5;

        // A rectangle corner + a ea + b eb, as two triangles whose front looks along `front`, the texture
        // coordinates (a, b) over [0, 1]^2.
        void quad(Scene& s, Vec3 corner, Vec3 ea, Vec3 eb, Vec3 front, int material, int mesh = -1, bool two = false) {
            if (dot(cross(ea, eb), front) < 0.0) {
                // the other winding: swap the edges, and with them the coordinates
                const Vec3 p0 = corner, p1 = corner + eb, p2 = corner + ea + eb, p3 = corner + ea;
                Triangle t0{{p0, p1, p2}, material, two, mesh}, t1{{p0, p2, p3}, material, two, mesh};
                t0.uv = {Vec2{0, 0}, Vec2{0, 1}, Vec2{1, 1}};
                t1.uv = {Vec2{0, 0}, Vec2{1, 1}, Vec2{1, 0}};
                s.triangles.push_back(t0);
                s.triangles.push_back(t1);
                return;
            }
            const Vec3 p0 = corner, p1 = corner + ea, p2 = corner + ea + eb, p3 = corner + eb;
            Triangle t0{{p0, p1, p2}, material, two, mesh}, t1{{p0, p2, p3}, material, two, mesh};
            t0.uv = {Vec2{0, 0}, Vec2{1, 0}, Vec2{1, 1}};
            t1.uv = {Vec2{0, 0}, Vec2{1, 1}, Vec2{0, 1}};
            s.triangles.push_back(t0);
            s.triangles.push_back(t1);
        }

        // The closed box [lo, hi] looking outward.
        void box(Scene& s, Vec3 lo, Vec3 hi, int material, int mesh, bool two = false) {
            const Vec3 d = hi - lo, X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
            quad(s, lo, d.y * Y, d.z * Z, -1.0 * X, material, mesh, two);
            quad(s, {hi.x, lo.y, lo.z}, d.y * Y, d.z * Z, X, material, mesh, two);
            quad(s, lo, d.x * X, d.z * Z, -1.0 * Y, material, mesh, two);
            quad(s, {lo.x, hi.y, lo.z}, d.x * X, d.z * Z, Y, material, mesh, two);
            quad(s, lo, d.x * X, d.y * Y, -1.0 * Z, material, mesh, two);
            quad(s, {lo.x, lo.y, hi.z}, d.x * X, d.y * Y, Z, material, mesh, two);
        }

        int glass(Scene& s) {
            Material m;
            m.rho = {0.999, 0.999, 0.999};  // the albedo must lie below 1; the tint loses a thousandth a crossing
            m.gltf = true;
            m.transmission = 1.0;
            m.roughness = 0.0;
            m.ior = 1.5;
            s.materials.push_back(m);
            return static_cast<int>(s.materials.size()) - 1;
        }

        // The sphere of centre c, radius r, as a closed mesh of n_lat x n_lon facets, its normals smooth.
        void ball(Scene& s, Vec3 c, Real r, int material, int mesh, int n_lat, int n_lon) {
            auto ring = [&](int i, int j) {
                const Real th = PI * i / n_lat, ph = 2.0 * PI * (j % n_lon) / n_lon;
                return c + Vec3{r * std::sin(th) * std::cos(ph), r * std::cos(th), -r * std::sin(th) * std::sin(ph)};
            };
            const Vec3 top = c + Vec3{0.0, r, 0.0}, bottom = c - Vec3{0.0, r, 0.0};
            for (int j = 0; j < n_lon; ++j) {
                s.triangles.push_back({{top, ring(1, j), ring(1, j + 1)}, material, false, mesh});
                s.triangles.push_back({{bottom, ring(n_lat - 1, j + 1), ring(n_lat - 1, j)}, material, false, mesh});
                for (int i = 1; i < n_lat - 1; ++i) {
                    s.triangles.push_back({{ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)}, material, false, mesh});
                    s.triangles.push_back({{ring(i, j), ring(i + 1, j + 1), ring(i, j + 1)}, material, false, mesh});
                }
            }
            smooth_shade(s, mesh, 60.0);
        }

        // A texture of round holes (alpha 0) on a lattice of 8 a side, opaque (alpha 255) between them.
        Texture holes_texture() {
            Texture t;
            t.image.width = t.image.height = 128;
            t.image.channels = 4;
            for (int y = 0; y < 128; ++y) {
                for (int x = 0; x < 128; ++x) {
                    const Real u = (x + 0.5) / 128 * 8, v = (y + 0.5) / 128 * 8;
                    const Real du = u - std::floor(u) - 0.5, dv = v - std::floor(v) - 0.5;
                    t.image.bytes.insert(t.image.bytes.end(), {255, 255, 255});
                    t.image.bytes.push_back(du * du + dv * dv < 0.09 ? 0 : 255);
                }
            }
            t.nearest = true;
            return t;
        }

    }  // namespace

    Scene toy_furnace_crossings(const std::string& variant, Real rho, Real e, int width, int height) {
        Scene s;
        s.name = "toy_furnace_crossings_" + variant;
        Material room;
        room.rho = {rho, rho, rho};
        room.emitted = {e, e, e};
        s.materials.push_back(room);
        const int m_room = 0;
        const Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
        const Real w = X1 - X0, h = Y1 - Y0, d = Z1 - Z0;
        if (variant == "sheet_blend") {
            // One two-sided sheet of BLEND coverage 0.5 free in the room, in no plane of another surface.
            Material sheet = room;
            sheet.opacity.mode = AlphaMode::BLEND;
            sheet.opacity.factor = 0.5;
            s.materials.push_back(sheet);
            quad(s, {-0.8, 0.4, -1.0}, 1.6 * Vec3{1, 0, 0}, 1.2 * Vec3{0, 1, 0}, Vec3{0, 0, 1}, 1, -1, true);
        }
        if (variant == "plate_mask" || variant == "plate_blend") {
            Material plate = room;
            if (variant == "plate_mask") {
                s.textures.push_back(holes_texture());
                plate.opacity.mode = AlphaMode::MASK;
                plate.opacity.texture = 0;
            } else {
                plate.opacity.mode = AlphaMode::BLEND;
                plate.opacity.factor = 0.5;
            }
            s.materials.push_back(plate);
            // The plate: a thin two-sided box whose back face lies in the plane of the back wall (z = Z0), as a
            // pegboard's does: a line that passes a hole of the back face meets the wall at the same point. Two-sided
            // so that a line inside it, between its faces, is not absorbed; a thin one, so that few lines are.
            box(s, {-0.8, 0.4, Z0}, {0.8, 1.6, Z0 + 0.002}, 1, 0, true);
        }
        quad(s, {X0, Y0, Z0}, w * X, d * Z, Y, m_room);
        quad(s, {X0, Y1, Z0}, w * X, d * Z, -1.0 * Y, m_room);
        quad(s, {X0, Y0, Z0}, h * Y, d * Z, X, m_room);
        quad(s, {X1, Y0, Z0}, h * Y, d * Z, -1.0 * X, m_room);
        quad(s, {X0, Y0, Z0}, w * X, h * Y, Z, m_room);
        quad(s, {X0, Y0, Z1}, w * X, h * Y, -1.0 * Z, m_room);
        if (variant == "glass_floor") {
            const int g = glass(s);
            box(s, {-0.9, Y0, -1.2}, {-0.3, 0.6, -0.6}, g, 0);  // on the floor only
        } else if (variant == "glass_wall") {
            const int g = glass(s);
            box(s, {0.9, 0.3, -1.2}, {X1, 0.9, -0.6}, g, 0);  // against the side wall only
        } else if (variant == "glass_air") {
            const int g = glass(s);
            box(s, {-0.9, 0.3, -1.2}, {-0.3, 0.9, -0.6}, g, 0);  // free in the room
        }
        if (variant == "glass_two_air") {
            const int g = glass(s);
            box(s, {-0.9, 0.3, -1.2}, {-0.3, 0.9, -0.6}, g, 0);
            box(s, {0.3, 0.3, -1.2}, {0.9, 0.9, -0.6}, g, 1);
        }
        if (variant == "glass_floor_air") {
            const int g = glass(s);
            box(s, {-0.9, Y0, -1.2}, {-0.3, 0.6, -0.6}, g, 0);
            box(s, {0.3, 0.3, -1.2}, {0.9, 0.9, -0.6}, g, 1);
        } else if (variant == "glass_wall_air") {
            const int g = glass(s);
            box(s, {0.9, 0.3, -1.2}, {X1, 0.9, -0.6}, g, 0);
            box(s, {-0.9, 0.3, -1.2}, {-0.3, 0.9, -0.6}, g, 1);
        }
        if (variant == "glass_blocks") {
            const int g = glass(s);
            box(s, {-0.9, Y0, -1.2}, {-0.3, 0.6, -0.6}, g, 0);  // on the floor: its bottom face in the floor's plane
            box(s, {0.9, 0.3, -1.2}, {X1, 0.9, -0.6}, g, 1);    // against the side wall
        } else if (variant == "glass_ball") {
            ball(s, {0.0, 0.8, -0.8}, 0.5, glass(s), 0, 32, 64);
        } else if (variant != "empty" && variant != "glass_floor" && variant != "glass_wall" && variant != "glass_air" &&
                   variant != "glass_floor_air" && variant != "glass_wall_air" && variant != "glass_two_air" &&
                   variant != "plate_mask" && variant != "plate_blend" &&
                   variant != "sheet_blend") {
            throw std::invalid_argument("toy_furnace_crossings: unknown variant " + variant);
        }
        Camera c;
        c.eye = {0.0, 1.0, 1.4};
        c.forward = normalize(Vec3{0.0, 0.85, -2.0} - c.eye);
        c.right = normalize(cross(c.forward, Y));
        c.up = cross(c.right, c.forward);
        const Real tan_y = std::tan(0.5 * 70.0 * PI / 180.0);
        c.width = width;
        c.height = height;
        c.tan_half_y = tan_y;
        c.tan_half_x = tan_y * width / height;
        s.camera = c;
        return s;
    }

}  // namespace bolt
