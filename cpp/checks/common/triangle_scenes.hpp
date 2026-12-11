// Small scenes of the triangle kind's own materials, for the programs and checks of
// frontend/triangles (legal_scene, furnace_faces, solve_truth): the room with a partly covered
// screen under its lamp (alpha blended, alpha masked by a texture's alpha), the same in a
// furnace (every surface emits and reflects alike, so a covered and an empty part leave the
// field as it is), and a ball in the room whose surface has a clear coat over a diffuse base,
// a plastic and a metal (and the furnace's), and a screen with a normal map (13.7).
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "bolt/core/squares.hpp"
#include "bolt/scene/scenes.hpp"

namespace triangle_scenes {

    using namespace bolt;

    inline std::vector<std::string> names() {
        return {"opacity_blend",      "opacity_mask",       "opacity_one_sided",   "opacity_opaque",   "opacity_clear",   "opacity_full",
                "opacity_furnace",    "opacity_mask_furnace", "coat_diffuse_ball",
                "coat_plastic_ball",  "coat_metal_ball",    "coat_furnace",
                "coat_metal_furnace",  "mapped_plate",       "mapped_furnace",     "mapped_flat"};
    }

    // The ball of radius r (a closed mesh, one-sided, outward) centred at c, its tight region.
    inline void add_sphere(Scene& s, const std::string& name, Vec3 c, Real r, int material,
                           int n_lat = 24, int n_lon = 48) {
        const int mesh = static_cast<int>(s.regions.size());
        const Vec3 top = c + Vec3{0.0, r, 0.0}, bottom = c - Vec3{0.0, r, 0.0};
        const auto ring = [&](int i, int j) {
            const Real th = PI * i / n_lat, ph = 2.0 * PI * (j % n_lon) / n_lon;
            return c + Vec3{r * std::sin(th) * std::cos(ph), r * std::cos(th),
                            -r * std::sin(th) * std::sin(ph)};
        };
        for (int j = 0; j < n_lon; ++j) {
            s.triangles.push_back({{top, ring(1, j), ring(1, j + 1)}, material, false, mesh});
            s.triangles.push_back(
                {{bottom, ring(n_lat - 1, j + 1), ring(n_lat - 1, j)}, material, false, mesh});
            for (int i = 1; i < n_lat - 1; ++i) {
                const Vec3 a = ring(i, j), b = ring(i, j + 1), cc = ring(i + 1, j + 1),
                           d = ring(i + 1, j);
                s.triangles.push_back({{a, d, cc}, material, false, mesh});
                s.triangles.push_back({{a, cc, b}, material, false, mesh});
            }
        }
        s.regions.push_back({name, c, {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}},
                             {r, r, r}});
    }

    // A horizontal rectangle at height y over [x0, x1] x [z0, z1], two-sided or looking up, in a
    // thin region of its own; its texture coordinates run `repeat` times over it.
    inline void add_screen(Scene& s, const std::string& name, Real y, Real x0, Real x1, Real z0,
                           Real z1, int material, bool two_sided, Real repeat) {
        const Vec3 a{x0, y, z0}, b{x1, y, z0}, c{x1, y, z1}, d{x0, y, z1};
        // (a, d, c) looks up (+y): (d - a) x (c - a) = (0,0,dz) x (dx,0,dz) = (0, dx dz, 0).
        Triangle t1{{a, d, c}, material, two_sided, -1};
        Triangle t2{{a, c, b}, material, two_sided, -1};
        t1.uv = {Vec2{0, 0}, Vec2{0, repeat}, Vec2{repeat, repeat}};
        t2.uv = {Vec2{0, 0}, Vec2{repeat, repeat}, Vec2{repeat, 0}};
        s.triangles.push_back(t1);
        s.triangles.push_back(t2);
        s.regions.push_back({name, {Real(0.5 * (x0 + x1)), y, Real(0.5 * (z0 + z1))},
                             {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}},
                             {Real(0.5 * (x1 - x0)), Real(0.04), Real(0.5 * (z1 - z0))}});
    }

    // A texture of 2 x 2 texels, RGBA: opaque on one diagonal, transparent on the other.
    inline int add_checker(Scene& s) {
        Texture t;
        t.image.width = 2;
        t.image.height = 2;
        t.image.channels = 4;
        t.image.bytes = {255, 255, 255, 255, 255, 255, 255, 0, 255, 255, 255, 0, 255, 255, 255, 255};
        t.nearest = true;
        s.textures.push_back(t);
        return static_cast<int>(s.textures.size()) - 1;
    }

    // A texture of normals (13.7), RGB, one texel a tilt `degrees` of the normal toward +x, -x, +y,
    // -y of the tangent frame (a 2 x 2 pattern), or one texel of the tilt toward +x (`single`).
    inline int add_normal_texture(Scene& s, Real degrees, bool single) {
        const auto texel = [&](Real dx, Real dy) {
            const Real a = degrees * PI / 180.0;
            const Real x = std::sin(a) * dx, y = std::sin(a) * dy, z = std::cos(a);
            return std::array<std::uint8_t, 3>{
                static_cast<std::uint8_t>(std::lround(255.0 * 0.5 * (x + 1.0))),
                static_cast<std::uint8_t>(std::lround(255.0 * 0.5 * (y + 1.0))),
                static_cast<std::uint8_t>(std::lround(255.0 * 0.5 * (z + 1.0)))};
        };
        Texture t;
        t.image.channels = 3;
        t.nearest = true;
        std::vector<std::array<std::uint8_t, 3>> texels;
        if (single) {
            t.image.width = t.image.height = 1;
            texels = {texel(1, 0)};
        } else {
            t.image.width = t.image.height = 2;
            texels = {texel(1, 0), texel(-1, 0), texel(0, 1), texel(0, -1)};
        }
        for (const auto& c : texels) {
            t.image.bytes.insert(t.image.bytes.end(), c.begin(), c.end());
        }
        s.textures.push_back(t);
        return static_cast<int>(s.textures.size()) - 1;
    }

    // The furnace's surface (a material that emits and reflects), or a plain grey one.
    inline Material furnace_surface(const Scene& s) {
        for (const Material& m : s.materials) {
            if (m.emitted.x > 0.0) {
                return m;
            }
        }
        Material m;
        m.rho = {0.5, 0.5, 0.5};
        return m;
    }

    inline Scene make(const std::string& name, int width, int height) {
        const bool furnace = name.find("furnace") != std::string::npos;
        Scene s = scene_by_name(furnace ? "furnace" : "room", width, height);
        s.name = name;
        // The room's lamp is at the ceiling above [1.5, 2.5] x [2, 3]; the furnace's room is the
        // same room (4 x 3 x 5).
        if (name.rfind("opacity", 0) == 0) {
            // In the furnace the screen is a lossless white reflector (it emits nothing and returns
            // 1 less 1e-9 of what arrives): it leaves the constant field as it is, covered or not.
            Material m;
            m.rho = furnace ? Colour{1.0 - 1e-9, 1.0 - 1e-9, 1.0 - 1e-9} : Colour{0.8, 0.6, 0.3};
            int screen_material = 0;
            const bool mask = name.find("mask") != std::string::npos;
            if (name == "opacity_opaque") {
                // The same screen with no opacity: opaque, two-sided (the comparison).
            } else if (mask) {
                m.opacity.mode = AlphaMode::MASK;
                m.opacity.cutoff = 0.5;
                m.opacity.texture = add_checker(s);
            } else {
                m.opacity.mode = AlphaMode::BLEND;
                // opacity_clear and opacity_full: alpha 0 and 1 (the comparisons of the extremes).
                m.opacity.factor = name == "opacity_clear" ? 0.0 : name == "opacity_full" ? 1.0 : 0.5;
            }
            s.materials.push_back(m);
            screen_material = static_cast<int>(s.materials.size()) - 1;
            const bool one_sided = name == "opacity_one_sided";
            add_screen(s, "screen", 2.4, 1.0, 3.0, 1.5, 3.5, screen_material, !one_sided,
                       mask ? 4.0 : 1.0);
        } else if (name.rfind("coat", 0) == 0) {
            Material m;
            if (furnace) {
                m = furnace_surface(s);
            }
            if (name == "coat_metal_ball" || name == "coat_metal_furnace") {
                m.rho = {0.9, 0.7, 0.3};
                m.emitted = {};  // a metallic-roughness surface does not emit (13.1)
                m.gltf = true;
                m.metallic = 1.0;
                m.roughness = 0.3;
            } else if (name == "coat_plastic_ball") {
                m.rho = {0.7, 0.15, 0.1};
                m.gltf = true;
                m.metallic = 0.0;
                m.roughness = 0.5;
            } else if (!furnace) {
                m.rho = {0.7, 0.2, 0.15};
            }
            m.coat.factor = 1.0;
            m.coat.roughness = 0.1;
            s.materials.push_back(m);
            add_sphere(s, "ball", {2.0, 0.5, 2.5}, 0.5, static_cast<int>(s.materials.size()) - 1);
        } else if (name.rfind("mapped", 0) == 0) {
            // A screen with a normal map: a Lambert plate of the room's grey under its lamp, or in
            // the furnace a lossless white reflector with the one tilted texel (what the map costs
            // it is the dropped share of 13.4's rule alone).
            Material m;
            m.rho = furnace ? Colour{1.0 - 1e-9, 1.0 - 1e-9, 1.0 - 1e-9} : Colour{0.8, 0.6, 0.3};
            m.normal.texture = add_normal_texture(s, 30.0, furnace);
            // mapped_flat: the same plate and texture with the map's scale 0 (a flat map).
            m.normal.scale = name == "mapped_flat" ? 0.0 : 1.0;
            s.materials.push_back(m);
            add_screen(s, "screen", 2.4, 1.0, 3.0, 1.5, 3.5, static_cast<int>(s.materials.size()) - 1,
                       false, 1.0);
        }
        return s;
    }

}  // namespace triangle_scenes
