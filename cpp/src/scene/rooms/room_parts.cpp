// The parts the room scenes are built from (docs/implementation.md 10): their definitions.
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

    namespace room_detail {


        int add_material(Scene& s, Colour rho, Colour emitted) {
            s.materials.push_back({rho, emitted});
            return static_cast<int>(s.materials.size()) - 1;
        }

        // The rectangle corner + a * ea + b * eb, (a, b) in [0, 1]^2, as two triangles
        // whose front side looks along `front` (which must be +-(ea x eb) up to
        // length).
        void add_quad(Scene& s, Vec3 corner, Vec3 ea, Vec3 eb, Vec3 front, int material,
                      int mesh) {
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

        // A lamp by its centre, its half-sizes and its radiance (grey).
        Lamp lamp_at(Real cx, Real cz, Real hx, Real hz, Real le) {
            return {cx - hx, cx + hx, cz - hz, cz + hz, le};
        }

        // The room [x0, x1] x [0, y1] x [z0, z1]: its slabs (the ceiling's only when
        // `ceiling`), its inner surfaces, the ceiling's leaving out the lamps, the
        // lamps.
        void add_room(Scene& s, Real x0, Real x1, Real y1, Real z0, Real z1,
                      const RoomColours& c, const std::vector<Lamp>& lamps,
                      bool ceiling) {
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

        int add_mirror(Scene& s, Colour k) {
            s.materials.push_back({k, {}, true});
            return static_cast<int>(s.materials.size()) - 1;
        }

        int add_rough(Scene& s, Colour c, Real metallic, Real roughness) {
            Material m;
            m.rho = c;
            m.gltf = true;
            m.metallic = metallic;
            m.roughness = roughness;
            s.materials.push_back(m);
            return static_cast<int>(s.materials.size()) - 1;
        }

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

    }  // namespace room_detail

}  // namespace bolt
