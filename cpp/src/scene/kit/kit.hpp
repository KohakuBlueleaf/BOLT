// The kit's building blocks (private to scene/): the builder of a scene by slabs, regions,
// closed meshes, lamps, fog and glTF-read parts; the small colour and image helpers.
//
// THE RULE OF THE MODULE, a relation between regions: a face that two regions share is ONE number, written by
// ONE expression on both sides. A region's bound is the number a scene wrote (the lo and hi of a solid or a slab,
// the c - r and c + r of a ball), never a corner read back from a mesh (a corner is made by 0.5 (lo + hi) and
// 0.5 (hi - lo) and differs from what was written by an ulp or two, differently on each side); the margin of an
// object is added to that number once; and where two regions are meant to touch, the scene writes the shared
// coordinate once, as a variable, and hands it to both (Edge, below), with no margin on that side. A mesh's
// bounding box is read back only where no written box exists (a surface of revolution, a height body).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

#include "bolt/core/squares.hpp"
#include "bolt/scene/scenes.hpp"

namespace bolt {

    namespace kit_detail {

        constexpr Vec3 X{1.0, 0.0, 0.0};
        constexpr Vec3 Y{0.0, 1.0, 0.0};
        constexpr Vec3 Z{0.0, 0.0, 1.0};
        constexpr Real MARGIN = 0.02;

        // A bound of a region the scene writes itself: the coordinate `value` of the face along `axis` (0, 1, 2),
        // its upper face when `high`. It takes the place of the bound the object would have by its meshes and
        // its margin: the face is shared with another region, which is given the same variable.
        struct Edge {
            int axis;
            bool high;
            Real value;
        };
        inline void set_bound(Vec3& lo, Vec3& hi, const Edge& e) {
            Vec3& v = e.high ? hi : lo;
            (e.axis == 0 ? v.x : e.axis == 1 ? v.y : v.z) = e.value;
        }

        struct Rgb {
            Real r, g, b;
        };

        // The kit's diffuse surface of base colour c is a Lambert surface of rho c
        // (the glTF default dielectric, metallic 0 and roughness 1, taken as Lambert);
        // its metal of roughness 0 is a mirror of rho c; its emissive material has base
        // colour 0, so rho 0 and the emitted radiance colour x strength.
        class Kit {
        public:
            explicit Kit(const std::string& name) { scene.name = name; }
            Scene scene;

            int diffuse(Rgb c) { return add({{c.r, c.g, c.b}, {}, false}); }
            int mirror(Rgb c) { return add({{c.r, c.g, c.b}, {}, true}); }
            int emissive(Rgb colour, Real strength) {
                return add({{}, {strength * colour.r, strength * colour.g, strength * colour.b},
                            false});
            }

            // The texture t, and a diffuse surface of base colour `factor` x its texel.
            int texture(Texture t) {
                scene.textures.push_back(std::move(t));
                return static_cast<int>(scene.textures.size()) - 1;
            }
            // A metallic-roughness surface (docs/implementation.md 13.1) of base colour c
            // (times the texture where texture >= 0). A channel of 1 is taken as 0.99: a
            // base colour below 1 is the repository's rule.
            int rough(Rgb c, Real metallic, Real roughness, int texture = -1) {
                auto below = [](Real v) { return v < 1.0 ? v : Real(0.99); };
                Material m;
                m.rho = {below(c.r), below(c.g), below(c.b)};
                m.gltf = true;
                m.metallic = metallic;
                m.roughness = roughness;
                m.base_texture = texture;
                scene.materials.push_back(m);
                return static_cast<int>(scene.materials.size()) - 1;
            }
            // A smooth dielectric (docs/implementation.md 13.2) of base colour c (a channel
            // of 1 is taken as 0.99), index `ior`, volume attenuation sigma a channel.
            int glass(Rgb c, Real ior = 1.5, Colour attenuation = {}) {
                auto below = [](Real v) { return v < 1.0 ? v : Real(0.99); };
                Material m;
                m.rho = {below(c.r), below(c.g), below(c.b)};
                m.gltf = true;
                m.transmission = 1.0;
                m.roughness = 0.0;
                m.ior = ior;
                m.attenuation = attenuation;
                scene.materials.push_back(m);
                return static_cast<int>(scene.materials.size()) - 1;
            }
            int diffuse_textured(Rgb factor, int texture) {
                return add({{factor.r, factor.g, factor.b}, {}, false, texture});
            }

            // The rectangle corner + a ea + b eb as two triangles looking along `front`;
            // uv: the texture coordinates of corner, corner + ea, corner + ea + eb,
            // corner + eb.
            void quad(Vec3 corner, Vec3 ea, Vec3 eb, Vec3 front, int material, int mesh,
                      std::array<Vec2, 4> uv = {}) {
                if (dot(cross(ea, eb), front) < 0.0) {
                    std::swap(ea, eb);
                    std::swap(uv[1], uv[3]);
                }
                const Vec3 p0 = corner, p1 = corner + ea, p2 = corner + ea + eb,
                           p3 = corner + eb;
                scene.triangles.push_back(
                    {{p0, p1, p2}, material, false, mesh, {uv[0], uv[1], uv[2]}});
                scene.triangles.push_back(
                    {{p0, p2, p3}, material, false, mesh, {uv[0], uv[2], uv[3]}});
            }

            // A closed box (outward normals) of the oriented box; no region.
            // With uv_per_metre > 0 (an axis-aligned box) a face's coordinates are its
            // own two axes' positions (axis (a + 1) % 3 for u, (a + 2) % 3 for v, from
            // `uv_origin`) times uv_per_metre.
            void solid(Vec3 centre, std::array<Vec3, 3> axis, Vec3 half, int material,
                       Real uv_per_metre = 0.0, Vec3 uv_origin = {}) {
                const Region r{"", centre, axis, half};
                const int mesh = meshes++;
                for (int f = 0; f < Region::FACES; ++f) {
                    const RegionFace face = r.face(f);
                    std::array<Vec2, 4> uv{};
                    if (uv_per_metre > 0.0) {
                        const int a = f / 2, b = (a + 1) % 3, c = (a + 2) % 3;
                        const Vec3 corner[4] = {face.origin, face.origin + face.eu,
                                                face.origin + face.eu + face.ev,
                                                face.origin + face.ev};
                        for (int k = 0; k < 4; ++k) {
                            uv[static_cast<std::size_t>(k)] = {
                                (corner[k][b] - uv_origin[b]) * uv_per_metre,
                                (corner[k][c] - uv_origin[c]) * uv_per_metre};
                        }
                    }
                    quad(face.origin, face.eu, face.ev, face.normal, material, mesh, uv);
                }
            }
            void solid(Vec3 lo, Vec3 hi, int material, Real uv_per_metre = 0.0,
                       Vec3 uv_origin = {}) {
                const std::size_t first = scene.triangles.size();
                solid(0.5 * (lo + hi), {X, Y, Z}, 0.5 * (hi - lo), material, uv_per_metre,
                      uv_origin);
                written_.push_back({first, scene.triangles.size(), lo, hi});
            }

            // A slab: a closed box that is its own region.
            void slab(const std::string& name, Vec3 lo, Vec3 hi, int material,
                      Real uv_per_metre = 0.0) {
                solid(lo, hi, material, uv_per_metre);
                region(name, lo, hi);
            }

            void region(const std::string& name, Vec3 lo, Vec3 hi) {
                scene.regions.push_back({name, 0.5 * (lo + hi), {X, Y, Z}, 0.5 * (hi - lo)});
            }

            // A closed body over the rectangle [lo.x, hi.x] x [lo.z, hi.z] with a flat bottom at
            // lo.y and a top that is the height surface y = h(x, z), tessellated as n x n quads
            // of a regular grid (the bottom likewise, the four sides as strips of n quads on
            // the same border vertices, so that every edge is shared by exactly two triangles).
            // `height(x, z)` gives {h, dh/dx, dh/dz}; the top's corners carry the unit normals
            // (-dh/dx, 1, -dh/dz) normalised (smooth shading), the other faces are flat. A
            // closed mesh; no region.
            void height_body(Vec3 lo, Vec3 hi, int n, int material,
                             const std::function<std::array<Real, 3>(Real, Real)>& height) {
                const int mesh = meshes++;
                const std::size_t N = static_cast<std::size_t>(n) + 1;
                std::vector<Vec3> top(N * N), bottom(N * N), top_normal(N * N);
                for (std::size_t i = 0; i < N; ++i) {
                    for (std::size_t j = 0; j < N; ++j) {
                        const Real x = lo.x + (hi.x - lo.x) * Real(i) / Real(n);
                        const Real z = lo.z + (hi.z - lo.z) * Real(j) / Real(n);
                        const std::array<Real, 3> h = height(x, z);
                        top[i * N + j] = {x, h[0], z};
                        bottom[i * N + j] = {x, lo.y, z};
                        top_normal[i * N + j] = normalize(Vec3{-h[1], Real(1.0), -h[2]});
                    }
                }
                // One triangle whose counter-clockwise normal looks along `out` (the corners
                // are swapped, with their normals, when it does not).
                auto add = [&](std::array<Vec3, 3> p, std::array<Vec3, 3> nrm, Vec3 out) {
                    if (dot(cross(p[1] - p[0], p[2] - p[0]), out) < 0.0) {
                        std::swap(p[1], p[2]);
                        std::swap(nrm[1], nrm[2]);
                    }
                    scene.triangles.push_back({p, material, false, mesh, {}, nrm});
                };
                const Vec3 none{};
                for (std::size_t i = 0; i < N - 1; ++i) {
                    for (std::size_t j = 0; j < N - 1; ++j) {
                        const std::size_t a = i * N + j, b = (i + 1) * N + j, c = (i + 1) * N + j + 1,
                                          d = i * N + j + 1;
                        add({top[a], top[b], top[c]}, {top_normal[a], top_normal[b], top_normal[c]}, Y);
                        add({top[a], top[c], top[d]}, {top_normal[a], top_normal[c], top_normal[d]}, Y);
                        add({bottom[a], bottom[b], bottom[c]}, {none, none, none}, -1.0 * Y);
                        add({bottom[a], bottom[c], bottom[d]}, {none, none, none}, -1.0 * Y);
                    }
                }
                // The sides: the strip along one border, from index `first` stepping by `step`.
                auto side = [&](std::size_t first, std::size_t step, Vec3 out) {
                    for (std::size_t m = 0; m + 1 < N; ++m) {
                        const std::size_t a = first + m * step, b = first + (m + 1) * step;
                        add({bottom[a], bottom[b], top[b]}, {none, none, none}, out);
                        add({bottom[a], top[b], top[a]}, {none, none, none}, out);
                    }
                };
                side(0, N, -1.0 * Z);              // j = 0
                side(N - 1, N, Z);                 // j = n
                side(0, 1, -1.0 * X);              // i = 0
                side((N - 1) * N, 1, X);           // i = n
            }

            // The tessellated ball (96 x 192), a closed mesh. A ball is a smooth surface: every
            // corner carries the sphere's own normal there (the radial direction), so the law's
            // frame turns continuously over it (docs/implementation.md 13.4) and a mirror ball
            // shows one image, not one a facet.
            // With `textured`, the coordinates are the longitude (u, from the +x axis
            // towards +z) and the colatitude (v, 0 at the top).
            void ball(Vec3 c, Real r, int material, bool textured = false) {
                const std::size_t first_triangle = scene.triangles.size();
                const int mesh = meshes++;
                constexpr int n_lat = 96, n_lon = 192;
                auto ring = [&](int i, int j) {
                    const Real th = PI * i / n_lat, ph = 2.0 * PI * (j % n_lon) / n_lon;
                    return c + Vec3{r * std::sin(th) * std::cos(ph), r * std::cos(th),
                                    -r * std::sin(th) * std::sin(ph)};
                };
                const Vec3 top = c + Vec3{0.0, r, 0.0}, bottom = c - Vec3{0.0, r, 0.0};
                // The coordinates of ring i at step j: the longitude runs the way z does.
                auto at = [&](int i, int j) {
                    return textured ? Vec2{static_cast<Real>(n_lon - j) / n_lon,
                                           static_cast<Real>(i) / n_lat}
                                    : Vec2{};
                };
                for (int j = 0; j < n_lon; ++j) {
                    push({top, ring(1, j), ring(1, j + 1)}, material, mesh,
                         {at(0, j), at(1, j), at(1, j + 1)});
                    push({bottom, ring(n_lat - 1, j + 1), ring(n_lat - 1, j)}, material,
                         mesh, {at(n_lat, j), at(n_lat - 1, j + 1), at(n_lat - 1, j)});
                    for (int i = 1; i < n_lat - 1; ++i) {
                        const Vec3 a = ring(i, j), b = ring(i, j + 1),
                                   cc = ring(i + 1, j + 1), d = ring(i + 1, j);
                        push({a, d, cc}, material, mesh,
                             {at(i, j), at(i + 1, j), at(i + 1, j + 1)});
                        push({a, cc, b}, material, mesh,
                             {at(i, j), at(i + 1, j + 1), at(i, j + 1)});
                    }
                }
                for (Triangle& t : scene.triangles) {
                    if (t.mesh == mesh) {
                        for (int k = 0; k < 3; ++k) {
                            t.normal[static_cast<std::size_t>(k)] =
                                normalize(t.p[static_cast<std::size_t>(k)] - c);
                        }
                    }
                }
                written_.push_back({first_triangle, scene.triangles.size(), Vec3{c.x - r, c.y - r, c.z - r},
                                    Vec3{c.x + r, c.y + r, c.z + r}});
            }

            // The surface of revolution of the profile (r, y) from its first point to its
            // last (both on the axis, r = 0) about the axis through (cx, cz), `segments`
            // steps, a closed mesh; outward is the right-hand normal (dy, -dr) of the
            // profile's direction of travel.
            void lathe(Real cx, Real cz, const std::vector<Vec2>& profile, int segments,
                       int material) {
                const int mesh = meshes++;
                auto at = [&](std::size_t i, int j) {
                    const Real ph = 2.0 * PI * (j % segments) / segments;
                    return Vec3{cx + profile[i].x * std::cos(ph), profile[i].y,
                                cz - profile[i].x * std::sin(ph)};
                };
                for (std::size_t i = 0; i + 1 < profile.size(); ++i) {
                    const Real dr = profile[i + 1].x - profile[i].x,
                               dy = profile[i + 1].y - profile[i].y;
                    for (int j = 0; j < segments; ++j) {
                        const Real ph = 2.0 * PI * (j + 0.5) / segments;
                        const Vec3 out{dy * std::cos(ph), -dr, -dy * std::sin(ph)};
                        const std::array<Vec3, 4> q = {at(i, j), at(i, j + 1), at(i + 1, j + 1),
                                                       at(i + 1, j)};
                        for (const std::array<int, 3>& t :
                             {std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 3}}) {
                            std::array<Vec3, 3> p{q[static_cast<std::size_t>(t[0])],
                                                  q[static_cast<std::size_t>(t[1])],
                                                  q[static_cast<std::size_t>(t[2])]};
                            const Vec3 n = cross(p[1] - p[0], p[2] - p[0]);
                            if (dot(n, n) == 0.0) {
                                continue;  // a corner on the axis: no area
                            }
                            if (dot(n, out) < 0.0) {
                                std::swap(p[1], p[2]);
                            }
                            push(p, material, mesh);
                        }
                    }
                }
            }

            // The capped cylinder of radius r from y0 to y1 about the axis through
            // (cx, cz), 96 segments, a closed mesh.
            // With `textured`: u the angle (the way z runs), v the distance along the
            // profile bottom centre, bottom rim, top rim, top centre, over its length.
            void drum(Real cx, Real cz, Real r, Real y0, Real y1, int material,
                      bool textured = false) {
                const int mesh = meshes++;
                constexpr int n = 96;
                auto rim = [&](int j, Real y) {
                    const Real ph = 2.0 * PI * (j % n) / n;
                    return Vec3{cx + r * std::cos(ph), y, cz - r * std::sin(ph)};
                };
                const Vec3 bottom{cx, y0, cz}, top{cx, y1, cz};
                const Real total = 2.0 * r + (y1 - y0), v1 = r / total, v2 = (r + y1 - y0) / total;
                auto at = [&](int j, Real v) {
                    return textured ? Vec2{static_cast<Real>(n - j) / n, v} : Vec2{};
                };
                for (int j = 0; j < n; ++j) {
                    push({top, rim(j, y1), rim(j + 1, y1)}, material, mesh,
                         {at(j, 1.0), at(j, v2), at(j + 1, v2)});
                    push({bottom, rim(j + 1, y0), rim(j, y0)}, material, mesh,
                         {at(j, 0.0), at(j + 1, v1), at(j, v1)});
                    push({rim(j, y0), rim(j + 1, y1), rim(j, y1)}, material, mesh,
                         {at(j, v1), at(j + 1, v2), at(j, v2)});
                    push({rim(j, y0), rim(j + 1, y0), rim(j + 1, y1)}, material, mesh,
                         {at(j, v1), at(j + 1, v1), at(j + 1, v2)});
                }
            }

            // The region round the triangles from `first` on: the union of the boxes the scene wrote for them (a solid's
            // lo and hi, a ball's c - r and c + r) and, for triangles no written box covers, the box of their vertices;
            // grown by `margin` on every side, but the bottom when `standing`; where `edges` gives a bound, that number
            // is the bound (no margin there): a face shared with another region (the rule at the head of this file).
            void object(const std::string& name, std::size_t first, bool standing, Real margin = MARGIN,
                        std::initializer_list<Edge> edges = {}) {
                Vec3 lo{}, hi{};
                bool any = false;
                const auto include = [&](Vec3 a, Vec3 b) {
                    lo = any ? Vec3{std::min(lo.x, a.x), std::min(lo.y, a.y), std::min(lo.z, a.z)} : a;
                    hi = any ? Vec3{std::max(hi.x, b.x), std::max(hi.y, b.y), std::max(hi.z, b.z)} : b;
                    any = true;
                };
                for (const WrittenBox& w : written_) {
                    if (w.first >= first) {
                        include(w.lo, w.hi);
                    }
                }
                for (std::size_t i = first; i < scene.triangles.size(); ++i) {
                    bool covered = false;
                    for (const WrittenBox& w : written_) {
                        covered = covered || (w.first >= first && i >= w.first && i < w.last);
                    }
                    if (!covered) {
                        for (const Vec3& p : scene.triangles[i].p) {
                            include(p, p);
                        }
                    }
                }
                lo = {lo.x - margin, standing ? lo.y : lo.y - margin, lo.z - margin};
                hi = hi + Vec3{margin, margin, margin};
                for (const Edge& e : edges) {
                    set_bound(lo, hi, e);
                }
                region(name, lo, hi);
            }
            // A homogeneous medium filling the box lo..hi as a region of its own: its
            // extinction is `thickness` (the optical thickness across the box) over the
            // box's mean edge.
            void fog(const std::string& name, Vec3 lo, Vec3 hi, Real thickness,
                     Colour albedo, Real g) {
                region(name, lo, hi);
                const Vec3 e = hi - lo;
                scene.media.push_back({static_cast<int>(scene.regions.size()) - 1,
                                       Real(thickness / ((e.x + e.y + e.z) / 3.0)), albedo, g,
                                       {}});
            }
            // Appends the scene `o` read from a glTF file written by the kit: its materials
            // and textures (the texture indices shifted), triangles (material and mesh
            // numbers shifted) and regions.
            void append(const Scene& o) {
                const int m0 = static_cast<int>(scene.materials.size());
                const int t0 = static_cast<int>(scene.textures.size());
                auto shift = [&](int& t) {
                    if (t >= 0) {
                        t += t0;
                    }
                };
                for (Material m : o.materials) {
                    shift(m.base_texture);
                    shift(m.opacity.texture);
                    shift(m.coat.factor_texture);
                    shift(m.coat.roughness_texture);
                    scene.materials.push_back(m);
                }
                for (const Texture& t : o.textures) {
                    scene.textures.push_back(t);
                }
                int top = -1;
                for (Triangle t : o.triangles) {
                    t.material += m0;
                    if (t.mesh >= 0) {
                        top = std::max(top, t.mesh);
                        t.mesh += meshes;
                    }
                    scene.triangles.push_back(t);
                }
                meshes += top + 1;
                for (const Region& r : o.regions) {
                    scene.regions.push_back(r);
                }
            }
            std::size_t mark() const { return scene.triangles.size(); }

            // A wall of the box lo..hi cut by the openings (a, b along `along`, from y0
            // to y1) into slabs.
            struct Opening {
                Real a, b, y0, y1;
            };
            void wall(const std::string& name, Vec3 lo, Vec3 hi, int along,
                      std::vector<Opening> openings, int material, Real uv_per_metre = 0.0) {
                std::sort(openings.begin(), openings.end(),
                          [](const Opening& p, const Opening& q) { return p.a < q.a; });
                int piece = 0;
                auto add = [&](Real a0, Real a1, Real y0, Real y1) {
                    if (!(a1 > a0) || !(y1 > y0)) {
                        return;
                    }
                    Vec3 l = lo, h = hi;
                    (along == 0 ? l.x : l.z) = a0;
                    (along == 0 ? h.x : h.z) = a1;
                    l.y = y0;
                    h.y = y1;
                    slab(name + "." + std::to_string(piece++), l, h, material, uv_per_metre);
                };
                Real at = along == 0 ? lo.x : lo.z;
                for (const Opening& o : openings) {
                    add(at, o.a, lo.y, hi.y);
                    add(o.a, o.b, lo.y, o.y0);
                    add(o.a, o.b, o.y1, hi.y);
                    at = o.b;
                }
                add(at, along == 0 ? hi.x : hi.z, lo.y, hi.y);
            }

            // A camera looking from eye at target with the VERTICAL field of view
            // fov_y_degrees; up is +y.
            void camera(Vec3 eye, Vec3 target, Real fov_y_degrees, int width, int height) {
                Camera c = look_at(eye, target, 90.0, width, height);
                c.tan_half_y = std::tan(0.5 * fov_y_degrees * PI / 180.0);
                c.tan_half_x =
                    c.tan_half_y * static_cast<Real>(width) / static_cast<Real>(height);
                scene.camera = c;
            }

            int meshes = 0;

        private:
            // The boxes the scene wrote, with the triangles [first, last) made for each (a solid's lo and hi, a ball's
            // c - r and c + r): what object() takes its region from.
            struct WrittenBox {
                std::size_t first, last;
                Vec3 lo, hi;
            };
            std::vector<WrittenBox> written_;

            int add(Material m) {
                scene.materials.push_back(m);
                return static_cast<int>(scene.materials.size()) - 1;
            }
            void push(std::array<Vec3, 3> p, int material, int mesh,
                      std::array<Vec2, 3> uv = {}) {
                scene.triangles.push_back({p, material, false, mesh, uv});
            }
        };

        // An sRGB 8-bit image of size x size, the linear colour at (u, v) from `colour`.
        template <class F>
        Texture image_of(int size, bool nearest, F colour) {
            auto encode = [](Real linear) {
                const Real v = std::min<Real>(1.0, std::max<Real>(0.0, linear));
                const Real e = v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
                return static_cast<std::uint8_t>(std::lround(e * 255.0));
            };
            Texture t;
            t.image.width = t.image.height = size;
            t.image.channels = 3;
            t.nearest = nearest;
            for (int y = 0; y < size; ++y) {
                for (int x = 0; x < size; ++x) {
                    const Rgb c = colour((x + 0.5) / size, (y + 0.5) / size);
                    t.image.bytes.push_back(encode(c.r));
                    t.image.bytes.push_back(encode(c.g));
                    t.image.bytes.push_back(encode(c.b));
                }
            }
            return t;
        }

        inline Rgb mix(Rgb a, Rgb b, Real t) {
            return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t};
        }

        // Value noise in [0, 1) at a lattice point, and its smooth fractal sum.
        inline Real hash01(int x, int y, int seed) {
            std::uint32_t h = static_cast<std::uint32_t>(x) * 374761393u +
                              static_cast<std::uint32_t>(y) * 668265263u +
                              static_cast<std::uint32_t>(seed) * 2246822519u;
            h = (h ^ (h >> 13)) * 1274126177u;
            h ^= h >> 16;
            return static_cast<Real>(h & 0xffffffu) / static_cast<Real>(0x1000000);
        }
        inline Real fractal(Real x, Real y, int octaves, int seed) {
            Real sum = 0.0, amplitude = 0.5, norm = 0.0;
            for (int o = 0; o < octaves; ++o) {
                const int xi = static_cast<int>(std::floor(x)), yi = static_cast<int>(std::floor(y));
                const Real tx = x - xi, ty = y - yi;
                const Real fx = tx * tx * (3.0 - 2.0 * tx), fy = ty * ty * (3.0 - 2.0 * ty);
                const Real a = hash01(xi, yi, seed + o), b = hash01(xi + 1, yi, seed + o),
                           c = hash01(xi, yi + 1, seed + o), d = hash01(xi + 1, yi + 1, seed + o);
                sum += amplitude * (a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy);
                norm += amplitude;
                amplitude *= 0.5;
                x *= 2.0;
                y *= 2.0;
            }
            return sum / norm;
        }

        // A vector from three numbers of any floating type (a brace of Reals would narrow them).
        inline Vec3 vec(Real x, Real y, Real z) {
            return {x, y, z};
        }

        // The code of a linear value in an sRGB 8-bit image.
        inline std::uint8_t srgb_code(Real linear) {
            const Real v = std::min<Real>(1.0, std::max<Real>(0.0, linear));
            const Real e = v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1.0 / 2.4) - 0.055;
            return static_cast<std::uint8_t>(std::lround(e * 255.0));
        }


    }  // namespace kit_detail

}  // namespace bolt
