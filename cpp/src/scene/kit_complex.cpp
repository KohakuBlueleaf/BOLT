// The reading room, the arcade and the workshop of the scene kit (docs/implementation.md 10.1),
// in the kit's cutting: slabs for the shell, an asset a region (the box the kit gives it, or the
// box round its triangles), placed many times where the kit places it many times. The shapes are
// this repository's own, written from the sizes and profiles of the kit's descriptions; the
// textures are its own patterns (the kit's colours and scales).
#include "kit_complex.hpp"

#include <cmath>

#include "bolt/scene/vertex_normals.hpp"
#include "kit.hpp"
#include "kit_props.hpp"

namespace bolt {

    namespace {

        using namespace kit_detail;

        // The kit and the curved meshes that get vertex normals when the scene is done.
        class Builder {
        public:
            Builder(const std::string& name) : k(name) {}
            Kit k;
            std::vector<int> curved;

            // One part of an asset: a shape and its material.
            struct Part {
                Shape shape;
                int material;
            };
            struct Asset {
                std::vector<Part> parts;
                bool exact = false;  // the region is the kit's own box (lo, hi), no margin
                Vec3 lo{}, hi{};
                Real margin = 0.02;
                bool standing = true;
            };

            // The asset placed at `at`, turned by `quarter` quarter turns about the vertical,
            // its region named `name`.
            void place(const Asset& a, Vec3 at, int quarter, const std::string& name) {
                static const Real C[4] = {1, 0, -1, 0}, S[4] = {0, 1, 0, -1};
                const Real c = C[((quarter % 4) + 4) % 4], s = S[((quarter % 4) + 4) % 4];
                auto place_point = [&](Vec3 p) {
                    return Vec3{Real(c * p.x + s * p.z + at.x), Real(p.y + at.y), Real(-s * p.x + c * p.z + at.z)};
                };
                Vec3 lo = a.lo, hi = a.hi;
                if (!a.exact) {
                    bool first = true;
                    for (const Part& part : a.parts) {
                        for (const Shell& sh : part.shape.shells) {
                            for (const auto& t : sh.p) {
                                for (const Vec3& p : t) {
                                    if (first) {
                                        lo = hi = p;
                                        first = false;
                                    }
                                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                                }
                            }
                        }
                    }
                    lo = {lo.x - a.margin, a.standing ? lo.y : lo.y - a.margin, lo.z - a.margin};
                    hi = hi + Vec3{a.margin, a.margin, a.margin};
                }
                Vec3 rlo = place_point(lo), rhi = rlo;
                for (int m = 1; m < 8; ++m) {
                    const Vec3 corner{(m & 1) ? hi.x : lo.x, (m & 2) ? hi.y : lo.y, (m & 4) ? hi.z : lo.z};
                    const Vec3 q = place_point(corner);
                    rlo = {std::min(rlo.x, q.x), std::min(rlo.y, q.y), std::min(rlo.z, q.z)};
                    rhi = {std::max(rhi.x, q.x), std::max(rhi.y, q.y), std::max(rhi.z, q.z)};
                }
                for (const Part& part : a.parts) {
                    for (const Shell& sh : part.shape.shells) {
                        const int mesh = k.meshes++;
                        if (sh.curved) {
                            curved.push_back(mesh);
                        }
                        for (std::size_t i = 0; i < sh.p.size(); ++i) {
                            k.scene.triangles.push_back({{place_point(sh.p[i][0]), place_point(sh.p[i][1]),
                                                          place_point(sh.p[i][2])},
                                                         part.material, false, mesh, sh.uv[i]});
                        }
                    }
                }
                k.region(name, rlo, rhi);
            }

            Scene done() {
                for (const int m : curved) {
                    smooth_shade(k.scene, m, 45.0);
                }
                return k.scene;
            }
        };

        // A texture and the base colour factor that goes with it: the picture is the kit's colour
        // divided by its largest value in each channel and the factor is that value, so that the
        // product is the kit's colour and a material's albedo bound is the colour's, not 1.
        struct Tex {
            int index;
            Rgb factor;
        };

        // The kit's material names over the repository's laws.
        struct Materials {
            Kit& k;
            int diffuse(Rgb c) { return k.diffuse(c); }
            int textured(const Tex& t) { return k.diffuse_textured(t.factor, t.index); }
            int plastic(Rgb c, Real roughness) { return k.rough(c, 0.0, roughness); }
            int plastic(Real roughness, const Tex& t) { return k.rough(t.factor, 0.0, roughness, t.index); }
            int metal(Rgb c, Real roughness) { return k.rough(c, 1.0, roughness); }
            // A base of roughness `base` under a coat of factor 1 and roughness `coat`.
            int coated(Rgb c, Real base, Real coat) {
                const int m = k.rough(c, 0.0, base);
                k.scene.materials[static_cast<std::size_t>(m)].coat.factor = 1.0;
                k.scene.materials[static_cast<std::size_t>(m)].coat.roughness = coat;
                return m;
            }
            int glass(Rgb tint, Rgb attenuation = {1, 1, 1}, Real distance = 0.0) {
                Colour sigma{};
                if (distance > 0.0) {
                    sigma = {Real(-std::log(attenuation.r) / distance), Real(-std::log(attenuation.g) / distance),
                             Real(-std::log(attenuation.b) / distance)};
                }
                return k.glass(tint, 1.5, sigma);
            }
            int emissive(Rgb c, Real strength) { return k.emissive(c, strength); }
            int with_normal(int material, int tex, Real scale) {
                k.scene.materials[static_cast<std::size_t>(material)].normal.texture = tex;
                k.scene.materials[static_cast<std::size_t>(material)].normal.scale = scale;
                return material;
            }
        };

        template <class F>
        Tex make_texture(Kit& k, int size, F colour) {
            std::vector<Rgb> c;
            Rgb top{0.0, 0.0, 0.0};
            for (int y = 0; y < size; ++y) {
                for (int x = 0; x < size; ++x) {
                    c.push_back(colour((x + 0.5) / size, (y + 0.5) / size));
                    top = {std::max(top.r, c.back().r), std::max(top.g, c.back().g), std::max(top.b, c.back().b)};
                }
            }
            auto cap = [](Real v) { return v < 0.99 ? v : Real(0.99); };
            const Rgb factor{cap(top.r), cap(top.g), cap(top.b)};
            auto at = [&](int x, int y) {
                const Rgb v = c[static_cast<std::size_t>(y * size + x)];
                return Rgb{factor.r > 0.0 ? Real(v.r / factor.r) : Real(0.0), factor.g > 0.0 ? Real(v.g / factor.g) : Real(0.0),
                           factor.b > 0.0 ? Real(v.b / factor.b) : Real(0.0)};
            };
            return {k.texture(image_of(size, false, [&](Real u, Real v) {
                        return at(std::min(size - 1, static_cast<int>(u * size)), std::min(size - 1, static_cast<int>(v * size)));
                    })),
                    factor};
        }

        // The textures: this repository's own patterns, the kit's colours and scales.
        Tex noise_texture(Kit& k, int size, Real scale, Rgb a, Rgb b, int seed) {
            return make_texture(k, size, [=](Real u, Real v) {
                const Real n00 = fractal(u * scale, v * scale, 5, seed), n10 = fractal((u - 1) * scale, v * scale, 5, seed),
                           n01 = fractal(u * scale, (v - 1) * scale, 5, seed),
                           n11 = fractal((u - 1) * scale, (v - 1) * scale, 5, seed);
                const Real n = (n00 * (1 - u) + n10 * u) * (1 - v) + (n01 * (1 - u) + n11 * u) * v;
                return mix(a, b, std::min<Real>(1.0, std::max<Real>(0.0, (n - 0.3) / 0.4)));
            });
        }

        Tex wood_texture(Kit& k, int size, Rgb light, Rgb dark, int planks, int seed) {
            return make_texture(k, size, [=](Real u, Real v) {
                const int plank = static_cast<int>(u * planks);
                const Real grain = std::sin(2.0 * PI * (5.0 * v + 3.0 * fractal(u * planks, v * 3.0, 4, seed + plank)));
                const Real edge = std::fabs(u * planks - plank - 0.5) > 0.47 ? 0.5 : 1.0;
                return mix(dark, light, edge * (0.5 + 0.5 * grain));
            });
        }

        Tex stripes_texture(Kit& k, int size, int count, Rgb a, Rgb b, bool vertical) {
            return make_texture(k, size, [=](Real u, Real v) {
                return static_cast<int>((vertical ? u : v) * count) % 2 == 0 ? a : b;
            });
        }

        Tex marble_texture(Kit& k, int size, Rgb base, Rgb vein, int tiles, int seed) {
            return make_texture(k, size, [=](Real u, Real v) {
                const Real n = fractal(u * tiles * 2.0, v * tiles * 2.0, 5, seed);
                const Real t = std::pow(std::fabs(std::sin(PI * (3.0 * n + 2.0 * u * tiles))), 12.0);
                return mix(base, vein, t);
            });
        }

        // An RGBA picture of a leaf-green board with round holes (alpha 0) on a lattice of
        // `holes` a row.
        Tex holes_texture(Kit& k, int size, int holes, Rgb colour) {
            Texture t;
            t.image.width = t.image.height = size;
            t.image.channels = 4;
            for (int y = 0; y < size; ++y) {
                for (int x = 0; x < size; ++x) {
                    const Real u = (x + 0.5) / size * holes, v = (y + 0.5) / size * holes;
                    const Real du = u - std::floor(u) - 0.5, dv = v - std::floor(v) - 0.5;
                    t.image.bytes.insert(t.image.bytes.end(), {255, 255, 255});
                    t.image.bytes.push_back(du * du + dv * dv < 0.09 ? 0 : 255);
                }
            }
            return {k.texture(t), colour};
        }

        // A tangent-space normal map (linear bytes) of the slopes `sx`, `sy` at (u, v): the
        // normal (-sx, -sy, 1) normalised.
        template <class F>
        int normal_texture(Kit& k, int size, F slopes) {
            Texture t;
            t.image.width = t.image.height = size;
            t.image.channels = 3;
            for (int y = 0; y < size; ++y) {
                for (int x = 0; x < size; ++x) {
                    const Vec2 s = slopes((x + 0.5) / size, (y + 0.5) / size);
                    const Vec3 n = normalize(Vec3{Real(-s.x), Real(-s.y), 1.0});
                    for (const Real c : {n.x, n.y, n.z}) {
                        t.image.bytes.push_back(static_cast<std::uint8_t>(std::lround((0.5 * c + 0.5) * 255.0)));
                    }
                }
            }
            return k.texture(t);
        }

        // Grooves between tiles (the lattice of `tiles` a side, a groove of `groove` of a
        // tile) and planks (columns with a groove at each edge): slopes of strength `strength`.
        int tiles_normal(Kit& k, int size, int tiles, Real groove, Real strength) {
            return normal_texture(k, size, [=](Real u, Real v) {
                const Real fu = u * tiles - std::floor(u * tiles), fv = v * tiles - std::floor(v * tiles);
                const Real sx = fu < groove ? -1.0 : fu > 1.0 - groove ? 1.0 : 0.0;
                const Real sy = fv < groove ? -1.0 : fv > 1.0 - groove ? 1.0 : 0.0;
                return Vec2{Real(0.5 * strength * sx), Real(0.5 * strength * sy)};
            });
        }

        int planks_normal(Kit& k, int size, int planks, Real strength) {
            return normal_texture(k, size, [=](Real u, Real v) {
                const Real fu = u * planks - std::floor(u * planks);
                const Real edge = fu < 0.04 ? -1.0 : fu > 0.96 ? 1.0 : 0.0;
                const Real grain = 0.1 * std::cos(2.0 * PI * (6.0 * v + 4.0 * fu));
                return Vec2{Real(0.5 * strength * edge), Real(0.5 * strength * grain)};
            });
        }

        // A sky map of W x H pixels: a gradient from the horizon to the zenith, the ground
        // below it, a glow of radius `radius` about `toward_sun`, everything times `scale`.
        void sky_map(Scene& s, int W, int H, Rgb zenith, Rgb horizon, Rgb ground, Vec3 toward_sun,
                     Real radius, Rgb glow, Real scale) {
            const Vec3 sun = normalize(toward_sun);
            s.sky.width = W;
            s.sky.height = H;
            for (int j = 0; j < H; ++j) {
                for (int i = 0; i < W; ++i) {
                    const Real th = PI * (j + 0.5) / H, ph = 2.0 * PI * (i + 0.5) / W;
                    const Vec3 d = vec(std::sin(th) * std::cos(ph), std::cos(th), std::sin(th) * std::sin(ph));
                    Rgb c = d.y >= 0.0 ? mix(horizon, zenith, std::sqrt(d.y)) : ground;
                    if (dot(d, sun) > std::cos(radius)) {
                        c = glow;
                    }
                    s.sky.rgb.push_back(Real(scale * c.r));
                    s.sky.rgb.push_back(Real(scale * c.g));
                    s.sky.rgb.push_back(Real(scale * c.b));
                }
            }
        }

        Builder::Asset one(const Shape& shape, int material) {
            Builder::Asset a;
            a.parts.push_back({shape, material});
            return a;
        }

        Builder::Asset exact(Builder::Asset a, Vec3 lo, Vec3 hi) {
            a.exact = true;
            a.lo = lo;
            a.hi = hi;
            return a;
        }

        Builder::Asset margin(Builder::Asset a, Real m) {
            a.margin = m;
            return a;
        }

        Shape box_shape(Vec3 lo, Vec3 hi, Real upm = 0.0) {
            Shape s;
            s.add(box_shell(lo, hi, upm));
            return s;
        }

        // ---------------------------------------------------------------- the reading room

        constexpr Real T = 0.15, H = 2.8;
        constexpr Real BOARD_Y[5] = {0.0, 0.48, 0.96, 1.44, 1.97};

    }  // namespace

    Scene kit_reading_room(int w, int h) {
        Builder b("reading_room");
        Kit& k = b.k;
        Materials m{k};
        const Tex wood_tex = wood_texture(k, 512, {0.55, 0.36, 0.2}, {0.28, 0.15, 0.07}, 8, 11);
        const int floor_m = m.with_normal(m.plastic(0.45, wood_tex), planks_normal(k, 512, 8, 6.0), 1.0);
        const int wall_m = m.textured(noise_texture(k, 256, 8.0, {0.72, 0.69, 0.63}, {0.8, 0.77, 0.71}, 21));
        const int blue_m = m.diffuse({0.33, 0.42, 0.55});
        const int ceiling_m = m.diffuse({0.82, 0.82, 0.8});
        const int dark_wood = m.plastic(0.4,
                                        wood_texture(k, 256, {0.35, 0.2, 0.1}, {0.15, 0.08, 0.04}, 3, 4));

        // The shell: floor, ceiling, walls; a window in the west wall, a doorway in the partition.
        k.slab("floor", vec(-3.0 - T, -T, -5.0 - T), vec(3.0 + T, 0.0, 2.5 + T), floor_m, 0.6);
        k.slab("ceiling", vec(-3.0 - T, H, -5.0 - T), vec(3.0 + T, H + T, 2.5 + T), ceiling_m);
        k.wall("south", vec(-3.0 - T, 0.0, 2.5), vec(3.0 + T, H, 2.5 + T), 0, {}, wall_m, 1.0);
        k.wall("east", vec(3.0, 0.0, -2.5), vec(3.0 + T, H, 2.5), 2, {}, wall_m, 1.0);
        k.wall("west", vec(-3.0 - T, 0.0, -2.5), vec(-3.0, H, 2.5), 2, {{-1.2, 0.8, 0.85, 2.3}}, wall_m, 1.0);
        k.wall("partition", vec(-3.0 - T, 0.0, -2.5 - T), vec(3.0 + T, H, -2.5), 0, {{-2.3, -1.3, 0.0, 2.15}}, wall_m, 1.0);
        k.wall("west2", vec(-3.0 - T, 0.0, -5.0), vec(-3.0, H, -2.5 - T), 2, {}, blue_m);
        k.wall("north2", vec(-3.0 - T, 0.0, -5.0 - T), vec(0.0 + T, H, -5.0), 0, {}, blue_m);
        k.wall("east2", vec(0.0, 0.0, -5.0), vec(0.0 + T, H, -2.5 - T), 2, {}, blue_m);

        // The dining table and five chairs.
        const TableParts table = kit_detail::table(1.6, 0.9, 0.75, 0.04, 0.03);
        Builder::Asset table_a;
        table_a.parts = {{table.top, dark_wood}, {table.legs, dark_wood}};
        b.place(exact(table_a, vec(-0.8, 0.0, -0.45), vec(0.8, 0.75, 0.45)), vec(0.6, 0.0, 0.2), 0, "dining_table");
        const ChairParts chair = kit_detail::chair();
        const int cushion = m.textured(stripes_texture(k, 128, 8, {0.6, 0.15, 0.1}, {0.75, 0.6, 0.4}, true));
        Builder::Asset chair_a;
        chair_a.parts = {{chair.frame, dark_wood}, {chair.seat, cushion}};
        chair_a = exact(chair_a, vec(-0.22, 0.0, -0.22), vec(0.22, 0.95, 0.22));
        b.place(chair_a, vec(0.2, 0.0, 0.89), 0, "chair_0");
        b.place(chair_a, vec(1.0, 0.0, 0.89), 0, "chair_1");
        b.place(chair_a, vec(0.2, 0.0, -0.49), 2, "chair_2");
        b.place(chair_a, vec(1.0, 0.0, -0.49), 2, "chair_3");
        b.place(chair_a, vec(1.64, 0.0, 0.2), 1, "chair_4");

        // On the table: a glass vase and a metal bowl with fruit, each its own cell on the top.
        const Shape vase = vessel([](Real t) { return Real(0.05 + 0.06 * std::sin(PI * (0.15 + 0.8 * t)) - 0.02 * t); },
                                  0.34, 0.006, 128, 256);
        b.place(margin(one(vase, m.glass({0.85, 0.95, 0.9})), 0.01), vec(0.25, 0.75, 0.25), 0, "vase");
        Shape fruit;
        fruit.add(sphere_shell(vec(0.03, 0.053, 0.0), 0.045, 48, 96));
        fruit.add(sphere_shell(vec(-0.05, 0.05, 0.03), 0.04, 48, 96));
        fruit.add(sphere_shell(vec(-0.01, 0.052, -0.06), 0.042, 48, 96));
        Builder::Asset bowl_a;
        bowl_a.parts = {{kit_detail::bowl(0.16, 192), m.metal({0.95, 0.75, 0.5}, 0.15)},
                        {fruit, m.plastic({0.85, 0.3, 0.05}, 0.35)}};
        b.place(margin(bowl_a, 0.01), vec(0.95, 0.75, 0.1), 0, "fruit_bowl");

        // The shelves (one against the partition, one against the north wall of the second
        // room) and the books in rows on their boards.
        Builder::Asset side_a = exact(one(box_shape(vec(-0.015, 0.0, -0.175), vec(0.015, 2.0, 0.175), 2.0), dark_wood),
                                      vec(-0.015, 0.0, -0.175), vec(0.015, 2.0, 0.175));
        Builder::Asset board_a = exact(one(box_shape(vec(-0.97, 0.0, -0.175), vec(0.97, 0.03, 0.175), 2.0), dark_wood),
                                       vec(-0.97, 0.0, -0.175), vec(0.97, 0.03, 0.175));
        int shelf_count = 0;
        auto place_shelf = [&](Real cx, Real cz) {
            const std::string n = "shelf" + std::to_string(shelf_count++);
            b.place(side_a, vec(cx - 0.985, 0.0, cz), 0, n + "_side_l");
            b.place(side_a, vec(cx + 0.985, 0.0, cz), 0, n + "_side_r");
            for (int i = 0; i < 5; ++i) {
                b.place(board_a, vec(cx, BOARD_Y[i], cz), 0, n + "_board_" + std::to_string(i));
            }
        };
        place_shelf(1.6, -2.5 + 0.175);
        place_shelf(-1.6, -5.0 + 0.175);
        const Real bh[3] = {0.28, 0.24, 0.3}, bt[3] = {0.035, 0.03, 0.045}, bd[3] = {0.2, 0.17, 0.21};
        const Rgb bc[3] = {{0.45, 0.08, 0.06}, {0.08, 0.18, 0.35}, {0.55, 0.48, 0.3}};
        Builder::Asset book[9];
        Real thick[9];
        for (int size = 0; size < 3; ++size) {
            for (int c = 0; c < 3; ++c) {
                const int idx = 3 * size + c;
                book[idx] = exact(one(box_shape(vec(0.0, 0.0, -0.5 * bd[size]), vec(bt[size], bh[size], 0.5 * bd[size]), 4.0),
                                      m.plastic(bc[c], 0.55)),
                                  vec(0.0, 0.0, -0.5 * bd[size]), vec(bt[size], bh[size], 0.5 * bd[size]));
                thick[idx] = bt[size];
            }
        }
        int book_count = 0;
        auto book_row = [&](Real x0, Real y, Real z, int count, int seed) {
            Real x = x0;
            for (int i = 0; i < count; ++i) {
                const int idx = (i * 7 + seed * 5 + (i * i) % 3) % 9;
                b.place(book[idx], vec(x, y, z), 0, "book_" + std::to_string(book_count++));
                x += thick[idx];
            }
            return x;
        };
        const Shape jar = vessel([](Real t) { return Real(0.06 + 0.015 * t); }, 0.16, 0.005, 8, 128);
        const Builder::Asset jar_a = margin(one(jar, m.plastic({0.2, 0.45, 0.5}, 0.1)), 0.005);
        int jar_count = 0;
        for (int bi = 0; bi < 4; ++bi) {
            const Real y = BOARD_Y[bi] + 0.03;
            const Real x = book_row(1.6 - 0.97, y, -2.5 + 0.175, 14 + 3 * (bi % 2), bi);
            b.place(jar_a, vec(x + 0.25, y, -2.5 + 0.175), 0, "jar_" + std::to_string(jar_count++));
            book_row(x + 0.45, y, -2.5 + 0.175, 8, bi + 4);
            if (bi < 3) {
                const Real x2 = book_row(-1.6 - 0.97, y, -5.0 + 0.175, 10 + bi, bi + 7);
                b.place(jar_a, vec(x2 + 0.3, y, -5.0 + 0.175), 0, "jar_" + std::to_string(jar_count++));
            }
        }

        // The reading corner: an armchair against the west wall, a side table, a lamp on it.
        const int fabric = m.textured(noise_texture(k, 128, 30.0, {0.25, 0.33, 0.2}, {0.35, 0.45, 0.28}, 31));
        const ArmchairParts arm = kit_detail::armchair(0.8);
        Builder::Asset arm_a;
        arm_a.parts = {{arm.body, fabric}, {arm.cushion, m.diffuse({0.6, 0.52, 0.38})}};
        arm_a = exact(arm_a, vec(-0.4, 0.0, -0.42), vec(0.4, 0.95, 0.42));
        b.place(arm_a, vec(-2.58, 0.0, 1.6), 3, "armchair_0");
        const TableParts side = kit_detail::table(0.5, 0.5, 0.55, 0.03, 0.02);
        Builder::Asset side_t;
        side_t.parts = {{side.top, dark_wood}, {side.legs, dark_wood}};
        b.place(exact(side_t, vec(-0.25, 0.0, -0.25), vec(0.25, 0.55, 0.25)), vec(-2.6, 0.0, 0.95), 0, "side_table");
        const LampParts lamp = kit_detail::table_lamp();
        Builder::Asset lamp_a;
        lamp_a.parts = {{lamp.body, m.metal({0.7, 0.6, 0.4}, 0.3)}, {lamp.shade, m.diffuse({0.85, 0.8, 0.65})},
                        {lamp.bulb, m.emissive({1.0, 0.8, 0.55}, 60.0)}};
        b.place(margin(lamp_a, 0.005), vec(-2.6, 0.55, 0.95), 0, "table_lamp");

        // The second room: a rug and the same armchair on it, facing its shelf.
        const Tex rug_tex = stripes_texture(k, 256, 10, {0.55, 0.1, 0.08}, {0.8, 0.65, 0.35}, false);
        b.place(exact(one(box_shape(vec(-1.0, 0.0, -0.7), vec(1.0, 0.01, 0.7), 0.5), m.textured(rug_tex)),
                      vec(-1.0, 0.0, -0.7), vec(1.0, 0.01, 0.7)),
                vec(-1.4, 0.0, -3.8), 0, "rug");
        b.place(arm_a, vec(-1.0, 0.01, -3.45), 0, "armchair_1");

        // Paintings: thin boards on the walls.
        const int art = m.plastic(0.6, noise_texture(k, 256, 3.0, {0.75, 0.35, 0.1}, {0.1, 0.3, 0.6}, 41));
        const Builder::Asset art_a = exact(one(box_shape(vec(0.0, -0.4, -0.5), vec(0.03, 0.4, 0.5), 1.0), art),
                                           vec(0.0, -0.4, -0.5), vec(0.03, 0.4, 0.5));
        b.place(art_a, vec(-3.0, 1.7, 1.6), 0, "painting_0");
        b.place(art_a, vec(-3.0, 1.5, -3.8), 0, "painting_1");

        // The sun through the window (irradiance 6 x (1 .9 .75)) and the sky.
        const Vec3 sun = normalize(vec(0.75, -0.5, -0.43));
        k.scene.directionals.push_back({sun, {6.0, 5.4, 4.5}, 0.0});
        sky_map(k.scene, 512, 256, {0.2, 0.35, 0.8}, {0.75, 0.8, 0.9}, {0.2, 0.18, 0.15}, -1.0 * sun, 0.12,
                {3.0, 2.5, 1.8}, 0.8);
        k.camera({2.6, 1.5, 2.2}, {-2.0, 1.0, -2.4}, 55.0, w, h);
        return b.done();
    }

    // ---------------------------------------------------------------------- the arcade

    Scene kit_arcade(int w, int h) {
        constexpr int N = 8;
        constexpr Real P = 3.0, D = 4.5, HC = 3.0, HA = 1.4;
        Builder b("arcade");
        Kit& k = b.k;
        Materials m{k};
        const int stone = m.plastic(0.6, noise_texture(k, 256, 10.0, {0.62, 0.58, 0.5}, {0.75, 0.72, 0.64}, 51));
        const int plaster = m.textured(noise_texture(k, 256, 6.0, {0.7, 0.55, 0.4}, {0.78, 0.64, 0.48}, 52));
        const int marble = m.plastic(0.25, marble_texture(k, 512, {0.82, 0.8, 0.76}, {0.35, 0.33, 0.32}, 4, 53));

        // The ground and the roof, the back wall and the closed end.
        k.slab("ground", vec(-3.0, -0.2, -D - 0.3), vec(N * P + 3.0, 0.0, 6.0), marble, 0.5);
        k.slab("roof", vec(-0.3, HC + HA, -D - 0.3), vec(N * P + 0.3, HC + HA + 0.3, 0.3), stone, 1.0);
        k.slab("back_wall", vec(-0.3, 0.0, -D - 0.3), vec(N * P + 0.3, HC + HA, -D), plaster, 1.0);
        k.slab("end_wall", vec(-0.6, 0.0, -D - 0.3), vec(-0.3, HC + HA + 0.3, 0.3), plaster, 1.0);

        // The columns and the arches over them: one operator each, placed many times.
        const ColumnParts col = kit_detail::column(HC, 0.6, 20, 256, 96);
        Builder::Asset column_a;
        column_a.parts = {{col.stone, stone}, {col.shaft, stone}};
        column_a = exact(column_a, vec(-0.3, 0.0, -0.3), vec(0.3, HC, 0.3));
        const Builder::Asset arch_a = exact(one(arch_block(P, HA, 0.3, -0.3, 0.3, 128), stone), vec(0.0, 0.0, -0.3),
                                            vec(P, HA, 0.3));
        for (int i = 0; i <= N; ++i) {
            b.place(column_a, vec(i * P, 0.0, 0.0), 0, "column_" + std::to_string(i));
            if (i < N) {
                b.place(arch_a, vec(i * P, HC, 0.0), 0, "arch_" + std::to_string(i));
            }
        }

        // Urns on plinths and benches along the back wall, two glass orbs on pedestals.
        Builder::Asset urn_a;
        urn_a.parts = {{box_shape(vec(-0.25, 0.0, -0.25), vec(0.25, 0.4, 0.25)), stone},
                       {moved(urn(256), vec(0.0, 0.4, 0.0)), m.coated({0.15, 0.25, 0.45}, 0.5, 0.05)}};
        urn_a = exact(urn_a, vec(-0.25, 0.0, -0.25), vec(0.25, 1.1, 0.25));
        Shape bench;
        bench.add(box_shell(vec(-0.7, 0.42, -0.225), vec(0.7, 0.5, 0.225), 2.0));
        bench.add(box_shell(vec(-0.6, 0.0, -0.18), vec(-0.45, 0.42, 0.18), 2.0));
        bench.add(box_shell(vec(0.45, 0.0, -0.18), vec(0.6, 0.42, 0.18), 2.0));
        const Builder::Asset bench_a = exact(one(bench, stone), vec(-0.7, 0.0, -0.225), vec(0.7, 0.5, 0.225));
        for (int i = 0; i < N; ++i) {
            b.place(urn_a, vec(i * P + 0.5 * P, 0.0, -D + 0.25), 0, "urn_" + std::to_string(i));
            if (i > 0) {
                b.place(bench_a, vec(i * P, 0.0, -D + 0.225), 0, "bench_" + std::to_string(i));
            }
        }
        Builder::Asset orb_a;
        orb_a.parts = {{box_shape(vec(-0.2, 0.0, -0.2), vec(0.2, 0.9, 0.2)), stone},
                       {[] { Shape s; s.add(sphere_shell(vec(0.0, 1.1, 0.0), 0.2, 96, 192)); return s; }(),
                        m.glass({1.0, 1.0, 1.0})}};
        orb_a = exact(orb_a, vec(-0.2, 0.0, -0.2), vec(0.2, 1.31, 0.2));
        b.place(orb_a, vec(2.0 * P, 0.0, -0.5 * D), 0, "glass_orb_0");
        b.place(orb_a, vec(5.0 * P, 0.0, -0.5 * D), 0, "glass_orb_1");

        // The low sun from the open side (irradiance 5 x (1 .88 .7)) and the sky.
        const Vec3 sun = normalize(vec(0.5, -0.6, -0.62));
        k.scene.directionals.push_back({sun, {5.0, 4.4, 3.5}, 0.0});
        sky_map(k.scene, 512, 256, {0.18, 0.32, 0.75}, {0.7, 0.75, 0.85}, {0.25, 0.22, 0.18}, -1.0 * sun, 0.1,
                {3.0, 2.4, 1.6}, 0.8);
        k.camera({N * P - 0.2, 1.6, -2.9}, {3.0, 1.2, -1.4}, 50.0, w, h);
        return b.done();
    }

    // -------------------------------------------------------------------- the workshop

    Scene kit_workshop(int w, int h) {
        constexpr Real T2 = 0.15, H2 = 3.0;
        Builder b("workshop");
        Kit& k = b.k;
        Materials m{k};
        const int concrete = m.plastic(0.8, noise_texture(k, 256, 12.0, {0.35, 0.35, 0.34}, {0.5, 0.5, 0.48}, 61));
        const int brick = m.with_normal(m.textured(noise_texture(k, 256, 16.0, {0.45, 0.22, 0.15}, {0.6, 0.33, 0.22}, 62)),
                                        tiles_normal(k, 512, 8, 0.05, 5.0), 1.0);
        const int white = m.diffuse({0.75, 0.75, 0.73});
        const int oak = m.plastic(0.5, wood_texture(k, 256, {0.7, 0.5, 0.3}, {0.4, 0.26, 0.13}, 4, 63));
        const int steel = m.metal({0.6, 0.6, 0.62}, 0.3);
        const int chrome = m.metal({0.9, 0.9, 0.9}, 0.05);

        // The shell.
        k.slab("floor", vec(-2.5 - T2, -T2, -2.0 - T2), vec(2.5 + T2, 0.0, 2.0 + T2), concrete, 0.7);
        k.slab("ceiling", vec(-2.5 - T2, H2, -2.0 - T2), vec(2.5 + T2, H2 + T2, 2.0 + T2), white);
        k.wall("back", vec(-2.5 - T2, 0.0, -2.0 - T2), vec(2.5 + T2, H2, -2.0), 0, {}, brick, 0.5);
        k.wall("front", vec(-2.5 - T2, 0.0, 2.0), vec(2.5 + T2, H2, 2.0 + T2), 0, {}, brick, 0.5);
        k.wall("left", vec(-2.5 - T2, 0.0, -2.0), vec(-2.5, H2, 2.0), 2, {}, brick, 0.5);
        k.wall("right", vec(2.5, 0.0, -2.0), vec(2.5 + T2, H2, 2.0), 2, {}, white);

        // What is glass, emissive or cut out by a mask is set a millimetre off the surface it
        // would touch (bottles on the bench and the shelf, the strip under the shelf, the pegboard
        // off the wall): in exact contact the path tracer does not count a ray that leaves the
        // surface at distance 0 into it.
        constexpr Real GAP = 0.001;

        // The bench against the back wall, the tools on it.
        const TableParts bench = kit_detail::table(2.0, 0.8, 0.9, 0.05, 0.03);
        Builder::Asset bench_a;
        bench_a.parts = {{bench.top, oak}, {bench.legs, steel}};
        b.place(exact(bench_a, vec(-1.0, 0.0, -0.4), vec(1.0, 0.9, 0.4)), vec(-0.6, 0.0, -1.6), 0, "bench");
        const Real top = 0.9;
        Builder::Asset hammer_a;
        hammer_a.parts = {{hammer_head(), steel}, {hammer_handle(), oak}};
        b.place(margin(hammer_a, 0.005), vec(-1.5, top, -1.45), 0, "hammer");
        const Builder::Asset spanner_a = margin(one(spanner(0.22), chrome), 0.004);
        for (int i = 0; i < 3; ++i) {
            b.place(spanner_a, vec(-1.15, top, -1.35 - 0.07 * i), 0, "spanner_" + std::to_string(i));
        }
        Shape vice;
        vice.add(box_shell(vec(-0.12, 0.0, -0.08), vec(0.12, 0.14, 0.08)));
        vice.add(box_shell(vec(-0.03, 0.14, -0.08), vec(0.03, 0.2, 0.08)));
        b.place(margin(one(vice, m.metal({0.25, 0.35, 0.3}, 0.45)), 0.005), vec(0.2, top, -1.4), 0, "vice");
        b.place(margin(one(pot(0.12, 0.16, 192), m.metal({0.95, 0.64, 0.54}, 0.25)), 0.005), vec(-0.15, top, -1.7), 0,
                "copper_pot");
        const int green_glass = m.glass({0.6, 0.85, 0.6}, {0.35, 0.8, 0.4}, 0.1);
        const Builder::Asset bottle_a = margin(one(bottle(0.28, 0.04, 128), green_glass), 0.005);
        for (int i = 0; i < 3; ++i) {
            b.place(bottle_a, vec(-0.55 + 0.1 * i, top + GAP, -1.75), 0, "bottle_" + std::to_string(i));
        }

        // The pegboard over the bench, cut out by the alpha of its texture.
        const Tex holes = holes_texture(k, 256, 16, {0.62, 0.5, 0.35});
        const int peg = k.diffuse_textured(holes.factor, holes.index);
        k.scene.materials[static_cast<std::size_t>(peg)].opacity.mode = AlphaMode::MASK;
        k.scene.materials[static_cast<std::size_t>(peg)].opacity.texture = holes.index;
        b.place(exact(one(box_shape(vec(-0.9, 0.0, 0.0), vec(0.9, 0.9, 0.012), 0.9), peg), vec(-0.9, 0.0, 0.0),
                      vec(0.9, 0.9, 0.012)),
                vec(-0.6, 1.15, -2.0 + GAP), 0, "pegboard");

        // A wall shelf on the left wall with jars and bottles, a glowing strip under it.
        b.place(exact(one(box_shape(vec(0.0, 0.0, -0.8), vec(0.3, 0.03, 0.8), 1.0), oak), vec(0.0, 0.0, -0.8),
                      vec(0.3, 0.03, 0.8)),
                vec(-2.5, 1.5, 0.0), 0, "wall_shelf");
        b.place(exact(one(box_shape(vec(0.0, 0.0, -0.7), vec(0.03, 0.02, 0.7)), m.emissive({1.0, 0.75, 0.45}, 15.0)),
                      vec(0.0, 0.0, -0.7), vec(0.03, 0.02, 0.7)),
                vec(-2.45, 1.48 - GAP, 0.0), 0, "light_strip");
        const Builder::Asset jar_a = margin(one(pot(0.06, 0.12, 128), m.coated({0.8, 0.75, 0.6}, 0.6, 0.05)), 0.005);
        for (int i = 0; i < 4; ++i) {
            b.place(jar_a, vec(-2.33, 1.53, -0.6 + 0.18 * i), 0, "jar_" + std::to_string(i));
            b.place(bottle_a, vec(-2.33, 1.53 + GAP, 0.15 + 0.12 * i), 0, "shelf_bottle_" + std::to_string(i));
        }

        // Crates against the right wall: three in a row, two stacked on them.
        const int crate_wood = m.plastic(0.6, wood_texture(k, 128, {0.75, 0.6, 0.4}, {0.55, 0.42, 0.27}, 2, 64));
        const Builder::Asset crate_a = exact(one(crate(0.5, 0.35, 0.4), crate_wood), vec(-0.25, 0.0, -0.2),
                                             vec(0.25, 0.35, 0.2));
        for (int i = 0; i < 3; ++i) {
            b.place(crate_a, vec(2.25, 0.0, -1.2 + 0.4 * i), 0, "crate_" + std::to_string(i));
        }
        b.place(crate_a, vec(2.25, 0.35, -1.2), 0, "crate_3");
        b.place(crate_a, vec(2.25, 0.35, -0.8), 0, "crate_4");

        // Two stools.
        const Builder::Asset stool_a = margin(one(stool(0.65, 0.17), m.plastic({0.65, 0.12, 0.08}, 0.35)), 0.01);
        b.place(stool_a, vec(-0.9, 0.0, -0.7), 0, "stool_0");
        b.place(stool_a, vec(0.1, 0.0, -0.55), 0, "stool_1");

        // A pendant shade over the bench (its cell hangs from the ceiling); the spot shines from
        // just below it; the skylight is an area lamp under the ceiling.
        Shape pendant;
        pendant.add(cylinder_shell(0.006, 0.25, 0.8, 16));
        pendant.add(lathe_shell({{0.2, 0.0}, {0.06, 0.2}, {0.0, 0.25}, {0.054, 0.2}, {0.194, 0.0}, {0.2, 0.0}}, 128));
        b.place(exact(one(pendant, m.metal({0.15, 0.3, 0.25}, 0.4)), vec(-0.2, 0.0, -0.2), vec(0.2, 0.8, 0.2)),
                vec(-0.6, H2 - 0.8, -1.4), 0, "pendant");
        k.scene.spots.push_back({vec(-0.6, H2 - 0.82, -1.4), -1.0 * Y, 0.45, 0.65, {30.0, 25.5, 19.5}});
        k.quad(vec(0.8 - 0.6, H2 - 0.05, 0.4 - 0.4), 1.2 * X, 0.8 * Z, -1.0 * Y, k.emissive({0.85, 0.92, 1.0}, 8.0), -1);
        k.region("skylight", vec(0.2, H2 - 0.07, 0.0), vec(1.4, H2 - 0.03, 0.8));
        k.camera({1.9, 1.7, 1.75}, {-0.8, 0.9, -1.6}, 55.0, w, h);
        return b.done();
    }

}  // namespace bolt
