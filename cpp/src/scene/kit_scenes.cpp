// The scenes of the scene kit as scenes of this repository (docs/implementation.md 10.1),
// in the kit's cutting: a wall, a floor and a ceiling are slabs, each its own box
// region holding a closed box; a wall with an opening is cut into slabs around it; an
// object is in the box round it grown by a margin on every side but its bottom
// (standing) or on every side (floating); a lamp is an emitting rectangle 2 mm under the
// ceiling in a 2 cm box touching it.
#include "bolt/scene/kit_scenes.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>

#include "bolt/core/squares.hpp"
#include "bolt/scene/gltf.hpp"
#include "bolt/scene/scenes.hpp"
#include "kit.hpp"
#include "kit_complex.hpp"
#include "kit_gltf.hpp"

namespace bolt {

    using namespace kit_detail;

    namespace {

        // The colours of a room's six walls.
        struct RoomColours {
            Rgb left, right, back, front, floor, ceiling;
        };

        // The room of interior [x0, x1] x [0, height] x [z0, z1], each wall a slab of
        // thickness t outside it; the front wall (at z1) is left out when `front` is
        // false.
        void room(Kit& k, Real x0, Real x1, Real height, Real z0, Real z1,
                  const RoomColours& c, bool front = true, Real t = 0.1) {
            k.slab("floor", {x0 - t, -t, z0 - t}, {x1 + t, 0.0, z1 + t}, k.diffuse(c.floor));
            k.slab("ceiling", {x0 - t, height, z0 - t}, {x1 + t, height + t, z1 + t},
                   k.diffuse(c.ceiling));
            k.slab("back", {x0 - t, 0.0, z0 - t}, {x1 + t, height, z0}, k.diffuse(c.back));
            if (front) {
                k.slab("front", {x0 - t, 0.0, z1}, {x1 + t, height, z1 + t},
                       k.diffuse(c.front));
            }
            k.slab("left", {x0 - t, 0.0, z0}, {x0, height, z1}, k.diffuse(c.left));
            k.slab("right", {x1, 0.0, z0}, {x1 + t, height, z1}, k.diffuse(c.right));
        }

        // A rectangle facing down 2 mm under the ceiling at y, centre (cx, cz), half
        // sides hx, hz, of radiance `radiance` (white), in a cell 2 cm deep touching the
        // ceiling.
        void ceiling_lamp(Kit& k, const std::string& name, Real cx, Real cz, Real y,
                          Real hx, Real hz, Real radiance) {
            const int lit = k.emissive({1.0, 1.0, 1.0}, radiance);
            k.quad({cx - hx, Real(y - 0.002), cz - hz}, 2.0 * hx * X, 2.0 * hz * Z, -1.0 * Y, lit,
                   -1);
            k.region(name, {cx - hx, Real(y - 0.02), cz - hz}, {cx + hx, y, cz + hz});
        }

        // The research rooms give a lamp's emission as its exitance.
        void lamp(Kit& k, Real cx, Real cz, Real y, Real hx, Real hz, Real emission,
                  const std::string& name = "lamp") {
            ceiling_lamp(k, name, cx, cz, y, hx, hz, emission / PI);
        }

        void block(Kit& k, const std::string& name, Vec3 lo, Vec3 hi, Rgb colour,
                   Real margin = MARGIN) {
            const std::size_t first = k.mark();
            k.solid(lo, hi, k.diffuse(colour));
            k.object(name, first, lo.y == 0.0, margin);
        }

        void ball(Kit& k, const std::string& name, Vec3 c, Real r, int material) {
            const std::size_t first = k.mark();
            k.ball(c, r, material);
            k.object(name, first, c.y - r == 0.0);
        }

        // The stage of the feature scenes: interior x in [-1.5, 1.5], z from -1.5 (the
        // back wall) to the open front at 1.5, height 2.5; the floor slab reaches z = 2.2.
        // The floor's material is `floor` where given (a textured floor takes the
        // coordinates 1 a metre).
        void stage(Kit& k, bool walls, bool light, int floor = -1) {
            const int grey = k.diffuse({0.7, 0.7, 0.7});
            k.slab("floor", {-1.6, -0.1, -1.6}, {1.6, 0.0, 2.2}, floor >= 0 ? floor : grey,
                   floor >= 0 ? 1.0 : 0.0);
            if (!walls) {
                return;
            }
            k.slab("back", {-1.6, 0.0, -1.6}, {1.6, 2.5, -1.5}, grey);
            k.slab("left", {-1.6, 0.0, -1.5}, {-1.5, 2.5, 1.5}, k.diffuse({0.63, 0.08, 0.06}));
            k.slab("right", {1.5, 0.0, -1.5}, {1.6, 2.5, 1.5}, k.diffuse({0.12, 0.45, 0.12}));
            k.slab("ceiling", {-1.6, 2.5, -1.6}, {1.6, 2.6, 1.5}, grey);
            if (light) {
                // The panel faces down just under the ceiling; its cell touches the
                // ceiling.
                k.quad({-0.5, 2.47, -0.5}, 1.0 * X, 1.0 * Z, -1.0 * Y,
                       k.emissive({1.0, 0.95, 0.88}, 8.0), -1);
                k.region("ceiling_light", {-0.5, 2.44, -0.5}, {0.5, 2.5, 0.5});
            }
        }

        void stage_camera(Kit& k, int w, int h) {
            k.camera({0.0, 1.3, 4.6}, {0.0, 1.0, 0.0}, 34.0, w, h);
        }

        constexpr Real SLOT_X[3] = {-0.85, 0.0, 0.85};
        constexpr Real SLOT_Z = -0.3;

        // The diffuse trio of the stage: a box, a ball, a drum in the three slots.
        void trio(Kit& k) {
            const int m[3] = {k.diffuse({0.75, 0.45, 0.15}), k.diffuse({0.8, 0.8, 0.8}),
                              k.diffuse({0.15, 0.25, 0.65})};
            std::size_t first = k.mark();
            k.solid({SLOT_X[0] - 0.25, 0.0, SLOT_Z - 0.25},
                    {SLOT_X[0] + 0.25, 0.5, SLOT_Z + 0.25}, m[0]);
            k.object("box", first, true);
            first = k.mark();
            k.ball({SLOT_X[1], 0.33, SLOT_Z}, 0.33, m[1]);
            k.object("ball", first, true);
            first = k.mark();
            k.drum(SLOT_X[2], SLOT_Z, 0.25, 0.0, 0.7, m[2]);
            k.object("drum", first, true);
        }

        Scene mat_diffuse(int w, int h) {
            Kit k("mat_diffuse");
            stage(k, true, true);
            trio(k);
            stage_camera(k, w, h);
            return k.scene;
        }

        // The stage with the kit's four base-colour textures (their colours and scales as
        // the kit gives them; the noise and the wood are this repository's own patterns,
        // not the kit's): a checker floor, a striped box, a noise ball, a wood drum.
        Scene tex_base(int w, int h) {
            Kit k("tex_base");
            // The kit's factor is 1 (the colour is the texel). The stages' validity check
            // (cells/ownership.cpp refuse_invalid) still refuses a rho of 1 and does not
            // take the product with the texture's largest texel, so the factor here is
            // 0.99 until it does.
            const Rgb one{0.99, 0.99, 0.99};
            const int checker = k.texture(image_of(256, true, [](Real u, Real v) {
                return (static_cast<int>(u * 8) + static_cast<int>(v * 8)) % 2 == 0
                           ? Rgb{0.8, 0.8, 0.78} : Rgb{0.15, 0.15, 0.17};
            }));
            stage(k, true, true, k.diffuse_textured(one, checker));
            const int stripes = k.texture(image_of(256, false, [](Real, Real v) {
                return static_cast<int>(v * 6) % 2 == 0 ? Rgb{0.9, 0.85, 0.2} : Rgb{0.1, 0.1, 0.1};
            }));
            const int noise = k.texture(image_of(256, false, [](Real u, Real v) {
                // Tiles: the four shifted copies of the noise blended across the cell.
                const Real s = 6.0;
                const Real n00 = fractal(u * s, v * s, 5, 3), n10 = fractal((u - 1) * s, v * s, 5, 3),
                           n01 = fractal(u * s, (v - 1) * s, 5, 3),
                           n11 = fractal((u - 1) * s, (v - 1) * s, 5, 3);
                const Real n = (n00 * (1 - u) + n10 * u) * (1 - v) + (n01 * (1 - u) + n11 * u) * v;
                return mix({0.1, 0.35, 0.1}, {0.85, 0.75, 0.5},
                           std::min<Real>(1.0, std::max<Real>(0.0, (n - 0.3) / 0.4)));
            }));
            const int wood = k.texture(image_of(256, false, [](Real u, Real v) {
                // Four planks along u, rings of a noisy grain along v.
                const int plank = static_cast<int>(u * 4);
                const Real grain = std::sin(2.0 * PI * (5.0 * v + 3.0 * fractal(u * 4.0, v * 3.0, 4, 4 + plank)));
                const Real edge = std::fabs(u * 4.0 - plank - 0.5) > 0.47 ? 0.5 : 1.0;
                return mix({0.3, 0.16, 0.07}, {0.62, 0.4, 0.2}, edge * (0.5 + 0.5 * grain));
            }));
            std::size_t first = k.mark();
            k.solid({SLOT_X[0] - 0.25, 0.0, SLOT_Z - 0.25}, {SLOT_X[0] + 0.25, 0.5, SLOT_Z + 0.25},
                    k.diffuse_textured(one, stripes), 2.0, {SLOT_X[0], 0.0, SLOT_Z});
            k.object("striped_box", first, true);
            first = k.mark();
            k.ball({SLOT_X[1], 0.33, SLOT_Z}, 0.33, k.diffuse_textured(one, noise), true);
            k.object("noise_ball", first, true);
            first = k.mark();
            // The kit's drum is plastic of roughness 0.5 under the wood texture.
            k.drum(SLOT_X[2], SLOT_Z, 0.25, 0.0, 0.7, k.rough({0.99, 0.99, 0.99}, 0.0, 0.5, wood),
                   true);
            k.object("wood_drum", first, true);
            stage_camera(k, w, h);
            return k.scene;
        }

        constexpr Rgb WHITE{0.8, 0.8, 0.8}, BRIGHT{0.85, 0.85, 0.85}, BASE{0.73, 0.73, 0.73};
        constexpr Rgb RED{0.63, 0.065, 0.05}, GREEN{0.14, 0.45, 0.091};
        constexpr Rgb TEAL{0.08, 0.42, 0.45}, CREAM{0.78, 0.7, 0.55}, OCHRE{0.7, 0.5, 0.15};
        constexpr Rgb ROSE{0.72, 0.3, 0.36}, SKY{0.35, 0.55, 0.78};
        constexpr Rgb T_RED{0.8, 0.08, 0.05}, T_GREEN{0.08, 0.6, 0.08},
            T_BLUE{0.08, 0.15, 0.75};

        // A ball of base colour `c`, metallic and roughness in slot x of the stage.
        void slot_ball(Kit& k, const std::string& name, Real x, Real r, int material) {
            const std::size_t first = k.mark();
            k.ball({x, r, SLOT_Z}, r, material);
            k.object(name, first, true);
        }

        // Three plastic balls (a dielectric under a glossy layer, base colour .8 .12 .08)
        // of roughness .05, .3, .7.
        Scene mat_plastic(int w, int h) {
            Kit k("mat_plastic");
            stage(k, true, true);
            const char* names[3] = {"plastic_005", "plastic_030", "plastic_070"};
            const Real rough[3] = {0.05, 0.3, 0.7};
            for (int i = 0; i < 3; ++i) {
                slot_ball(k, names[i], SLOT_X[i], 0.33, k.rough({0.8, 0.12, 0.08}, 0.0, rough[i]));
            }
            stage_camera(k, w, h);
            return k.scene;
        }

        // Gold, copper and steel balls of roughness .02, .2, .5.
        Scene mat_metal(int w, int h) {
            Kit k("mat_metal");
            stage(k, true, true);
            slot_ball(k, "gold_002", SLOT_X[0], 0.33, k.rough({1.0, 0.78, 0.34}, 1.0, 0.02));
            slot_ball(k, "copper_020", SLOT_X[1], 0.33, k.rough({0.95, 0.64, 0.54}, 1.0, 0.2));
            slot_ball(k, "steel_050", SLOT_X[2], 0.33, k.rough({0.56, 0.57, 0.58}, 1.0, 0.5));
            stage_camera(k, w, h);
            return k.scene;
        }

        // A row of nine metal balls (base colour .9, roughness .1 to .5) under a small
        // bright lamp beside the stage's panel.
        Scene mat_rough_row(int w, int h) {
            Kit k("mat_rough_row");
            stage(k, true, true);
            k.quad({-0.05, 2.47, 0.65}, 0.1 * X, 0.1 * Z, -1.0 * Y,
                   k.emissive({1.0, 0.95, 0.88}, 400.0), -1);
            k.region("small_lamp", {-0.06, 2.44, 0.64}, {0.06, 2.5, 0.76});
            for (int i = 0; i < 9; ++i) {
                slot_ball(k, "metal_row_" + std::to_string(i), -1.2 + 0.3 * i, 0.13,
                          k.rough({0.9, 0.9, 0.9}, 1.0, 0.1 + 0.05 * i));
            }
            k.camera({0.0, 0.8, 3.8}, {0.0, 0.3, 0.0}, 24.0, w, h);
            return k.scene;
        }

        // Eighteen chess-pawn-like pieces (a surface of revolution of 13 profile points,
        // 96 segments): rows 0 and 2 light plastic (.8 .75 .6, roughness .35), row 1 dark
        // (.08 .06 .05, roughness .2). cell_instances_unique is the same surfaces (the kit's
        // two scenes differ in how the host shares one operator, not in what is seen).
        Scene cell_instances(const std::string& name, int w, int h) {
            Kit k(name);
            stage(k, true, true);
            const std::vector<Vec2> pawn = {{0.0, 0.0},   {0.12, 0.0},  {0.12, 0.03}, {0.09, 0.06},
                                            {0.05, 0.12}, {0.04, 0.2},  {0.07, 0.22}, {0.04, 0.24},
                                            {0.06, 0.27}, {0.07, 0.31}, {0.06, 0.35}, {0.03, 0.375},
                                            {0.0, 0.38}};
            const int light = k.rough({0.8, 0.75, 0.6}, 0.0, 0.35);
            const int dark = k.rough({0.08, 0.06, 0.05}, 0.0, 0.2);
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 6; ++col) {
                    const std::size_t first = k.mark();
                    k.lathe(-1.0 + 0.4 * col, -0.9 + 0.45 * row, pawn, 96, row == 1 ? dark : light);
                    k.object("pawn_" + std::to_string(row) + "_" + std::to_string(col), first, true,
                             0.01);
                }
            }
            stage_camera(k, w, h);
            return k.scene;
        }

        // The 2 m room of the phenomena strip (x and z in [-1, 1], height 2, red left and
        // green right wall, the front left out, a 0.5 m lamp of exitance 15) and its camera
        // outside the open front.
        void two_metre_room(Kit& k) {
            room(k, -1.0, 1.0, 2.0, -1.0, 1.0, {RED, GREEN, BASE, BASE, BASE, BASE}, false);
            lamp(k, 0.0, 0.0, 2.0, 0.25, 0.25, 15.0);
        }

        // Five gold balls (base colour 1 .766 .336) of roughness .05, .2, .4, .7, 1.
        Scene blog_phen_metal(int w, int h) {
            Kit k("blog_phen_metal");
            two_metre_room(k);
            const Real rough[5] = {0.05, 0.2, 0.4, 0.7, 1.0};
            for (int i = 0; i < 5; ++i) {
                const std::size_t first = k.mark();
                k.ball(vec(-0.72 + 0.36 * i, 0.16, 0.0), 0.16, k.rough({1.0, 0.766, 0.336}, 1.0, rough[i]));
                k.object("gold" + std::to_string(i), first, true);
            }
            k.camera({0.0, 1.0, 2.9}, {0.0, 1.0, 0.0}, 40.0, w, h);
            return k.scene;
        }

        // The mixed material room: a table, a glossy red ball (plastic .7 .05 .04, roughness
        // .3), a glowing cube turned 20 degrees (emission 10 x (1 .6 .3)) in one cell, and a
        // brushed metal plate (.91 .92 .92, roughness .15) leaning on the back wall.
        Scene blog_phen_mixed(int w, int h) {
            Kit k("blog_phen_mixed");
            two_metre_room(k);
            const Real tx = -0.2, tz = -0.1, top = 0.5;
            std::size_t first = k.mark();
            const int wood = k.diffuse({0.40, 0.22, 0.10});
            k.solid(vec(tx - 0.45, top - 0.05, tz - 0.3), vec(tx + 0.45, top, tz + 0.3), wood);
            for (int sx = -1; sx <= 1; sx += 2) {
                for (int sz = -1; sz <= 1; sz += 2) {
                    const Real x = tx + 0.4 * sx, z = tz + 0.25 * sz;
                    k.solid(vec(x - 0.025, 0.0, z - 0.025), vec(x + 0.025, top - 0.05, z + 0.025), wood);
                }
            }
            k.ball(vec(tx - 0.15, top + 0.12, tz + 0.05), 0.12, k.rough({0.7, 0.05, 0.04}, 0.0, 0.3));
            const Real a = 20.0 * PI / 180.0, c = std::cos(a), s = std::sin(a);
            k.solid(vec(tx + 0.22, top + 0.05, tz + 0.1), {Vec3{c, 0.0, -s}, Y, Vec3{s, 0.0, c}},
                    {0.05, 0.05, 0.05}, k.emissive({1.0, 0.6, 0.3}, 10.0));
            k.object("table", first, true);
            // The plate 0.6 x 0.8 x 0.02 tilted about x so that its top leans toward the
            // back wall at z = -1.
            const Real L = 0.8, d = 0.2, sn = d / L, cs = std::sqrt(1.0 - sn * sn);
            const Vec3 centre = vec(0.6, L / 2 * cs + 0.003, -1.0 + d / 2 + 0.011);
            const std::array<Vec3, 3> axis{X, Vec3{0.0, cs, -sn}, Vec3{0.0, sn, cs}};
            first = k.mark();
            k.solid(centre, axis, {0.3, 0.4, 0.01}, k.rough({0.91, 0.92, 0.92}, 1.0, 0.15));
            Vec3 lo = k.scene.triangles[first].p[0], hi = lo;
            for (std::size_t i = first; i < k.scene.triangles.size(); ++i) {
                for (const Vec3& p : k.scene.triangles[i].p) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
            }
            k.region("plate", vec(lo.x - 0.02, 0.0, -1.0), vec(hi.x + 0.02, hi.y + 0.02, hi.z + 0.02));
            k.camera({0.0, 1.0, 2.9}, {0.0, 1.0, 0.0}, 40.0, w, h);
            return k.scene;
        }

        // Five metal balls (base colour .9) of roughness .16, .11, .045, .025, .012 in a
        // room of slate side walls, a teal back wall, an orange front wall.
        Scene blog_ladder(int w, int h) {
            Kit k("blog_ladder");
            const Rgb SLATE{0.32, 0.36, 0.42}, ORANGE{0.8, 0.38, 0.08};
            room(k, -2.0, 2.0, 2.3, -1.2, 2.2, {SLATE, SLATE, TEAL, ORANGE, CREAM, BASE});
            lamp(k, 0.0, 0.9, 2.3, 0.3, 0.3, 16.0);
            const Real rough[5] = {0.16, 0.11, 0.045, 0.025, 0.012};
            for (int i = 0; i < 5; ++i) {
                const std::size_t first = k.mark();
                k.ball(vec(-1.12 + 0.56 * i, 0.22, 0.0), 0.22, k.rough({0.9, 0.9, 0.9}, 1.0, rough[i]));
                k.object("g" + std::to_string(i), first, true);
            }
            k.camera({0.0, 0.68, 2.05}, {0.0, 0.3, -0.2}, 44.0, w, h);
            return k.scene;
        }

        // The dark stage (no ceiling panel) with the diffuse trio, lit by an area lamp: a
        // rectangle 0.7 x 0.7 at y = 2.3 facing down, radiance 10 x (1 .95 .88), in a thin
        // cell of its own.
        Scene light_rect(int w, int h) {
            Kit k("light_rect");
            stage(k, true, false);
            trio(k);
            k.quad({-0.35, 2.3, -0.35}, 0.7 * X, 0.7 * Z, -1.0 * Y,
                   k.emissive({1.0, 0.95, 0.88}, 10.0), -1);
            k.region("area_lamp", {-0.35, 2.28, -0.35}, {0.35, 2.32, 0.35});
            stage_camera(k, w, h);
            return k.scene;
        }

        // Glass of the kit: a ball (96 x 192 facets) of clear glass, index 1.5.
        // A box of glass standing on the stage's floor at the middle slot; `lift` above it
        // (a gap), `plate` the wide plate. Its region is the box grown by 2 cm but at the
        // bottom.
        Scene glass_block(const std::string& name, bool plate, Real lift, int w, int h) {
            Kit k(name);
            stage(k, true, true);
            const int g = k.glass({1.0, 1.0, 1.0});
            const std::size_t first = k.mark();
            if (plate) {
                k.solid(vec(SLOT_X[1] - 0.6, lift, SLOT_Z - 0.45),
                        vec(SLOT_X[1] + 0.6, lift + 0.08, SLOT_Z + 0.45), g);
            } else {
                k.solid(vec(SLOT_X[1] - 0.25, lift, SLOT_Z - 0.25),
                        vec(SLOT_X[1] + 0.25, lift + 0.5, SLOT_Z + 0.25), g);
            }
            k.object(plate ? "glass_plate" : "glass_block", first, true);
            stage_camera(k, w, h);
            return k.scene;
        }

        // Two contents touching in a plane, each its own box region (no margin): `which`
        // 0 a glass block on a glass slab, 1 two glass blocks side by side, 2 a glass block
        // beside a white box.
        Scene glass_contents(const std::string& name, int which, int w, int h) {
            Kit k(name);
            stage(k, true, true);
            const int g = k.glass({1.0, 1.0, 1.0});
            auto part = [&](const char* n, Vec3 lo, Vec3 hi, int m) {
                const Vec3 o{0.0, 0.0, SLOT_Z};
                k.solid(lo + o, hi + o, m);
                k.region(n, lo + o, hi + o);
            };
            if (which == 0) {
                part("glass_slab", {-0.5, 0.0, -0.4}, {0.5, 0.08, 0.4}, g);
                part("glass_top", {-0.2, 0.08, -0.2}, {0.2, 0.5, 0.2}, g);
            } else if (which == 1) {
                part("glass_left", {-0.25, 0.0, -0.25}, {0.0, 0.4, 0.25}, g);
                part("glass_right", {0.0, 0.0, -0.25}, {0.25, 0.4, 0.25}, g);
            } else {
                part("glass_side", {-0.25, 0.0, -0.25}, {0.0, 0.4, 0.25}, g);
                part("white_box", {0.0, 0.0, -0.25}, {0.25, 0.4, 0.25}, k.diffuse({0.8, 0.8, 0.8}));
            }
            stage_camera(k, w, h);
            return k.scene;
        }

        // A glass block on a thin mirror cell (rho .95): the mirror lies in the cell's top
        // face, the block's bottom is in that plane.
        Scene gs_mirror_cell(int w, int h) {
            Kit k("gs_mirror_cell");
            stage(k, true, true);
            const Vec3 o{0.0, 0.0, SLOT_Z};
            k.quad(vec(-0.5, 0.02, -0.4) + o, 1.0 * X, 0.8 * Z, Y, k.mirror({0.95, 0.95, 0.95}), -1);
            k.region("floor_mirror", vec(-0.5, 0.0, -0.4) + o, vec(0.5, 0.02, 0.4) + o);
            k.solid(vec(-0.2, 0.02, -0.2) + o, vec(0.2, 0.42, 0.2) + o, k.glass({1.0, 1.0, 1.0}));
            k.region("glass_on_mirror", vec(-0.2, 0.02, -0.2) + o, vec(0.2, 0.42, 0.2) + o);
            stage_camera(k, w, h);
            return k.scene;
        }

        // A thin glass wall (6 cm) standing on the floor along the view.
        Scene gs_glass_wall(int w, int h) {
            Kit k("gs_glass_wall");
            stage(k, true, true);
            const Vec3 o{0.0, 0.0, SLOT_Z};
            k.solid(vec(-0.03, 0.0, -0.6) + o, vec(0.03, 0.9, 0.6) + o, k.glass({1.0, 1.0, 1.0}));
            k.region("glass_wall", vec(-0.03, 0.0, -0.6) + o, vec(0.03, 0.9, 0.6) + o);
            stage_camera(k, w, h);
            return k.scene;
        }

        // A glass ball of radius .3 resting on the floor, seen from close by.
        Scene gs_ball_near(int w, int h) {
            Kit k("gs_ball_near");
            stage(k, true, true);
            const std::size_t first = k.mark();
            k.ball({0.0, 0.3, 0.0}, 0.3, k.glass({1.0, 1.0, 1.0}));
            k.object("glass_ball", first, true);
            k.camera({0.0, 0.45, 0.55}, {0.0, 0.3, 0.0}, 80.0, w, h);
            return k.scene;
        }

        // A plate of glass of index 1 (invisible, to the 1 % of a base colour of .99) on the
        // floor, or `lift` above it: the stage's picture.
        Scene contact_plate(const std::string& name, Real lift, int w, int h) {
            Kit k(name);
            stage(k, true, true);
            const std::size_t first = k.mark();
            k.solid(vec(SLOT_X[1] - 0.6, lift, SLOT_Z - 0.45),
                    vec(SLOT_X[1] + 0.6, lift + 0.08, SLOT_Z + 0.45), k.glass({1.0, 1.0, 1.0}, 1.0));
            k.object("invisible_plate", first, true);
            stage_camera(k, w, h);
            return k.scene;
        }

        // Solid glass in front of a striped board: a ball, a block and a ball tinted by an
        // attenuation colour (.3 .75 .5) over 0.3.
        Scene mat_glass_solid(int w, int h) {
            Kit k("mat_glass_solid");
            stage(k, true, true);
            const int stripes = k.texture(image_of(256, false, [](Real u, Real) {
                return static_cast<int>(u * 8) % 2 == 0 ? Rgb{0.8, 0.8, 0.75} : Rgb{0.1, 0.12, 0.3};
            }));
            const Vec3 board_at{0.0, 0.0, -1.2};
            const std::size_t board = k.mark();
            k.solid(vec(-1.2, 0.0, -0.05) + board_at, vec(1.2, 1.2, 0.05) + board_at,
                    k.diffuse_textured({0.99, 0.99, 0.99}, stripes), 0.8, board_at);
            k.region("board", vec(-1.2, 0.0, -0.05) + board_at, vec(1.2, 1.2, 0.05) + board_at);
            (void)board;
            const Real d = 0.3;
            const Colour sigma{Real(-std::log(0.3) / d), Real(-std::log(0.75) / d),
                               Real(-std::log(0.5) / d)};
            std::size_t first = k.mark();
            k.ball({SLOT_X[0], 0.33, SLOT_Z}, 0.33, k.glass({1.0, 1.0, 1.0}));
            k.object("glass_ball", first, true);
            first = k.mark();
            k.solid(vec(SLOT_X[1] - 0.25, 0.0, SLOT_Z - 0.25), vec(SLOT_X[1] + 0.25, 0.5, SLOT_Z + 0.25),
                    k.glass({1.0, 1.0, 1.0}));
            k.object("glass_block", first, true);
            first = k.mark();
            k.ball({SLOT_X[2], 0.33, SLOT_Z}, 0.33, k.glass({1.0, 1.0, 1.0}, 1.5, sigma));
            k.object("tinted_ball", first, true);
            stage_camera(k, w, h);
            return k.scene;
        }

        // A room with a mirror ball, a glass ball, a glossy gold ball and a blue diffuse ball.
        Scene blog_spheres(int w, int h) {
            Kit k("blog_spheres");
            room(k, -1.7, 1.7, 2.2, -1.3, 2.6, {RED, GREEN, BASE, BASE, BASE, BASE});
            lamp(k, 0.0, 0.3, 2.2, 0.3, 0.3, 15.0);
            ball(k, "mirror", vec(-0.75, 0.45, -0.55), 0.45, k.mirror({0.85, 0.85, 0.85}));
            ball(k, "glass", vec(0.2, 0.32, 0.1), 0.32, k.glass({0.9, 0.9, 0.9}));
            ball(k, "gold", vec(0.95, 0.35, -0.6), 0.35, k.rough({0.9, 0.65, 0.3}, 1.0, 0.2));
            ball(k, "blue", vec(-1.05, 0.22, 0.45), 0.22, k.diffuse(T_BLUE));
            k.camera({0.0, 1.15, 2.5}, {0.0, 0.45, -0.4}, 42.0, w, h);
            return k.scene;
        }

        // The five-ball toy scene of the phenomena strip in one cell: diffuse blue and
        // yellow, a mirror (rho .5), a glass ball, a glossy metal ball (.5, roughness .2).
        Scene blog_phen_spheres(int w, int h) {
            Kit k("blog_phen_spheres");
            two_metre_room(k);
            const Vec3 c[5] = {vec(-0.55, 0.30, -0.45), vec(0.50, 0.25, -0.55), vec(0.00, 0.35, 0.05),
                               vec(-0.50, 0.25, 0.55), vec(0.55, 0.22, 0.50)};
            const Real r[5] = {0.30, 0.25, 0.35, 0.25, 0.22};
            const int m[5] = {k.diffuse({0.10, 0.20, 0.60}), k.diffuse({0.70, 0.60, 0.10}),
                              k.mirror({0.5, 0.5, 0.5}), k.glass({1.0, 1.0, 1.0}),
                              k.rough({0.5, 0.5, 0.5}, 1.0, 0.2)};
            const std::size_t first = k.mark();
            for (int i = 0; i < 5; ++i) {
                k.ball(c[i], r[i], m[i]);
            }
            k.object("balls", first, true);
            k.camera({0.0, 1.0, 2.9}, {0.0, 1.0, 0.0}, 40.0, w, h);
            return k.scene;
        }

        // The stage lit by lamps with no geometry (docs/implementation.md 1.3), none of them a
        // surface: the dark stage and the trio under a point light, a spot, a sun through a
        // window, a sky map.
        Scene point_room(int w, int h) {
            Kit k("point_room");
            stage(k, true, false);
            trio(k);
            k.scene.points.push_back({vec(0.0, 2.2, 0.3), {8.0, 7.6, 7.04}});
            stage_camera(k, w, h);
            return k.scene;
        }

        // A spot at the ceiling pointing straight down: intensity 12 x (1 .95 .88), full
        // inside 0.25 rad, falling to nothing at 0.6.
        Scene spot_room(int w, int h) {
            Kit k("spot_room");
            stage(k, true, false);
            trio(k);
            k.scene.spots.push_back({vec(0.0, 2.4, -0.1), -1.0 * Y, 0.25, 0.6, {12.0, 11.4, 10.56}});
            stage_camera(k, w, h);
            return k.scene;
        }

        // The point light's stage with a box of fog on the floor under it (optical thickness 1
        // across it, albedo .9): the light's lines cross a medium before they meet a surface.
        Scene point_fog(int w, int h) {
            Kit k("point_fog");
            stage(k, true, false);
            trio(k);
            k.fog("fog", {-0.5, 0.0, -0.3}, {0.5, 1.4, 0.7}, 1.0, {0.9, 0.9, 0.9}, 0.0);
            // The ball stands across the fog's boundary plane z = -0.3 (its centre lies in it).
            // Its region is cut there: the dry cell holds the ball's part behind the plane, the
            // fog's cell the part in front of it (inside the fog), so that every point of the
            // ball has one owner. Neither is moved. The cut section (x within the ball
            // region's +-(0.33 + margin), y from 0 to 0.66 + margin) lies within the fog's
            // x in (-0.5, 0.5), y in (0, 1.4): the section is a face shared by the two cells
            // (the dry cell's face, whole, against the fog's face z = -0.3, a part of it). No
            // surface lies in the plane, so nothing is owned by the coplanar section.
            for (Region& r : k.scene.regions) {
                if (r.name == "ball") {
                    const Real lo_z = r.centre.z - r.half.z, cut_z = SLOT_Z;
                    r.centre.z = 0.5 * (lo_z + cut_z);
                    r.half.z = 0.5 * (cut_z - lo_z);
                }
            }
            k.scene.points.push_back({vec(0.0, 2.2, 0.3), {8.0, 7.6, 7.04}});
            stage_camera(k, w, h);
            return k.scene;
        }

        // A room (the stage's walls) whose left wall is cut into slabs around a window
        // (z in (-0.6, 0.6), y in (0.8, 1.9)), the sun outside travelling in +x, down and
        // a little back: irradiance 3 x (1 .95 .88), an angular half size of 0.02 rad.
        Scene sun_room(int w, int h) {
            Kit k("sun_room");
            const int grey = k.diffuse({0.7, 0.7, 0.7});
            k.slab("floor", {-1.6, -0.1, -1.6}, {1.6, 0.0, 2.2}, grey);
            k.slab("back", {-1.6, 0.0, -1.6}, {1.6, 2.5, -1.5}, grey);
            k.slab("right", {1.5, 0.0, -1.5}, {1.6, 2.5, 1.5}, k.diffuse({0.12, 0.45, 0.12}));
            k.slab("ceiling", {-1.6, 2.5, -1.6}, {1.6, 2.6, 1.5}, grey);
            k.wall("left", {-1.6, 0.0, -1.5}, {-1.5, 2.5, 1.5}, 2, {{-0.6, 0.6, 0.8, 1.9}},
                   k.diffuse({0.63, 0.08, 0.06}));
            const std::size_t first = k.mark();
            k.solid(vec(0.1 - 0.3, 0.0, -0.3), vec(0.1 + 0.3, 0.6, 0.3), k.diffuse({0.75, 0.45, 0.15}));
            k.object("box", first, true);
            const Vec3 d = normalize(vec(1.0, -0.7, -0.25));
            k.scene.directionals.push_back({d, {3.0, 2.85, 2.64}, 0.02});
            stage_camera(k, w, h);
            return k.scene;
        }

        // The floor and the trio under a sky map of 64 x 32 pixels: a blue zenith fading to
        // a pale horizon, a brown ground below it, and a sun glow (radiance 6 5 3.5 within
        // 0.18 rad of the direction (-.5, .55, -.65)).
        Scene sky_room(int w, int h) {
            Kit k("sky_room");
            stage(k, false, false);
            trio(k);
            const int W = 64, H = 32;
            const Vec3 sun = normalize(vec(-0.5, 0.55, -0.65));
            k.scene.sky.width = W;
            k.scene.sky.height = H;
            for (int j = 0; j < H; ++j) {
                for (int i = 0; i < W; ++i) {
                    const Real th = PI * (j + 0.5) / H, ph = 2.0 * PI * (i + 0.5) / W;
                    const Vec3 d = vec(std::sin(th) * std::cos(ph), std::cos(th), std::sin(th) * std::sin(ph));
                    Rgb c;
                    if (d.y >= 0.0) {
                        c = mix({0.8, 0.85, 0.9}, {0.2, 0.4, 0.85}, std::sqrt(d.y));
                    } else {
                        c = {0.25, 0.22, 0.2};
                    }
                    if (dot(d, sun) > std::cos(0.18)) {
                        c = {6.0, 5.0, 3.5};
                    }
                    k.scene.sky.rgb.push_back(c.r);
                    k.scene.sky.rgb.push_back(c.g);
                    k.scene.sky.rgb.push_back(c.b);
                }
            }
            k.camera({0.0, 1.6, 4.4}, {0.0, 0.4, -0.3}, 34.0, w, h);
            return k.scene;
        }

        // A card of half width and height standing at `at`, two triangles looking along +z,
        // with the texture coordinates (0, 1), (1, 1), (1, 0), (0, 0): the image's top at the
        // top edge.
        void card(KitGltf& g, Real half_width, Real height, int material, Vec3 at) {
            const std::vector<Vec3> p = {vec(-half_width, 0.0, 0.0), vec(half_width, 0.0, 0.0),
                                         vec(half_width, height, 0.0), vec(-half_width, height, 0.0)};
            const std::vector<Vec2> uv = {{0.0, 1.0}, {1.0, 1.0}, {1.0, 0.0}, {0.0, 0.0}};
            g.node(g.mesh(p, uv, {0, 1, 2, 0, 2, 3}, material), at);
        }

        // A closed ball (96 x 192 facets, the seam's positions equal) of radius r about the
        // origin placed at `at`, texture coordinates (longitude, colatitude).
        void ball_mesh(KitGltf& g, Real r, int material, Vec3 at) {
            constexpr int n_lat = 96, n_lon = 192;
            std::vector<Vec3> p;
            std::vector<Vec2> uv;
            std::vector<unsigned> index;
            for (int i = 0; i <= n_lat; ++i) {
                for (int j = 0; j <= n_lon; ++j) {
                    const Real th = PI * i / n_lat, ph = 2.0 * PI * (j % n_lon) / n_lon;
                    // The poles exactly (sin pi is not 0): their triangles' corners coincide.
                    const Real st = i == 0 || i == n_lat ? Real(0.0) : Real(std::sin(th));
                    const Real ct = i == 0 ? Real(1.0) : i == n_lat ? Real(-1.0) : Real(std::cos(th));
                    p.push_back(vec(r * st * std::cos(ph), r * ct, -r * st * std::sin(ph)));
                    uv.push_back({Real(Real(j) / n_lon), Real(Real(i) / n_lat)});
                }
            }
            for (int i = 0; i < n_lat; ++i) {
                for (int j = 0; j < n_lon; ++j) {
                    const unsigned a = static_cast<unsigned>(i * (n_lon + 1) + j), b = a + 1,
                                   d = a + n_lon + 1, c = d + 1;
                    index.insert(index.end(), {a, d, c, a, c, b});
                }
            }
            g.node(g.mesh(p, uv, index, material), at);
        }

        // A leaf card of alphaMode MASK (cutoff .5; the base colour factor .99 as in tex_base): a 0.6 x 0.6 m card standing in front of
        // a ball, its texture an ellipse of leaf green with a vein, alpha 255 inside and 0
        // outside.
        Scene opacity_leaf(int w, int h) {
            Kit k("opacity_leaf");
            stage(k, true, true);
            const std::size_t first = k.mark();
            k.ball({0.0, 0.33, -0.7}, 0.33, k.diffuse({0.8, 0.8, 0.8}));
            k.object("ball", first, true);
            Image leaf;
            leaf.width = leaf.height = 64;
            leaf.channels = 4;
            for (int y = 0; y < 64; ++y) {
                for (int x = 0; x < 64; ++x) {
                    const Real u = (x + 0.5) / 64 - 0.5, v = (y + 0.5) / 64 - 0.5;
                    const bool inside = (u / 0.42) * (u / 0.42) + (v / 0.46) * (v / 0.46) < 1.0;
                    const bool vein = std::fabs(u) < 0.02;
                    const Rgb c = vein ? Rgb{0.45, 0.7, 0.3} : Rgb{0.12, 0.45, 0.1};
                    leaf.bytes.push_back(srgb_code(c.r));
                    leaf.bytes.push_back(srgb_code(c.g));
                    leaf.bytes.push_back(srgb_code(c.b));
                    leaf.bytes.push_back(inside ? 255 : 0);
                }
            }
            KitGltf g;
            const int tex = g.texture(leaf, true);
            const int mat = g.material("\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.99,0.99,0.99,1],"
                                       "\"baseColorTexture\":{\"index\":" + std::to_string(tex) +
                                       "},\"metallicFactor\":0,\"roughnessFactor\":1},"
                                       "\"alphaMode\":\"MASK\",\"alphaCutoff\":0.5,\"doubleSided\":true");
            card(g, 0.3, 0.6, mat, vec(0.0, 0.05, 0.2));
            g.region_line("box leaf_card -0.32 0.0 0.17 0.32 0.7 0.23");
            g.region_line("camera 0 1.3 4.6 0 1 0 34");  // the loader needs one; the stage's is used
            k.append(g.load("opacity_leaf", w, h).scene);
            stage_camera(k, w, h);
            return k.scene;
        }

        // A blended pane (alphaMode BLEND, base colour .3 .5 .9, alpha .4) standing in front
        // of the diffuse trio.
        Scene opacity_pane(int w, int h) {
            Kit k("opacity_pane");
            stage(k, true, true);
            trio(k);
            KitGltf g;
            const int mat = g.material("\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.3,0.5,0.9,0.4],"
                                       "\"metallicFactor\":0,\"roughnessFactor\":1},"
                                       "\"alphaMode\":\"BLEND\",\"doubleSided\":true");
            card(g, 0.55, 0.8, mat, vec(0.0, 0.02, 0.6));
            g.region_line("box pane -0.57 0.0 0.57 0.57 0.85 0.63");
            g.region_line("camera 0 1.3 4.6 0 1 0 34");  // the loader needs one; the stage's is used
            k.append(g.load("opacity_pane", w, h).scene);
            stage_camera(k, w, h);
            return k.scene;
        }

        // Two coated balls: a red Lambert base under a coat of factor 1 and roughness .1; a
        // blue base under a coat whose factor is a checker texture (its red channel 0 or 255
        // in 4 x 8 patches) of roughness .05.
        Scene coat_ball(int w, int h) {
            Kit k("coat_ball");
            stage(k, true, true);
            KitGltf g;
            Image checker;
            checker.width = 8;
            checker.height = 4;
            checker.channels = 3;
            for (int y = 0; y < 4; ++y) {
                for (int x = 0; x < 8; ++x) {
                    const std::uint8_t on = (x + y) % 2 == 0 ? 255 : 0;
                    checker.bytes.insert(checker.bytes.end(), {on, 0, 0});
                }
            }
            const int tex = g.texture(checker, false);
            const int red = g.material(
                "\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.75,0.06,0.05,1],\"metallicFactor\":0,"
                "\"roughnessFactor\":1},\"extensions\":{\"KHR_materials_clearcoat\":"
                "{\"clearcoatFactor\":1,\"clearcoatRoughnessFactor\":0.1}}");
            const int blue = g.material(
                "\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.15,0.25,0.65,1],\"metallicFactor\":0,"
                "\"roughnessFactor\":1},\"extensions\":{\"KHR_materials_clearcoat\":"
                "{\"clearcoatFactor\":1,\"clearcoatTexture\":{\"index\":" + std::to_string(tex) +
                "},\"clearcoatRoughnessFactor\":0.05}}");
            ball_mesh(g, 0.33, red, vec(SLOT_X[0], 0.33, SLOT_Z));
            ball_mesh(g, 0.33, blue, vec(SLOT_X[2], 0.33, SLOT_Z));
            for (const Real x : {SLOT_X[0], SLOT_X[2]}) {
                std::ostringstream line;
                line.precision(17);
                line << "box coated_" << (x < 0 ? "red" : "blue") << ' ' << x - 0.35 << " 0 "
                     << SLOT_Z - 0.35 << ' ' << x + 0.35 << " 0.68 " << SLOT_Z + 0.35;
                g.region_line(line.str());
            }
            g.region_line("camera 0 1.3 4.6 0 1 0 34");  // the loader needs one; the stage's is used
            k.append(g.load("coat_ball", w, h).scene);
            stage_camera(k, w, h);
            return k.scene;
        }

        // Two plates of the same normal map (a texture of 4 x 4 tiles with bevelled edges,
        // scale 1), the left with the file's TANGENT, the right without it (its frame derived
        // from the texture coordinates by whoever applies the map).
        Scene normal_plate(int w, int h) {
            Kit k("normal_plate");
            stage(k, true, true);
            Image tiles;
            tiles.width = tiles.height = 64;
            tiles.channels = 3;
            for (int y = 0; y < 64; ++y) {
                for (int x = 0; x < 64; ++x) {
                    const Real fu = (x % 16 + 0.5) / 16, fv = (y % 16 + 0.5) / 16;
                    const Real sx = fu < 0.15 ? -1.0 : fu > 0.85 ? 1.0 : 0.0;
                    const Real sy = fv < 0.15 ? 1.0 : fv > 0.85 ? -1.0 : 0.0;
                    const Vec3 n = normalize(vec(0.7 * sx, 0.7 * sy, 1.0));
                    for (const Real c : {n.x, n.y, n.z}) {
                        tiles.bytes.push_back(static_cast<std::uint8_t>(std::lround((0.5 * c + 0.5) * 255.0)));
                    }
                }
            }
            KitGltf g;
            const int tex = g.texture(tiles, false);
            const int mat = g.material("\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.7,0.7,0.7,1],"
                                       "\"metallicFactor\":0,\"roughnessFactor\":1},"
                                       "\"normalTexture\":{\"index\":" + std::to_string(tex) +
                                       ",\"scale\":1},\"doubleSided\":true");
            const std::vector<Vec3> p = {vec(-0.4, 0.0, 0.0), vec(0.4, 0.0, 0.0), vec(0.4, 0.8, 0.0),
                                         vec(-0.4, 0.8, 0.0)};
            const std::vector<Vec2> uv = {{0.0, 1.0}, {1.0, 1.0}, {1.0, 0.0}, {0.0, 0.0}};
            const std::vector<Vec3> nor(4, Z), tan(4, X);
            g.node(g.mesh(p, uv, {0, 1, 2, 0, 2, 3}, mat, nor, tan), vec(-0.5, 0.02, 0.2));
            g.node(g.mesh(p, uv, {0, 1, 2, 0, 2, 3}, mat, nor), vec(0.5, 0.02, 0.2));
            g.region_line("box plate_tangent -0.92 0.0 0.17 -0.08 0.85 0.23");
            g.region_line("box plate_derived 0.08 0.0 0.17 0.92 0.85 0.23");
            g.region_line("camera 0 1.3 4.6 0 1 0 34");  // the loader needs one; the stage's is used
            k.append(g.load("normal_plate", w, h).scene);
            stage_camera(k, w, h);
            return k.scene;
        }

        // The cell contract's toy room (1.5 x 1.0 x 1.5 m): an open grey box (floating), a mirror
        // panel (rho .9), a glass ball, a water basin of five boards, an area lamp of radiance 12,
        // a fog cell (optical thickness 1 across, albedo .9, isotropic) that holds a diffuse cube. The
        // water is a closed body of glass of index 1.33 between the boards with a wavy top (a smooth
        // height mesh).
        Scene blog_contract_room(int w, int h) {
            Kit k("blog_contract_room");
            room(k, 0.0, 1.5, 1.0, 0.0, 1.5, {{0.75, 0.15, 0.12}, {0.15, 0.70, 0.20}, {0.75, 0.75, 0.75},
                                              {0.75, 0.75, 0.75}, {0.75, 0.75, 0.75}, {0.75, 0.75, 0.75}});
            ceiling_lamp(k, "lamp", 0.75, 0.75, 1.0, 0.15, 0.15, 12.0);
            const int grey = k.diffuse({0.6, 0.6, 0.6});
            const Vec3 lo = vec(0.1, 0.05, 0.1), hi = vec(0.4, 0.3, 0.4);
            const Real t = 0.01;
            std::size_t first = k.mark();
            k.solid(lo, vec(hi.x, lo.y + t, hi.z), grey);
            k.solid(vec(lo.x, lo.y + t, lo.z), vec(lo.x + t, hi.y, hi.z), grey);
            k.solid(vec(hi.x - t, lo.y + t, lo.z), hi, grey);
            k.solid(vec(lo.x + t, lo.y + t, lo.z), vec(hi.x - t, hi.y, lo.z + t), grey);
            k.solid(vec(lo.x + t, lo.y + t, hi.z - t), vec(hi.x - t, hi.y, hi.z), grey);
            k.object("open_box", first, false);
            first = k.mark();
            k.solid(vec(1.05, 0.05, 0.2475), vec(1.45, 0.45, 0.2525), k.mirror({0.9, 0.9, 0.9}));
            k.object("mirror", first, false);
            ball(k, "glass", vec(1.25, 0.2, 0.75), 0.15, k.glass({1.0, 1.0, 1.0}));
            // The basin: five boards, each its own cell; the water is the cell between them.
            const int basin = k.diffuse({0.25, 0.45, 0.65});
            const Real bx0 = 0.05, bx1 = 0.45, bz0 = 0.55, bz1 = 0.95, by0 = 0.02, by1 = 0.20;
            k.slab("basin_bottom", vec(bx0, by0, bz0), vec(bx1, by0 + t, bz1), basin);
            k.slab("basin_x0", vec(bx0, by0 + t, bz0), vec(bx0 + t, by1, bz1), basin);
            k.slab("basin_x1", vec(bx1 - t, by0 + t, bz0), vec(bx1, by1, bz1), basin);
            k.slab("basin_z0", vec(bx0 + t, by0 + t, bz0), vec(bx1 - t, by1, bz0 + t), basin);
            k.slab("basin_z1", vec(bx0 + t, by0 + t, bz1 - t), vec(bx1 - t, by1, bz1), basin);
            // The water: a closed body of glass of index 1.33 whose top is the height surface of
            // two sines (amplitudes 5 mm and 3 mm about the level 0.12 m), 64 x 64 quads.
            // The body floats a millimetre off the boards on every side: glass in exact contact with
            // a diffuse board (the same plane, faces turned away) is a contact the path tracer does
            // not cross (a ray leaving the board at distance 0 is not counted into the glass).
            const Real gap = 0.001;
            const Vec3 wlo = vec(bx0 + t + gap, by0 + t + gap, bz0 + t + gap), whi = vec(bx1 - t - gap, 0.12, bz1 - t - gap);
            const Real level = 0.12, amp1 = 0.005, amp2 = 0.003, lx = whi.x - wlo.x, lz = whi.z - wlo.z;
            k.height_body(wlo, whi, 64, k.glass({1.0, 1.0, 1.0}, 1.33), [=](Real x, Real z) {
                const Real u = (x - wlo.x) / lx, v = (z - wlo.z) / lz;
                const Real p1 = 2.0 * PI * (3.0 * u + v) + 0.7, p2 = 2.0 * PI * (u - 2.0 * v) + 2.1;
                return std::array<Real, 3>{
                    Real(level + amp1 * std::sin(p1) + amp2 * std::sin(p2)),
                    Real(2.0 * PI * (3.0 * amp1 * std::cos(p1) + amp2 * std::cos(p2)) / lx),
                    Real(2.0 * PI * (amp1 * std::cos(p1) - 2.0 * amp2 * std::cos(p2)) / lz)};
            });
            k.region("water", wlo, vec(whi.x, level + amp1 + amp2, whi.z));
            k.fog("camera_fog", vec(0.5, 0.5, 1.0), vec(1.0, 1.0, 1.5), 1.0, {0.9, 0.9, 0.9}, 0.0);
            k.camera({0.75, 0.62, 1.42}, {0.75, 0.40, 0.30}, 80.0, w, h);
            return k.scene;
        }

        // The exact-contact scenes: a closed room of 1 m with one ceiling lamp panel and one pair of
        // contents that touch (gap 0) or stand `gap` apart: (kind 0) a glass block (index 1.5) on
        // a diffuse pedestal, (kind 1) an emitting slab under a diffuse board, (kind 2) a card with
        // an opacity mask (a lattice of round holes) in front of the back wall.
        Scene touching(int kind, Real gap, int w, int h) {
            static const char* const names[3] = {"glass", "emit", "mask"};
            Kit k(std::string("touch_") + names[kind] + "_g" +
                  (gap == 0.0 ? "0" : gap > 0.0005 ? "3" : "5"));
            const Rgb grey{0.7, 0.7, 0.7};
            room(k, 0.0, 1.0, 1.0, 0.0, 1.0, {grey, grey, grey, grey, grey, grey});
            ceiling_lamp(k, "lamp", 0.5, 0.5, 1.0, 0.15, 0.15, 12.0);
            if (kind == 0) {
                k.slab("pedestal", vec(0.3, 0.0, 0.3), vec(0.7, 0.2, 0.7), k.diffuse({0.6, 0.6, 0.6}));
                const Vec3 lo = vec(0.35, 0.2 + gap, 0.35), hi = vec(0.65, 0.45, 0.65);
                k.solid(lo, hi, k.glass({1.0, 1.0, 1.0}, 1.5));
                k.region("glass_block", lo, hi);
            } else if (kind == 1) {
                k.slab("board", vec(0.2, 0.6, 0.2), vec(0.8, 0.65, 0.8), k.diffuse({0.6, 0.6, 0.6}));
                k.slab("emitter", vec(0.3, 0.55, 0.3), vec(0.7, 0.6 - gap, 0.7), k.emissive({1.0, 0.9, 0.7}, 4.0));
            } else {
                Texture t;
                t.image.width = t.image.height = 64;
                t.image.channels = 4;
                for (int y = 0; y < 64; ++y) {
                    for (int x = 0; x < 64; ++x) {
                        const Real du = (x + 0.5) / 64 * 4.0, dv = (y + 0.5) / 64 * 4.0;
                        const Real fu = du - std::floor(du) - 0.5, fv = dv - std::floor(dv) - 0.5;
                        t.image.bytes.insert(t.image.bytes.end(), {255, 255, 255});
                        t.image.bytes.push_back(fu * fu + fv * fv < 0.09 ? 0 : 255);
                    }
                }
                const int tex = k.texture(t);
                const int card = k.diffuse_textured({0.8, 0.5, 0.2}, tex);
                k.scene.materials[static_cast<std::size_t>(card)].opacity.mode = AlphaMode::MASK;
                k.scene.materials[static_cast<std::size_t>(card)].opacity.texture = tex;
                // The texture spans the card's 0.5 m width once (4 holes a row): 2 texture coordinates a metre.
                k.slab("card", vec(0.25, 0.2, gap), vec(0.75, 0.8, gap + 0.01), card, 2.0);
            }
            k.camera({0.5, 0.5, 0.95}, {0.5, 0.35, 0.2}, 75.0, w, h);
            return k.scene;
        }

        Scene contact_stage(int w, int h) {
            Kit k("contact_stage");
            stage(k, true, true);
            stage_camera(k, w, h);
            return k.scene;
        }

        // A block on a block, and a third touching the lower one's side: regions that
        // are the boxes themselves and share parts of faces.
        Scene cell_contact(int w, int h) {
            Kit k("cell_contact");
            stage(k, true, true);
            auto exact = [&](const char* name, Vec3 lo, Vec3 hi, Rgb c) {
                k.solid(lo, hi, k.diffuse(c));
                k.region(name, lo, hi);
            };
            exact("lower", {-0.5, 0.0, -0.7}, {0.1, 0.6, -0.1}, {0.8, 0.8, 0.8});
            exact("upper", {-0.4, 0.6, -0.6}, {0.0, 1.0, -0.2}, {0.75, 0.3, 0.1});
            exact("side", {0.1, 0.0, -0.65}, {0.5, 0.35, -0.15}, {0.1, 0.3, 0.7});
            stage_camera(k, w, h);
            return k.scene;
        }

        // A block turned by 30 degrees about the vertical standing on the floor (its
        // region an oriented box), and a ball.
        Scene cell_turned(int w, int h) {
            Kit k("cell_turned");
            stage(k, true, true);
            const Real a = 30.0 * PI / 180.0, c = std::cos(a), s = std::sin(a);
            const std::array<Vec3, 3> axis{Vec3{c, 0.0, -s}, Y, Vec3{s, 0.0, c}};
            // The placement (-0.4, 0, -0.3) of the block [-0.3, 0.3] x [0, 0.6] x
            // [-0.2, 0.2].
            const Vec3 centre{-0.4, 0.3, -0.3}, half{0.3, 0.3, 0.2};
            k.solid(centre, axis, half, k.diffuse({0.75, 0.45, 0.15}));
            k.scene.regions.push_back({"turned_block", centre, axis, half});
            ball(k, "ball", {0.7, 0.3, SLOT_Z}, 0.3, k.diffuse({0.8, 0.8, 0.8}));
            // The fog cell between the mirror and the basin, standing on the floor, with a cube in it
            // (the cube's triangles are the fog cell's own content).
            k.fog("fog", vec(0.55, 0.0, 0.1), vec(0.95, 0.4, 0.5), 1.0, {0.9, 0.9, 0.9}, 0.0);
            k.solid(vec(0.69, 0.0, 0.29), vec(0.81, 0.12, 0.41), k.diffuse({0.75, 0.75, 0.75}));
            stage_camera(k, w, h);
            return k.scene;
        }

        // A box of fog standing on the floor (optical thickness 1 across it, albedo .9,
        // isotropic), an orange block behind it, a white ball beside.
        Scene cell_medium(int w, int h) {
            Kit k("cell_medium");
            stage(k, true, true);
            k.fog("fog", {-0.9, 0.0, -0.9}, {0.3, 1.2, 0.3}, 1.0, {0.9, 0.9, 0.9}, 0.0);
            block(k, "orange_block", {-0.6, 0.0, -1.4}, {0.0, 0.9, -1.0},
                  {0.85, 0.4, 0.1});
            ball(k, "ball", {0.95, 0.3, 0.0}, 0.3, k.diffuse({0.8, 0.8, 0.8}));
            stage_camera(k, w, h);
            return k.scene;
        }

        // A box and a ball, the ball in one of the two poses of its move: `lift` above
        // the floor (0: standing on it), at slot 1 (pose a) or slot 2 moved 0.4 forward
        // (pose b).
        Scene cell_motion(const std::string& name, Real lift, bool moved, int w, int h) {
            Kit k(name);
            stage(k, true, true);
            std::size_t first = k.mark();
            k.solid({SLOT_X[0] - 0.25, 0.0, SLOT_Z - 0.25},
                    {SLOT_X[0] + 0.25, 0.5, SLOT_Z + 0.25}, k.diffuse({0.75, 0.45, 0.15}));
            k.object("box", first, true);
            const Real x = moved ? SLOT_X[2] : SLOT_X[1], z = moved ? SLOT_Z + 0.4 : SLOT_Z;
            first = k.mark();
            k.ball({x, Real(lift + 0.33), z}, 0.33, k.diffuse({0.8, 0.8, 0.8}));
            k.object("ball", first, lift == 0.0);
            stage_camera(k, w, h);
            return k.scene;
        }

        // The floor alone and the trio under a constant environment.
        Scene env_constant(int w, int h) {
            Kit k("env_constant");
            stage(k, false, false);
            trio(k);
            k.camera({0.0, 1.6, 4.4}, {0.0, 0.4, -0.3}, 34.0, w, h);
            k.scene.environment = {0.55, 0.65, 0.85};
            return k.scene;
        }

        Scene blog_mirror(int w, int h) {
            Kit k("blog_mirror");
            room(k, -1.8, 1.8, 2.3, -1.4, 2.2, {ROSE, SKY, CREAM, TEAL, WHITE, WHITE});
            lamp(k, 0.3, -0.2, 2.3, 0.25, 0.25, 14.0);
            ball(k, "mirror", {0.0, 0.5, 0.0}, 0.5, k.mirror({0.9, 0.9, 0.9}));
            block(k, "cube", {-1.3, 0.0, -1.1}, {-0.85, 0.45, -0.65}, OCHRE);
            k.camera({0.0, 0.95, 1.95}, {0.0, 0.5, 0.0}, 40.0, w, h);
            return k.scene;
        }

        Scene blog_bleed(int w, int h) {
            Kit k("blog_bleed");
            room(k, -1.7, 1.7, 2.2, -1.3, 2.6, {T_RED, T_GREEN, WHITE, WHITE, WHITE, WHITE});
            lamp(k, 0.0, 0.0, 2.2, 0.25, 0.25, 15.0);
            block(k, "white_box", {-1.65, 0.0, -0.55}, {-1.05, 1.1, 0.05}, BRIGHT);
            ball(k, "white_ball", {1.05, 0.6, -0.25}, 0.6, k.diffuse(BRIGHT));
            k.camera({0.0, 1.1, 2.5}, {0.0, 0.85, -1.3}, 50.0, w, h);
            return k.scene;
        }

        Scene blog_nextroom(int w, int h) {
            Kit k("blog_nextroom");
            room(k, -3.2, 1.7, 2.2, -1.3, 1.3, {WHITE, WHITE, WHITE, BASE, BASE, BASE});
            lamp(k, -2.4, -0.5, 2.2, 0.25, 0.25, 25.0);
            // The wall across the room at x = -0.9 with a doorway z in (-0.35, 0.55),
            // y < 1.75.
            k.wall("door_wall", {-0.95, 0.0, -1.3}, {-0.85, 2.2, 1.3}, 2,
                   {{-0.35, 0.55, 0.0, 1.75}}, k.diffuse({0.75, 0.62, 0.45}));
            block(k, "crate", {0.7, 0.0, -1.25}, {1.2, 0.45, -0.75}, {0.7, 0.7, 0.7});
            ball(k, "ball", {0.25, 0.3, 0.35}, 0.3, k.diffuse({0.75, 0.75, 0.75}));
            ball(k, "ball_far", {-2.0, 0.35, 0.4}, 0.35, k.diffuse(T_BLUE));
            k.camera({1.6, 1.5, -0.9}, {-1.5, 0.4, 0.6}, 62.0, w, h);
            return k.scene;
        }

        // The operator-swap room (2 x 1.5 x 1.5 m): an open grey box of five boards and
        // a mirror panel in the middle of the room, a lamp of radiance 10.
        Scene blog_swap_room(int w, int h) {
            Kit k("blog_swap_room");
            room(k, 0.0, 2.0, 1.5, 0.0, 1.5,
                 {{0.75, 0.15, 0.12}, {0.15, 0.70, 0.20}, {0.75, 0.75, 0.75},
                  {0.75, 0.75, 0.75}, {0.75, 0.75, 0.75}, {0.75, 0.75, 0.75}});
            ceiling_lamp(k, "lamp", 0.75, 0.75, 1.5, 0.2, 0.2, 10.0);
            const Vec3 lo{0.60, 0.55, 0.60}, hi{0.90, 0.85, 0.90};
            const Real t = 0.01;
            const int grey = k.diffuse({0.6, 0.6, 0.6});
            std::size_t first = k.mark();
            k.solid(lo, {hi.x, lo.y + t, hi.z}, grey);
            k.solid({lo.x, lo.y + t, lo.z}, {lo.x + t, hi.y, hi.z}, grey);
            k.solid({hi.x - t, lo.y + t, lo.z}, hi, grey);
            k.solid({lo.x + t, lo.y + t, lo.z}, {hi.x - t, hi.y, lo.z + t}, grey);
            k.solid({lo.x + t, lo.y + t, hi.z - t}, {hi.x - t, hi.y, hi.z}, grey);
            k.object("open_box", first, false);
            first = k.mark();
            k.solid({1.2475, 0.5, 0.5}, {1.2525, 1.0, 1.0}, k.mirror({0.9, 0.9, 0.9}));
            k.object("mirror", first, false);
            k.camera({0.22, 1.05, 1.38}, {1.30, 0.62, 0.55}, 70.0, w, h);
            return k.scene;
        }

        // The read-out comparison's room (4 x 2 x 4 m, walls 5 cm): a box, a floating
        // plate and a 2 cm leg.
        Scene blog_readout_room(int w, int h) {
            Kit k("blog_readout_room");
            const Rgb rho{0.7, 0.7, 0.7};
            room(k, -2.0, 2.0, 2.0, -2.0, 2.0, {rho, rho, rho, rho, rho, rho}, true, 0.05);
            ceiling_lamp(k, "lamp", 0.0, 0.0, 2.0, 0.25, 0.25, 10.0);
            block(k, "box", {-0.65, 0.0, -0.20}, {-0.25, 0.40, 0.20}, rho);
            block(k, "plate", {0.25, 0.80, -0.30}, {0.75, 0.81, 0.20}, rho);
            block(k, "leg", {0.00, 0.0, 0.55}, {0.02, 0.70, 0.57}, rho, 0.01);
            k.camera({0.05, 1.3, 1.6}, {-0.05, 0.45, -0.6}, 64.0, w, h);
            return k.scene;
        }

    }  // namespace

    std::vector<std::string> kit_scene_names() {
        return {"mat_diffuse",    "contact_stage",     "cell_contact",
                "cell_turned",    "cell_motion_a",     "cell_motion_b",
                "cell_motion_free_a", "cell_motion_free_b", "env_constant", "cell_medium", "tex_base", "mat_plastic", "mat_metal",
                "mat_rough_row", "cell_instances", "cell_instances_unique", "blog_phen_metal",
                "blog_phen_mixed", "blog_ladder", "light_rect", "mat_glass_solid",
                "contact_plate", "contact_plate_lifted", "gs_block", "gs_plate", "gs_block_lifted",
                "gs_block_lifted2", "gs_block_lifted3", "gs_glass_stack", "gs_glass_beside",
                "gs_glass_by_box", "gs_mirror_cell", "gs_glass_wall", "gs_ball_near",
                "blog_spheres", "blog_phen_spheres", "point_room", "point_fog", "spot_room", "sun_room", "sky_room", "opacity_leaf",
                "opacity_pane", "coat_ball", "normal_plate", "reading_room", "arcade",
                "workshop", "blog_contract_room",
                "touch_glass_g0", "touch_glass_g3", "touch_glass_g5", "touch_emit_g0", "touch_emit_g3", "touch_emit_g5", "touch_mask_g0", "touch_mask_g3", "touch_mask_g5",
                "blog_mirror",    "blog_bleed",        "blog_nextroom",
                "blog_swap_room", "blog_readout_room"};
    }

    Scene kit_scene_by_name(const std::string& name, int width, int height) {
        if (name == "mat_diffuse") return mat_diffuse(width, height);
        if (name == "contact_stage") return contact_stage(width, height);
        if (name == "cell_contact") return cell_contact(width, height);
        if (name == "cell_turned") return cell_turned(width, height);
        if (name == "cell_motion_a") return cell_motion(name, 0.0, false, width, height);
        if (name == "cell_motion_b") return cell_motion(name, 0.0, true, width, height);
        if (name == "cell_motion_free_a")
            return cell_motion(name, 0.6, false, width, height);
        if (name == "cell_motion_free_b")
            return cell_motion(name, 0.6, true, width, height);
        if (name == "mat_plastic") return mat_plastic(width, height);
        if (name == "mat_metal") return mat_metal(width, height);
        if (name == "mat_rough_row") return mat_rough_row(width, height);
        if (name == "cell_instances" || name == "cell_instances_unique")
            return cell_instances(name, width, height);
        if (name == "blog_phen_metal") return blog_phen_metal(width, height);
        if (name == "blog_phen_mixed") return blog_phen_mixed(width, height);
        if (name == "blog_ladder") return blog_ladder(width, height);
        if (name == "mat_glass_solid") return mat_glass_solid(width, height);
        if (name == "contact_plate") return contact_plate(name, 0.0, width, height);
        if (name == "contact_plate_lifted") return contact_plate(name, 0.05, width, height);
        if (name == "gs_block") return glass_block(name, false, 0.0, width, height);
        if (name == "gs_plate") return glass_block(name, true, 0.0, width, height);
        if (name == "gs_block_lifted") return glass_block(name, false, 0.5 / 1000.0, width, height);
        if (name == "gs_block_lifted2") return glass_block(name, false, 0.5 / 100000.0, width, height);
        if (name == "gs_block_lifted3") return glass_block(name, false, 0.5 / 100.0, width, height);
        if (name == "gs_glass_stack") return glass_contents(name, 0, width, height);
        if (name == "gs_glass_beside") return glass_contents(name, 1, width, height);
        if (name == "gs_glass_by_box") return glass_contents(name, 2, width, height);
        if (name == "gs_mirror_cell") return gs_mirror_cell(width, height);
        if (name == "gs_glass_wall") return gs_glass_wall(width, height);
        if (name == "gs_ball_near") return gs_ball_near(width, height);
        if (name == "blog_spheres") return blog_spheres(width, height);
        if (name == "blog_phen_spheres") return blog_phen_spheres(width, height);
        if (name == "opacity_leaf") return opacity_leaf(width, height);
        if (name == "opacity_pane") return opacity_pane(width, height);
        if (name == "coat_ball") return coat_ball(width, height);
        if (name == "touch_glass_g0") return touching(0, 0.0, width, height);
        if (name == "touch_glass_g3") return touching(0, 0.001, width, height);
        if (name == "touch_glass_g5") return touching(0, 1.0 / 100000.0, width, height);
        if (name == "touch_emit_g0") return touching(1, 0.0, width, height);
        if (name == "touch_emit_g3") return touching(1, 0.001, width, height);
        if (name == "touch_emit_g5") return touching(1, 1.0 / 100000.0, width, height);
        if (name == "touch_mask_g0") return touching(2, 0.0, width, height);
        if (name == "touch_mask_g3") return touching(2, 0.001, width, height);
        if (name == "touch_mask_g5") return touching(2, 1.0 / 100000.0, width, height);
        if (name == "blog_contract_room") return blog_contract_room(width, height);
        if (name == "reading_room") return kit_reading_room(width, height);
        if (name == "arcade") return kit_arcade(width, height);
        if (name == "workshop") return kit_workshop(width, height);
        if (name == "normal_plate") return normal_plate(width, height);
        if (name == "point_room") return point_room(width, height);
        if (name == "point_fog") return point_fog(width, height);
        if (name == "spot_room") return spot_room(width, height);
        if (name == "sun_room") return sun_room(width, height);
        if (name == "sky_room") return sky_room(width, height);
        if (name == "light_rect") return light_rect(width, height);
        if (name == "tex_base") return tex_base(width, height);
        if (name == "cell_medium") return cell_medium(width, height);
        if (name == "env_constant") return env_constant(width, height);
        if (name == "blog_mirror") return blog_mirror(width, height);
        if (name == "blog_bleed") return blog_bleed(width, height);
        if (name == "blog_nextroom") return blog_nextroom(width, height);
        if (name == "blog_swap_room") return blog_swap_room(width, height);
        if (name == "blog_readout_room") return blog_readout_room(width, height);
        // A glTF file (with its regions file beside it) by its path.
        const auto ends = [&](const std::string& tail) {
            return name.size() > tail.size() &&
                   name.compare(name.size() - tail.size(), tail.size(), tail) == 0;
        };
        if (ends(".gltf") || ends(".glb")) {
            return load_gltf(name, width, height).scene;
        }
        throw std::invalid_argument("unknown scene: " + name);
    }

}  // namespace bolt
