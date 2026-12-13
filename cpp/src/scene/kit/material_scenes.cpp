// The kit's scenes of materials: diffuse, textured, plastic, metal, solid glass, opacity, the clear coat and the
// normal map, on the stage.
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
#include "complex/kit_complex.hpp"
#include "kit_gltf.hpp"
#include "scene_parts.hpp"

namespace bolt {

    using namespace kit_detail;
    using namespace kit_scene_detail;

    namespace {

        // A ball of base colour `c`, metallic and roughness in slot x of the stage.
        void slot_ball(Kit& k, const std::string& name, Real x, Real r, int material,
                       std::initializer_list<Edge> edges = {}) {
            const std::size_t first = k.mark();
            k.ball({x, r, SLOT_Z}, r, material);
            k.object(name, first, true, MARGIN, edges);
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
                    const unsigned a = static_cast<unsigned>(i * (n_lon + 1) + j), b = a + 1, d = a + n_lon + 1,
                                   c = d + 1;
                    index.insert(index.end(), {a, d, c, a, c, b});
                }
            }
            g.node(g.mesh(p, uv, index, material), at);
        }

    }  // namespace

    namespace kit_scene_detail {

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
                return (static_cast<int>(u * 8) + static_cast<int>(v * 8)) % 2 == 0 ? Rgb{0.8, 0.8, 0.78}
                                                                                    : Rgb{0.15, 0.15, 0.17};
            }));
            stage(k, true, true, k.diffuse_textured(one, checker));
            const int stripes = k.texture(image_of(256, false, [](Real, Real v) {
                return static_cast<int>(v * 6) % 2 == 0 ? Rgb{0.9, 0.85, 0.2} : Rgb{0.1, 0.1, 0.1};
            }));
            const int noise = k.texture(image_of(256, false, [](Real u, Real v) {
                // Tiles: the four shifted copies of the noise blended across the cell.
                const Real s = 6.0;
                const Real n00 = fractal(u * s, v * s, 5, 3), n10 = fractal((u - 1) * s, v * s, 5, 3),
                           n01 = fractal(u * s, (v - 1) * s, 5, 3), n11 = fractal((u - 1) * s, (v - 1) * s, 5, 3);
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
            k.drum(SLOT_X[2], SLOT_Z, 0.25, 0.0, 0.7, k.rough({0.99, 0.99, 0.99}, 0.0, 0.5, wood), true);
            k.object("wood_drum", first, true);
            stage_camera(k, w, h);
            return k.scene;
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
            k.quad({-0.05, 2.47, 0.65}, 0.1 * X, 0.1 * Z, -1.0 * Y, k.emissive({1.0, 0.95, 0.88}, 400.0), -1);
            k.region("small_lamp", {-0.06, 2.44, 0.64}, {0.06, 2.5, 0.76});
            // The row's balls touch: ball i holds x from edge(i) to edge(i + 1), each edge written once.
            const auto edge = [](int i) { return Real(-1.35 + 0.3 * i); };
            for (int i = 0; i < 9; ++i) {
                slot_ball(k, "metal_row_" + std::to_string(i), -1.2 + 0.3 * i, 0.13,
                          k.rough({0.9, 0.9, 0.9}, 1.0, 0.1 + 0.05 * i), {{0, false, edge(i)}, {0, true, edge(i + 1)}});
            }
            k.camera({0.0, 0.8, 3.8}, {0.0, 0.3, 0.0}, 24.0, w, h);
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
            const Colour sigma{Real(-std::log(0.3) / d), Real(-std::log(0.75) / d), Real(-std::log(0.5) / d)};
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

        // A leaf card of alphaMode MASK (cutoff .5; the base colour factor .99 as in tex_base): a 0.6 x 0.6 m card
        // standing in front of a ball, its texture an ellipse of leaf green with a vein, alpha 255 inside and 0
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
                                       "\"baseColorTexture\":{\"index\":" +
                                       std::to_string(tex) +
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
            const int red =
                g.material("\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.75,0.06,0.05,1],\"metallicFactor\":0,"
                           "\"roughnessFactor\":1},\"extensions\":{\"KHR_materials_clearcoat\":"
                           "{\"clearcoatFactor\":1,\"clearcoatRoughnessFactor\":0.1}}");
            const int blue =
                g.material("\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.15,0.25,0.65,1],\"metallicFactor\":0,"
                           "\"roughnessFactor\":1},\"extensions\":{\"KHR_materials_clearcoat\":"
                           "{\"clearcoatFactor\":1,\"clearcoatTexture\":{\"index\":" +
                           std::to_string(tex) + "},\"clearcoatRoughnessFactor\":0.05}}");
            ball_mesh(g, 0.33, red, vec(SLOT_X[0], 0.33, SLOT_Z));
            ball_mesh(g, 0.33, blue, vec(SLOT_X[2], 0.33, SLOT_Z));
            for (const Real x : {SLOT_X[0], SLOT_X[2]}) {
                std::ostringstream line;
                line.precision(17);
                line << "box coated_" << (x < 0 ? "red" : "blue") << ' ' << x - 0.35 << " 0 " << SLOT_Z - 0.35 << ' '
                     << x + 0.35 << " 0.68 " << SLOT_Z + 0.35;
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
                                       "\"normalTexture\":{\"index\":" +
                                       std::to_string(tex) + ",\"scale\":1},\"doubleSided\":true");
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

        // The scenes of the formula kind's certificate of a diffuse surface point (Ability::DIFFUSE_SURFACE_POINT):
        // each holds the surfaces one class of the certificate's account names.
        //
        // cert_mixed: no certificate anywhere but the walls: a textured box, a coated ball (Lambert base under a coat
        // of factor 1, roughness .1), a pane of glass and the stage's ceiling panel (an emitter).
        Scene cert_mixed(int w, int h) {
            Kit k("cert_mixed");
            stage(k, true, true);
            const int stripes = k.texture(image_of(256, false, [](Real u, Real) {
                return static_cast<int>(u * 8) % 2 == 0 ? Rgb{0.8, 0.8, 0.75} : Rgb{0.1, 0.12, 0.3};
            }));
            std::size_t first = k.mark();
            k.solid({SLOT_X[0] - 0.25, 0.0, SLOT_Z - 0.25}, {SLOT_X[0] + 0.25, 0.5, SLOT_Z + 0.25},
                    k.diffuse_textured({0.99, 0.99, 0.99}, stripes), 2.0, {SLOT_X[0], 0.0, SLOT_Z});
            k.object("textured_box", first, true);
            first = k.mark();
            k.solid(vec(-0.4, 0.0, 0.5), vec(0.4, 0.7, 0.53), k.glass({1.0, 1.0, 1.0}));
            k.object("glass_pane", first, true);
            KitGltf g;
            const int coated =
                g.material("\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.75,0.06,0.05,1],\"metallicFactor\":0,"
                           "\"roughnessFactor\":1},\"extensions\":{\"KHR_materials_clearcoat\":"
                           "{\"clearcoatFactor\":1,\"clearcoatRoughnessFactor\":0.1}}");
            ball_mesh(g, 0.33, coated, vec(SLOT_X[2], 0.33, SLOT_Z));
            std::ostringstream line;
            line.precision(17);
            line << "box coated_ball " << SLOT_X[2] - 0.35 << " 0 " << SLOT_Z - 0.35 << ' ' << SLOT_X[2] + 0.35
                 << " 0.68 " << SLOT_Z + 0.35;
            g.region_line(line.str());
            g.region_line("camera 0 1.3 4.6 0 1 0 34");  // the loader needs one; the stage's is used
            k.append(g.load("cert_mixed", w, h).scene);
            stage_camera(k, w, h);
            return k.scene;
        }

        // cert_sheet: a thin two-sided diffuse sheet (one plain Lambert material, a 0.5 x 0.7 rectangle standing in the
        // middle slot, both of its sides met) in a cell of its own: two (surface, side) pairs.
        Scene cert_sheet(int w, int h) {
            Kit k("cert_sheet");
            stage(k, true, true);
            const std::size_t first_triangle = k.scene.triangles.size();
            const std::size_t first = k.mark();
            k.quad(vec(-0.25, 0.0, SLOT_Z), 0.5 * X, 0.7 * Y, Z, k.diffuse({0.75, 0.6, 0.3}), -1);
            for (std::size_t i = first_triangle; i < k.scene.triangles.size(); ++i) {
                k.scene.triangles[i].two_sided = true;
            }
            k.region("sheet", vec(-0.27, 0.0, SLOT_Z - 0.02), vec(0.27, 0.72, SLOT_Z + 0.02));
            (void)first;
            stage_camera(k, w, h);
            return k.scene;
        }

        // cert_zero: a standing wall of base colour (0.8, 0, 0.4): a channel of the reflectance is 0.
        Scene cert_zero(int w, int h) {
            Kit k("cert_zero");
            stage(k, true, true);
            const std::size_t first = k.mark();
            k.solid(vec(-0.6, 0.0, SLOT_Z - 0.05), vec(0.6, 0.9, SLOT_Z + 0.05), k.diffuse({0.8, 0.0, 0.4}));
            k.object("zero_wall", first, true);
            stage_camera(k, w, h);
            return k.scene;
        }

        // cert_close: in ONE cell two drums (curved surfaces of flat facets) 2 cm apart and a thin wall (3 cm):
        // separate surfaces, and the wall's two faces are two surfaces too.
        Scene cert_close(int w, int h) {
            Kit k("cert_close");
            stage(k, true, true);
            const int m = k.diffuse({0.7, 0.7, 0.7});
            const std::size_t first = k.mark();
            k.drum(-0.95, SLOT_Z, 0.25, 0.0, 0.5, m);
            k.drum(-0.43, SLOT_Z, 0.25, 0.0, 0.5, m);
            k.solid(vec(0.3, 0.0, SLOT_Z - 0.3), vec(0.33, 0.6, SLOT_Z + 0.3), m);
            k.object("close", first, true);
            stage_camera(k, w, h);
            return k.scene;
        }

    }  // namespace kit_scene_detail

}  // namespace bolt
