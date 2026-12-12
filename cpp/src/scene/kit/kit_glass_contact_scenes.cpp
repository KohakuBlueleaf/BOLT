// The kit's scenes of glass and of contents that touch in a plane: a block, a plate, glass on a mirror cell, a
// thin wall, a ball resting on the floor, the exact-contact scenes.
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
#include "kit_scene_parts.hpp"

namespace bolt {

    using namespace kit_detail;
    using namespace kit_scene_detail;

    namespace kit_scene_detail {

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

    }  // namespace kit_scene_detail

}  // namespace bolt
