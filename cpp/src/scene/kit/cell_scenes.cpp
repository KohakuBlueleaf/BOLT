// The kit's scenes of cells that touch, turn and move: contact, a turned block, a box of fog, the two poses of a
// motion, the instances.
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

    namespace kit_scene_detail {

        // Eighteen chess-pawn-like pieces (a surface of revolution of 13 profile points,
        // 96 segments): rows 0 and 2 light plastic (.8 .75 .6, roughness .35), row 1 dark
        // (.08 .06 .05, roughness .2). cell_instances_unique is the same surfaces (the kit's
        // two scenes differ in how the host shares one operator, not in what is seen).
        Scene cell_instances(const std::string& name, int w, int h) {
            Kit k(name);
            stage(k, true, true);
            const std::vector<Vec2> pawn = {{0.0, 0.0},   {0.12, 0.0},   {0.12, 0.03}, {0.09, 0.06}, {0.05, 0.12},
                                            {0.04, 0.2},  {0.07, 0.22},  {0.04, 0.24}, {0.06, 0.27}, {0.07, 0.31},
                                            {0.06, 0.35}, {0.03, 0.375}, {0.0, 0.38}};
            const int light = k.rough({0.8, 0.75, 0.6}, 0.0, 0.35);
            const int dark = k.rough({0.08, 0.06, 0.05}, 0.0, 0.2);
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 6; ++col) {
                    const std::size_t first = k.mark();
                    k.lathe(-1.0 + 0.4 * col, -0.9 + 0.45 * row, pawn, 96, row == 1 ? dark : light);
                    k.object("pawn_" + std::to_string(row) + "_" + std::to_string(col), first, true, 0.01);
                }
            }
            stage_camera(k, w, h);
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
            block(k, "orange_block", {-0.6, 0.0, -1.4}, {0.0, 0.9, -1.0}, {0.85, 0.4, 0.1});
            ball(k, "ball", {0.95, 0.3, 0.0}, 0.3, k.diffuse({0.8, 0.8, 0.8}));
            stage_camera(k, w, h);
            return k.scene;
        }

        // The same box of fog with a glass ball of radius .4 inside it (the ball's pieces are the fog cell's own
        // content: the medium does not exist inside the ball, and the segments that start at an event of the ball's
        // surface must find that), the orange block behind it, a white ball beside.
        Scene glass_ball_in_fog(int w, int h) {
            Kit k("glass_ball_in_fog");
            stage(k, true, true);
            k.fog("fog", {-0.9, 0.0, -0.9}, {0.3, 1.2, 0.3}, 1.0, {0.9, 0.9, 0.9}, 0.0);
            k.ball({-0.3, 0.6, -0.3}, 0.4, k.glass({1.0, 1.0, 1.0}));
            block(k, "orange_block", {-0.6, 0.0, -1.4}, {0.0, 0.9, -1.0}, {0.85, 0.4, 0.1});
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
            k.solid({SLOT_X[0] - 0.25, 0.0, SLOT_Z - 0.25}, {SLOT_X[0] + 0.25, 0.5, SLOT_Z + 0.25},
                    k.diffuse({0.75, 0.45, 0.15}));
            k.object("box", first, true);
            const Real x = moved ? SLOT_X[2] : SLOT_X[1], z = moved ? SLOT_Z + 0.4 : SLOT_Z;
            first = k.mark();
            k.ball({x, Real(lift + 0.33), z}, 0.33, k.diffuse({0.8, 0.8, 0.8}));
            k.object("ball", first, lift == 0.0);
            stage_camera(k, w, h);
            return k.scene;
        }

    }  // namespace kit_scene_detail

}  // namespace bolt
