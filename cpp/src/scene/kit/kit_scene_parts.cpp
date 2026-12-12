// The parts the scenes of the scene kit are built from: their definitions.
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

    namespace kit_scene_detail {

    using namespace kit_detail;

        // The room of interior [x0, x1] x [0, height] x [z0, z1], each wall a slab of
        // thickness t outside it; the front wall (at z1) is left out when `front` is
        // false.
        void room(Kit& k, Real x0, Real x1, Real height, Real z0, Real z1,
                  const RoomColours& c, bool front, Real t) {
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

        void block(Kit& k, const std::string& name, Vec3 lo, Vec3 hi, Rgb colour,
                   Real margin) {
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
        void stage(Kit& k, bool walls, bool light, int floor) {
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

        // The diffuse trio of the stage: a box, a ball, a drum in the three slots.
        void trio(Kit& k, std::initializer_list<Edge> ball_edges) {
            const int m[3] = {k.diffuse({0.75, 0.45, 0.15}), k.diffuse({0.8, 0.8, 0.8}),
                              k.diffuse({0.15, 0.25, 0.65})};
            std::size_t first = k.mark();
            k.solid({SLOT_X[0] - 0.25, 0.0, SLOT_Z - 0.25},
                    {SLOT_X[0] + 0.25, 0.5, SLOT_Z + 0.25}, m[0]);
            k.object("box", first, true);
            first = k.mark();
            k.ball({SLOT_X[1], 0.33, SLOT_Z}, 0.33, m[1]);
            k.object("ball", first, true, MARGIN, ball_edges);
            first = k.mark();
            k.drum(SLOT_X[2], SLOT_Z, 0.25, 0.0, 0.7, m[2]);
            k.object("drum", first, true);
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

    }  // namespace kit_scene_detail

}  // namespace bolt
