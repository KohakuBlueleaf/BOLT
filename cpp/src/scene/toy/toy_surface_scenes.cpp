// The toy scenes of a surface's own radiance: the furnace, a texture ramp, the channel of an albedo that is zero.
#include "bolt/scene/toy_scenes.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <limits>
#include <stdexcept>
#include <utility>
#include "bolt/core/squares.hpp"
#include "kit.hpp"
#include "toy_parts.hpp"

namespace bolt {

    using namespace kit_detail;
    using namespace toy_detail;

    namespace toy_detail {

        Scene toy_uniform(int w, int h) {
            Kit k("toy_uniform");
            const int wall = lambert(k, {UNIFORM_RHO, UNIFORM_RHO, UNIFORM_RHO}, {UNIFORM_E, UNIFORM_E, UNIFORM_E});
            const Real t = 0.1;
            k.slab("floor", {-1 - t, -t, -1 - t}, {1 + t, 0.0, 1 + t}, wall);
            k.slab("ceiling", {-1 - t, 2.0, -1 - t}, {1 + t, Real(2.0) + t, 1 + t}, wall);
            k.slab("back", {-1 - t, 0.0, -1 - t}, {1 + t, 2.0, -1.0}, wall);
            k.slab("front", {-1 - t, 0.0, 1.0}, {1 + t, 2.0, 1 + t}, wall);
            k.slab("left", {-1 - t, 0.0, -1.0}, {-1.0, 2.0, 1.0}, wall);
            k.slab("right", {1.0, 0.0, -1.0}, {1 + t, 2.0, 1.0}, wall);
            k.camera({0.0, 1.0, 0.8}, {0.0, 0.9, -1.0}, 60.0, w, h);
            return k.scene;
        }

        Scene toy_ramp(int w, int h) {
            Kit k("toy_ramp");
            const int ramp = k.texture(image_of(256, false, [](Real, Real v) { return Rgb{v, v, v}; }));
            k.slab("strip", {0.0, -0.1, -0.5}, {1.0, 0.0, 0.5}, k.diffuse_textured({0.99, 0.99, 0.99}, ramp), 1.0);
            k.scene.directionals.push_back({{0.0, -1.0, 0.0}, {RAMP_E, RAMP_E, RAMP_E}, 0.0});
            k.camera({0.5, 1.6, 0.0}, {0.5, 0.0, 0.0}, 40.0, w, h);
            return k.scene;
        }

        // ---- toy_black_channel -------------------------------------------------------------------------
        // A wall of base colour (0, 0.6, 0.6) lit by a sun straight on (irradiance pi), beside an emitting
        // patch of albedo 0 and radiance 0.5. No channel is read as known where the albedo is zero: the wall's
        // radiance is exactly (0, 0.6, 0.6) (its red channel 0, not a small number) and the patch's exactly 0.5
        // in each channel.
        Scene toy_black_channel(int w, int h) {
            Kit k("toy_black_channel");
            k.slab("wall", {-1.0, 0.0, -0.1}, {1.0, 2.0, 0.0}, k.diffuse({0.0, 0.6, 0.6}));
            const int lit = lambert(k, {}, {0.5, 0.5, 0.5});
            k.quad({0.2, 0.5, 0.002}, 0.4 * X, 0.5 * Y, Z, lit, -1);
            k.region("patch", {0.2, 0.5, 0.0}, {0.6, 1.0, 0.02});
            k.scene.directionals.push_back({{0.0, 0.0, -1.0}, {PI, PI, PI}, 0.0});
            k.camera({0.0, 1.0, 3.0}, {0.0, 1.0, 0.0}, 40.0, w, h);
            return k.scene;
        }

    }  // namespace toy_detail

}  // namespace bolt
