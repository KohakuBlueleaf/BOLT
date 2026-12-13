// The toy scene of a right-angle corner with a layer behind the wall.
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
#include "parts.hpp"

namespace bolt {

    using namespace kit_detail;
    using namespace toy_detail;

    namespace toy_detail {

        Scene toy_corner_layers(int w, int h) {
            Kit k("toy_corner_layers");
            k.slab("floor", {-20.0, -0.1, -2.0}, {20.0, 0.0, 2.0},
                   k.diffuse({CORNER_FLOOR, CORNER_FLOOR, CORNER_FLOOR}));
            k.slab("wall", {-20.0, 0.0, -2.1}, {20.0, CORNER_H, -2.0},
                   k.diffuse({CORNER_B[0], CORNER_B[1], CORNER_B[2]}));
            k.slab("layer", {-20.0, 0.0, -2.3}, {20.0, CORNER_H, -2.2}, lambert(k, {0.1, 0.1, 0.8}, {0.0, 0.0, 0.4}));
            k.scene.directionals.push_back({{0.0, 0.0, -1.0}, {CORNER_E, CORNER_E, CORNER_E}, 0.0});
            // From above and in front, looking steeply down at the corner so that a pixel's footprint on the floor
            // is a centimetre (the floor's z from -1.95 to 0 is in view, the wall above it).
            k.camera({0.0, 5.0, 1.5}, {0.0, 0.0, -1.0}, 40.0, w, h);
            return k.scene;
        }

    }  // namespace toy_detail

}  // namespace bolt
