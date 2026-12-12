// The toy scenes of a medium that only absorbs, with a closed glass slab or a thin sheet in the path.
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

        Scene fog_scene(bool slab, int w, int h) {
            Kit k(slab ? "toy_fog_slab" : "toy_fog_sheet");
            k.region("fog", {0.0, -0.5, -0.5}, {FOG_D, 0.5, 0.5});
            k.scene.media.push_back({static_cast<int>(k.scene.regions.size()) - 1, FOG_SIGMA, {}, 0.0, {}});
            const int clear = k.glass({FOG_TINT, FOG_TINT, FOG_TINT}, 1.0);
            if (slab) {
                k.solid({1.0, -0.3, -0.3}, {Real(1.0 + FOG_L), 0.3, 0.3}, clear);
            } else {
                const std::size_t first = k.scene.triangles.size();
                k.quad({1.2, -0.3, -0.3}, 0.6 * Y, 0.6 * Z, -1.0 * X, clear, -1);
                for (std::size_t t = first; t < k.scene.triangles.size(); ++t) {
                    k.scene.triangles[t].two_sided = true;
                }
            }
            const int lit = lambert(k, {}, {1.0, 1.0, 1.0});
            k.slab("wall", {FOG_D, -0.6, -0.6}, {Real(FOG_D + 0.1), 0.6, 0.6}, lit);
            k.camera({-0.5, 0.0, 0.0}, {FOG_D, 0.0, 0.0}, 10.0, w, h);
            return k.scene;
        }

    }  // namespace toy_detail

}  // namespace bolt
