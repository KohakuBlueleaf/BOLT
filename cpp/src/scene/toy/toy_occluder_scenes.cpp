// The toy scenes of an area lamp seen through plates, with the irradiance fraction their closed form is.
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

        Scene toy_occluders(const std::string& variant, int w, int h) {
            const OccluderSetup s = occluder_setup(variant);
            Kit k("toy_occluders_" + variant);
            k.slab("floor", {-3.0, -0.1, -3.0}, {3.0, 0.0, 3.0}, k.diffuse({FLOOR_RHO, FLOOR_RHO, FLOOR_RHO}));
            lamp_down(k, "lamp", 0.0, 0.0, OCCLUDER_LAMP_H, s.half, s.half, OCCLUDER_LAMP_L);
            const int grey = k.diffuse({0.3, 0.3, 0.3});
            int n = 0;
            for (const Plate& p : s.plates) {
                const Vec3 lo{p.lo, Real(p.height - 0.01), Real(-1.6)}, hi{p.hi, Real(p.height + 0.01), Real(1.6)};
                k.solid(lo, hi, grey);
                k.region("plate_" + std::to_string(n++), lo, hi);
            }
            // Below every plate and near the points. The small lamp's three points are 0.005 apart and the window is
            // +-0.002 wide in x: a pixel must be a few millimetres, so that camera looks steeply down from 0.5 away
            // (the other variants' points are 0.1 or more apart and keep the oblique one).
            if (variant == "small_lamp") {
                k.camera({0.05, 0.5, 0.25}, {0.0, 0.0, 0.0}, 20.0, w, h);
            } else {
                k.camera({0.9, 0.5, 1.0}, {0.1, 0.0, 0.0}, 40.0, w, h);
            }
            return k.scene;
        }

    }  // namespace toy_detail

}  // namespace bolt
