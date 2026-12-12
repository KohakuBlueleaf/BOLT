// The toy scenes of a beam: one narrower than a bin, and one through ten empty cells.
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

        Scene toy_narrow_beam(int w, int h) {
            Kit k("toy_narrow_beam");
            k.slab("floor", {-1.0, -0.1, -1.0}, {1.0, 0.0, 1.0}, k.diffuse({BEAM_RHO, BEAM_RHO, BEAM_RHO}));
            SpotLamp s;
            s.position = {0.0, BEAM_HEIGHT, 0.0};
            s.axis = {0.0, -1.0, 0.0};
            s.inner_angle = s.outer_angle = BEAM_ALPHA;
            s.intensity = {BEAM_I, BEAM_I, BEAM_I};
            k.scene.spots.push_back(s);
            k.camera({0.0, 1.5, 1.2}, {0.0, 0.0, 0.0}, 50.0, w, h);
            return k.scene;
        }

        Scene toy_identity_10(int w, int h) {
            Kit k("toy_identity_10");
            for (int i = 0; i < 10; ++i) {
                k.region("cell_" + std::to_string(i), {-0.5, 0.5, Real(0.3 * i)}, {0.5, 1.5, Real(0.3 * (i + 1))});
            }
            k.slab("wall", {-1.0, 0.0, 3.0}, {1.0, 2.0, 3.1}, k.diffuse({0.5, 0.5, 0.5}));
            SpotLamp s;
            s.position = {0.0, 1.0, -0.2};
            s.axis = {0.0, 0.0, 1.0};
            s.inner_angle = s.outer_angle = BEAM_ALPHA;
            s.intensity = {BEAM_I, BEAM_I, BEAM_I};
            k.scene.spots.push_back(s);
            // The camera is on the lit side (the beam lands on the wall's z = 3 face), in front of the first cell,
            // looking along +z through the ten cells; 60 degrees show the whole wall (x in [-1, 1], y in [0, 2]).
            k.camera({0.0, 1.0, -0.3}, {0.0, 1.0, 3.0}, 60.0, w, h);
            return k.scene;
        }

    }  // namespace toy_detail

}  // namespace bolt
