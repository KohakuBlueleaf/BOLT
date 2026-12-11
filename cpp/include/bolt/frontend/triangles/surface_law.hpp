// A surface's law (docs/implementation.md 11): smoothing (Lambert: a direction drawn
// with density cos / pi, weight rho) or sharp (a mirror: one branch, the reflected
// direction, weight rho). The one place that says which; the cells and the control ask
// it.
#pragma once

#include "bolt/scene/types.hpp"

namespace bolt {

    // True if the material is sharp: a line meeting it follows its branch.
    inline bool is_sharp(const Material& m) {
        return m.mirror;
    }

    // The branch of a sharp surface for a line arriving along d at a side of normal n
    // (the normal of the side met, facing the line): the reflected direction.
    inline Vec3 sharp_branch(Vec3 n, Vec3 d) {
        return d - (2.0 * dot(d, n)) * n;
    }

}  // namespace bolt
