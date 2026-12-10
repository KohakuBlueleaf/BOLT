// The frame of a face (docs/implementation.md 3.1): the unit vectors of the face's own two
// axes and its outward normal.
#pragma once

#include "bolt/core/vec.hpp"

namespace bolt {

    struct Frame {
        Vec3 t1, t2, m;
    };

}  // namespace bolt
