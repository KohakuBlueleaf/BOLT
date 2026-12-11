// The pinhole camera of the carried walk: a position, a forward direction, an up
// direction and the horizontal field of view. The picture's rows run from the top.
#pragma once

#include "bolt/core/vec.hpp"

namespace bolt {

    struct CarryCamera {
        Vec3 position{};
        Vec3 forward{0.0, 0.0, -1.0};
        // Any direction not parallel to `forward`: the image's up is the part of it
        // across `forward`.
        Vec3 up{0.0, 1.0, 0.0};
        // The horizontal field of view, in degrees.
        Real fov_x_degrees = 70.0;
        int width = 0, height = 0;

        // The unit direction of the line through the centre of pixel (i, j).
        Vec3 direction(int i, int j) const;
    };

}  // namespace bolt
