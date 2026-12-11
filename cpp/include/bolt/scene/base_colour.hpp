// The base colour of a surface point: the one place a stage asks it.
#pragma once

#include "bolt/scene/types.hpp"

namespace bolt {

    // The base colour (the albedo rho of a Lambert surface or a mirror) at the point of
    // triangle `triangle` with barycentric weights w (w.x + w.y + w.z = 1, the corners'
    // order): the material's rho times the linear colour of its texture at the weights'
    // mean of the corners' uv; the material's rho where it has no texture.
    Colour base_colour(const Scene& scene, int triangle, Vec3 w);

}  // namespace bolt
