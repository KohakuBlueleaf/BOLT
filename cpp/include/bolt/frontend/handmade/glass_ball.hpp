// The glass ball in a box (a hand-written unified cell).
#pragma once

#include "bolt/frontend/handmade/handmade_cell.hpp"

namespace bolt {

    // A glass ball in a box: a sphere of radius r at the box's centre, index nu,
    // the box otherwise empty. A line that meets the sphere from outside gives an EVENT
    // with an EMPTY row and n = 2 lines: i = 0 the reflected line (weight F, the
    // unpolarised Fresnel reflectance at the incidence), i = 1 the line that leaves the
    // sphere after its refractions: the chain inside is followed in closed form (every
    // chord has the same incidence, so every reflection inside has the weight F and
    // every exit (1 - F)^2 F^(h-1)) to H exits, H the least with F^H at most
    // numerics().sharp_chain_cut_weight; line(h, 1, u) draws the exit h by u with the
    // probability of its weight and carries the whole weight of the H exits, (1 - F)(1
    // - F^H) (the tail beyond H is the stated cut), starting from the exit point; i = 2
    // (the field law) is a line of weight 0: the ball has no smooth part. Weights are
    // those of the basic radiance L / n^2 (docs/formulation.md): entering and leaving
    // cancel, so no index appears in a line's weight. kernel is 0 (a delta cannot be
    // connected to); transmit is 0 for a segment that crosses the sphere, 1 for one
    // that does not. Rays only (the field part is the framework's): its premise has
    // nothing to bound.
    HandmadeCell glass_ball(Vec3 half, int n, int K, Real radius, Real index);

}  // namespace bolt
