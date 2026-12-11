// The scattering box: a box filled with an isotropic scatterer (a hand-written unified
// cell).
#pragma once

#include "bolt/frontend/handmade/handmade_cell.hpp"

namespace bolt {

    // A scattering box: the box filled with an isotropic scatterer of extinction
    // sigma and albedo a. A line (entering through a face or starting inside) flies a
    // distance -ln(1 - u) / sigma, u keyed by the line's key; if that is shorter than
    // the way to the box's exit it meets an EVENT at that point (row empty, n = 0),
    // else it passes out with weight 1 (the exponential law is the sampling: its pass
    // probability is the transmittance). line(h, 0, u) is the isotropic draw (density 1
    // / (4 pi)) with weight a, starting at the event's point; kernel is a / (4 pi) with
    // density 1 / (4 pi); transmit(segment) = exp(-sigma length). Rays only.
    HandmadeCell scattering_box(Vec3 half, int n, int K, Real sigma, Colour albedo);

}  // namespace bolt
