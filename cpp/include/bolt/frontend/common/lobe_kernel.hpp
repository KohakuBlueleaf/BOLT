// The continuous response of an event's ray line (private to the frontends: the kind of cell that owns the law gives
// it, the formula kind reads it). A ray line of the law is a SAMPLER of a lobe: the line draws a direction with a
// density over solid angle and carries a weight, and the lobe's response toward any direction w is what the draws
// integrate: the weight at w times the density at w. This asks that response and that density at a given direction,
// with no draw.
#pragma once

#include <functional>

#include "bolt/core/colour.hpp"
#include "bolt/core/vec.hpp"
#include "bolt/unified/ray_part.hpp"

namespace bolt {

    struct LobeKernel {
        // The line's response toward the direction, a channel each, with the cosine against the law's normal, the
        // surface's coverage, the clear coat's attenuation and the body's volume (a dielectric met from inside) each
        // exactly once, as the line's own weight has them: line(handle, i, u).weight x line(handle, i, u).density at
        // the direction the draw u gives. Zero where the response is zero (also below the surface).
        Colour value{};
        // The density with which the line draws the direction (per unit solid angle), the real probability of the
        // lobe inside it (a mixture's technique, a dielectric's branch): line(handle, i, u).density.
        Real density = 0.0;
    };

    // For the event `handle`, the law's line `line` (an index of the event's own ray lines, as `RayPart::line` of the
    // cell the law belongs to draws it, before any split of it by scale) and the unit direction `toward` (the cell's
    // frame, on either side of the surface): true when the line is a continuous lobe and `*out` is its response there.
    // False: a branch (a mirror's or a smooth interface's line), a straight pass, a line that starts anywhere but the
    // event's point, a medium's collision, or a law the callback does not know; whatever the direction.
    using LobeKernelFn = std::function<bool(const Handle& handle, int line, Vec3 toward, LobeKernel* out)>;

}  // namespace bolt
