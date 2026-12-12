// The budget of an event's lobe (private to the frontends: the kind of cell that owns the law gives
// it, the formula kind reads it). An event's response is a measure over the leaving directions: exact
// BRANCHES (a mirror's reflection, a smooth interface's two lines) and density LOBES (a diffuse term,
// a rough reflection). The law's lobe i carries a FLUX BUDGET A_i per channel, the albedo of that
// part of the response at the arrival, and the budgets and the branches' weights add to at most 1 in
// every channel, algebraically: the response is passive at the arrival that made it. The law's draws
// of a lobe (a lattice of numbers) estimate only the conditional distribution of its directions.
#pragma once

#include <functional>

#include "bolt/core/colour.hpp"
#include "bolt/unified/ray_part.hpp"

namespace bolt {

    // For the event `handle` and its i-th line (a ray line, or i = n the field-law line) and the
    // numbers `u` of one draw: true when the law gives that line a budget, with `*budget` the lobe's
    // flux budget (a channel each) and `*raw` the weight the law gives that draw before the draw is
    // dropped for lying on the other side of the geometric surface than the lobe's own normal (a
    // dropped draw is flux the law absorbs: it stays in the sum of the draws' weights and carries
    // nothing). False: the line is a branch or the law has no budget for it; its own weights stand.
    using LobeBudgetFn = std::function<bool(const Handle& handle, int line, Vec2 u, Colour* budget, Colour* raw)>;

}  // namespace bolt
