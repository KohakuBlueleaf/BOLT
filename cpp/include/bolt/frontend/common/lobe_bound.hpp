// A bound of the density of an event's ray line (private to the frontends, beside lobe_kernel.hpp): the kind of
// cell that owns the law gives it, the formula kind reads it to answer `RayPart::line_density_bound`.
#pragma once

#include <functional>

#include "bolt/core/vec.hpp"
#include "bolt/unified/ray_part.hpp"

namespace bolt {

    // For the event `handle` and the law's line `line` (an index of the event's own ray lines, the same index as
    // lobe_kernel.hpp's): true when the line is ONE complete continuous lobe the law proves a bound for, and `*upper`
    // is an upper bound, over every direction, of the density `LobeKernelFn` returns for that line (per unit solid
    // angle, the law's whole mixture, rounded up in either type). False: a branch, a lobe the law gives no bound for,
    // a medium's collision, or a line that is not one complete lobe; whatever the direction. The bound is fixed by
    // the event and the line.
    using LobeBoundFn = std::function<bool(const Handle& handle, int line, Real* upper)>;

}  // namespace bolt
