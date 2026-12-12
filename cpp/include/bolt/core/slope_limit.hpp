// The monotone limiter of a linear light's slope (formulation 9.2, the first-moment form;
// docs/implementation.md 4 and 5.5): one function, applied wherever a least-squares slope of
// a solved light is taken (the empty table's second-order correction, the formula kind's
// correction and arrival slopes, the read's reconstruction).
//
// An element holds the value `here`; the linear light u(x) = here + g . x about the place its
// value stands for reaches, over the element, `here` plus or minus `spread` = the sum over
// the axes of |g_a| times the element's reach along the axis (the distance from that place to
// the farther side). The light stays within the range of the values of the element and its
// neighbours, [lowest, highest], when spread <= highest - here and spread <= here - lowest:
// the largest scale in [0, 1] of the slope for which that holds is returned. A jump of the
// light (the edge of a spot's cone, a shadow's edge, a door's lit patch) is then no slope
// (the jump is the lines' work, and a plateau beside it has slope 0 as a local extremum has),
// a linear field is not limited (the range of an element that has neighbours on one side only
// along an axis is the ONE-SIDED EXTRAPOLATED range: the neighbour's value and its mirror about
// the element, here + (here - v), the values a linear light would take on the two sides, see
// widen_range and one_sided), and where the values are non-negative the light stays
// non-negative. One scale a channel;
// the caller takes the smallest over the three channels (a limiter a channel would change a
// colour).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "bolt/core/real.hpp"

namespace bolt {

    // Widens the range [lowest, highest] by the value v of a neighbour, and, where the element has
    // no neighbour on the other side (`mirror`), by the neighbour's mirror about the element,
    // here + (here - v): a linear light that rises toward the one neighbour falls as far toward
    // the side that has none, and is not cut there.
    inline void widen_range(Real here, Real v, bool mirror, Real* lowest, Real* highest) {
        *lowest = std::min(*lowest, v);
        *highest = std::max(*highest, v);
        if (mirror) {
            const Real m = here + (here - v);
            *lowest = std::min(*lowest, m);
            *highest = std::max(*highest, m);
        }
    }

    // Whether the neighbour at offset d (in the element's two axes) is one-sided: along the axis its
    // offset is largest on, no neighbour of `all` (the offsets of every neighbour the slope is
    // taken from) lies on the other side.
    inline bool one_sided(const std::array<Real, 2>& d, const std::vector<std::array<Real, 2>>& all) {
        const int axis = std::abs(d[0]) >= std::abs(d[1]) ? 0 : 1;
        for (const std::array<Real, 2>& o : all) {
            if (o[static_cast<std::size_t>(axis)] * d[static_cast<std::size_t>(axis)] < 0.0) {
                return false;
            }
        }
        return true;
    }

    // LIGHT IS NOT NEGATIVE: the range of a non-negative element never reaches below zero, whatever
    // the neighbours' values or a mirrored value say (a mirror is an extrapolation, not a bound of
    // the light: an element 1 beside its one neighbour 5 has the mirrored range [-3, 5], and the
    // unlimited slope would read -1 at its far end; with the floor the slope is halved and the end
    // reads 0). A linear light that is itself non-negative over the element is still never limited:
    // u = x on [0, h] has here = h/2 and falls by h/2 to exactly 0.
    inline Real monotone_scale(Real here, Real lowest, Real highest, Real spread) {
        if (!(spread > 0.0)) {
            return 1.0;
        }
        if (here >= 0.0) {
            lowest = std::max<Real>(lowest, 0.0);
        }
        Real scale = 1.0;
        const Real up = highest - here, down = here - lowest;
        if (up < spread) {
            scale = std::min<Real>(scale, std::max<Real>(up, 0.0) / spread);
        }
        if (down < spread) {
            scale = std::min<Real>(scale, std::max<Real>(down, 0.0) / spread);
        }
        return scale;
    }

}  // namespace bolt
