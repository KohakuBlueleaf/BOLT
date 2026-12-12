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
// a linear field whose neighbours lie beyond the element's reach on both sides is not limited,
// and where the values are non-negative the light stays non-negative. One scale a channel;
// the caller takes the smallest over the three channels (a limiter a channel would change a
// colour).
#pragma once

#include <algorithm>

#include "bolt/core/real.hpp"

namespace bolt {

    inline Real monotone_scale(Real here, Real lowest, Real highest, Real spread) {
        if (!(spread > 0.0)) {
            return 1.0;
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
