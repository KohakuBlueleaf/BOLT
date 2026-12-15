// READ2: the spatial projection S on one surface and side.
#pragma once

#include <span>

#include "bolt/core/colour.hpp"

namespace bolt {

    using Accum = StoredWide;

    struct FitSample {
        Vec3 position;
        Accum mass;
        Colour value;
    };

    struct FitWork {
        long long links = 0, nodes = 0, rotations = 0, operations = 0;
    };

    // Positions are in cell-relative grid units. Add the work to the caller's tally;
    // replace values with their nonnegative local affine fit only on success.
    bool fit_spatial(std::span<FitSample> samples, FitWork& work);

}  // namespace bolt
