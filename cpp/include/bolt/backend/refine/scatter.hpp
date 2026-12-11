// The scatter of the lamp side's estimate (docs/implementation.md 6.2, 6.3): the lamp end
// is a finite lattice of lines, so every entry's mean carries a scatter, and a first
// difference of scattered means is not a property of the light. It is measured by two
// lamp sides of the same sources with other streams, each of half the lines: their mean
// is the estimate the field is solved from, and their half difference has the same
// scatter as that mean and none of the light (its expectation is 0). The solve is linear,
// so one more solve (the loop's) carries that scatter to every entry, and the first
// difference of that solution is D_scatter.
#pragma once

#include <array>
#include <vector>

#include "bolt/backend/lamp/lamp_side.hpp"

namespace bolt {

    struct ScatterLamp {
        // S and laid_in of the estimate: the mean of the two lamp sides. Its ledger is
        // the sum of the two (the power emitted is twice the sources').
        LampSide mean;
        // By unknown: the half difference (S1 - S2) / 2 of the two, and of their laid_in.
        std::vector<Colour> dS, d_laid_in;
        // The two lamp sides' own ledgers.
        std::array<LampLedger, 2> ledgers;
    };

    // The two lamp sides of `counts` with half of counts.lines each, the streams
    // counts.stream and counts.stream + 1. Throws std::invalid_argument for lines below 2.
    ScatterLamp lamp_with_scatter(const Carrier& carrier, const AssembledScene& scene,
                                  const LampCounts& counts);

}  // namespace bolt
