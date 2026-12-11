// The scatter of the lamp side's estimate (docs/implementation.md 6.2, 6.3): the lamp end is
// a finite lattice of lines, so every entry's mean carries a scatter, and a first
// difference of scattered means is not a property of the light. It is measured by a second
// lamp side of the same sources and counts with another stream: S_1 and S_2 are two draws
// of one distribution, so dS = (S_1 - S_2) / sqrt(2) has the scatter of S_1 itself and none
// of the light (its expectation is 0). The solve is linear, so one more solve carries that
// scatter to every entry; the first difference of that solution is D_scatter.
#pragma once

#include "bolt/backend/frame/stage.hpp"
#include "bolt/backend/solve/solve.hpp"

namespace bolt {

    // The name of the product the scatter stage makes: the FieldSolution du of the solve of
    // dS (and of the difference of the laid-in fluxes), with d_pos made (D_scatter by entry).
    constexpr const char* PRODUCT_SCATTER = "scatter";

    // The stage (after the loop): needs the lamp end's S and laid_in and the solution; the
    // second lamp side runs with `lamp` and the stream `lamp.stream + 1`, the solve of dS
    // with `options` and the frame's relation when it made one. Its cost row counts the
    // second lamp side's lines and the solve's multiply-adds.
    Stage scatter_stage(const LampCounts& lamp, const SolveOptions& options);

}  // namespace bolt
