// What the read is given by the stages before it (docs/implementation.md 7.1): the
// assembled scene (the global numbering and each cell's entries) and the solve's
// solution; the read looks at no other result of the solve.
#pragma once

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/solve/solution.hpp"

namespace bolt {

    struct ReadInputs {
        // The assembly of the cells the carrier holds, in the same order (the global
        // numbering, the entries of each cell), after prepare_operators has bound every
        // cell to it. It must outlive the read.
        const AssembledScene* scene = nullptr;
        // The solve's product: u, xu (a connected line reads xu: flux over the entry's
        // measure is its mean radiance), d_pos and d_dir by global entry (empty means
        // zero), the cells' named products. It must outlive the read.
        const FieldSolution* solution = nullptr;
    };

}  // namespace bolt
