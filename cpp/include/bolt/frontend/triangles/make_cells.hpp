// The cells of a scene: one triangle cell a region, holding the pieces it owns.
#pragma once

#include <memory>
#include <vector>

#include "bolt/frontend/triangles/cell.hpp"
#include "bolt/frontend/triangles/ownership.hpp"

namespace bolt {

    std::vector<std::unique_ptr<Cell>> make_cells(const Scene& scene,
                                                  const Ownership& own);

}  // namespace bolt
